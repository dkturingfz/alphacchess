#!/usr/bin/env python3
"""Play a match between two UCI engines (default: xq-uci vs Pikafish).

    python scripts/match_uci.py --pairs 10 --a-go "nodes 800" --b-go "depth 1"

Engine A defaults to rust/target/release/xq-uci (build: cd rust && cargo build --release -p xq-uci);
engine B defaults to $PIKAFISH_PATH. Engine paths are machine-specific and are never written
into versioned configs.

Each pair plays one random opening (--opening-plies random legal plies, seeded) twice with
colours swapped. Semantics follow benchmark v1: no resignation, no draw adjudication,
max plies -> draw; illegal move / crash -> loss. Games are refereed by our rules core
(rules v2_pikafish_compat).

--concurrency N plays N games at once, each worker with its own pair of engine processes
(N copies of each engine: mind GPU memory for a GPU-backed xq-uci, about 1.5 GB each with
the CUDA backend). Openings are drawn up front and games are reported in pair order, so
results and the report do not depend on N for deterministic (node/depth-limited) searches.

This is a development match tool, NOT a milestone benchmark: milestone runs must use a
versioned benchmark config (docs/benchmark_protocol.md). The output records everything
needed to reproduce the run anyway.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alphacchess.uci_match import UciEngine, elo_from_score, play_game, random_opening  # noqa: E402
from alphacchess.versions import VERSION_METADATA  # noqa: E402


def parse_options(items: List[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for it in items:
        if "=" not in it:
            raise SystemExit(f"option must be Name=Value: {it}")
        k, v = it.split("=", 1)
        out[k.strip()] = v.strip()
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine-a", default=str(ROOT / "rust" / "target" / "release" / "xq-uci"))
    ap.add_argument("--engine-b", default=os.environ.get("PIKAFISH_PATH", ""))
    ap.add_argument("--a-go", default="nodes 800", help="go arguments for engine A")
    ap.add_argument("--b-go", default="depth 1", help="go arguments for engine B")
    ap.add_argument("--a-option", action="append", default=[], help="Name=Value (repeatable)")
    ap.add_argument("--b-option", action="append", default=["Threads=1", "Hash=16"])
    ap.add_argument("--pairs", type=int, default=5, help="openings; each is played with both colours")
    ap.add_argument("--opening-plies", type=int, default=2)
    ap.add_argument("--max-plies", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--referee", choices=["xq_core", "python"], default="xq_core")
    ap.add_argument("--keep-info", action="store_true", help="store each engine's last info line per move")
    ap.add_argument("--out", default="", help="JSON report path (games included)")
    ap.add_argument("--quiet", action="store_true", help="print a one-line summary instead of the JSON report")
    ap.add_argument("--concurrency", type=int, default=1, help="games played at once (one engine pair each)")
    args = ap.parse_args()
    if not args.engine_b:
        raise SystemExit("engine B missing: set PIKAFISH_PATH or pass --engine-b")

    if args.concurrency < 1:
        raise SystemExit("--concurrency must be >= 1")
    rng = random.Random(args.seed)
    prefer_rust = args.referee == "xq_core"
    a_opts, b_opts = parse_options(args.a_option), parse_options(args.b_option)
    # every opening is drawn before any game starts: the schedule does not depend on concurrency
    jobs = [(pair, a_is_red, opening) for pair in range(args.pairs)
            for opening in [random_opening(rng, args.opening_plies, prefer_rust)] for a_is_red in (True, False)]
    workers = min(args.concurrency, len(jobs)) or 1
    pool_engines: List[tuple] = []
    free: List[tuple] = []
    lock = threading.Lock()
    done = [0]
    names = {}

    def play(job):
        pair, a_is_red, opening = job
        with lock:
            eng = free.pop() if free else None
        try:
            if eng is None:
                eng = (UciEngine(args.engine_a, a_opts), UciEngine(args.engine_b, b_opts))
                with lock:
                    pool_engines.append(eng)
            a, b = eng
            names.setdefault("a", a.name)
            names.setdefault("b", b.name)
            for e in (a, b):  # an engine that crashed or hung (killed) loses one game, not the match
                if not e.alive():
                    print(f"restarting {e.name} (exit code {e.proc.returncode})", file=sys.stderr)
                    e.restart()
            red, black = (a, b) if a_is_red else (b, a)
            red_go, black_go = (args.a_go, args.b_go) if a_is_red else (args.b_go, args.a_go)
            g = play_game(red, black, red_go, black_go, opening, args.max_plies, prefer_rust, args.keep_info)
        finally:
            if eng is not None:
                with lock:
                    free.append(eng)
        with lock:
            done[0] += 1
            print(f"game {done[0]:3d}/{len(jobs)} (pair {pair}, A {'red' if a_is_red else 'black'}): "
                  f"red={g.red:<28} black={g.black:<28} {g.result:<7} {g.reason} ({len(g.moves)} plies)",
                  file=sys.stderr, flush=True)
        return {"pair": pair, "a_is_red": a_is_red, **g.__dict__}

    games: List[dict] = []
    t0 = time.time()
    try:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            games = list(ex.map(play, jobs))  # in schedule order
    finally:
        for a, b in pool_engines:
            a.close()
            b.close()
    score_a, wdl = 0.0, {"win": 0, "draw": 0, "loss": 0}
    reasons: Dict[str, int] = {}
    for g in games:
        pts_red = {"1-0": 1.0, "0-1": 0.0}.get(g["result"], 0.5)
        pts_a = pts_red if g["a_is_red"] else 1.0 - pts_red
        score_a += pts_a
        wdl["win" if pts_a == 1 else "loss" if pts_a == 0 else "draw"] += 1
        key = g["reason"].split(" ")[0]
        reasons[key] = reasons.get(key, 0) + 1

    n = len(games)
    report = {
        "metadata": dict(VERSION_METADATA),
        "report_type": "uci_match_dev",  # not a milestone benchmark
        "engine_a": {"name": names.get("a", args.engine_a), "go": args.a_go, "options": a_opts},
        "engine_b": {"name": names.get("b", args.engine_b), "go": args.b_go, "options": b_opts},
        "seed": args.seed,
        "pairs": args.pairs,
        "opening_plies": args.opening_plies,
        "max_plies": args.max_plies,
        "max_plies_result": "draw",
        "resign_enabled": False,
        "draw_adjudication_enabled": False,
        "referee": games[0]["referee"] if games else args.referee,
        "games_played": n,
        "a_wdl": wdl,
        "a_score": round(score_a / n, 4) if n else None,
        **{f"a_{k}": v for k, v in elo_from_score(score_a / n if n else 0.0, n).items()},
        "end_reasons": reasons,
        "elapsed_s": round(time.time() - t0, 1),
        "concurrency": workers,  # execution detail, not match semantics
    }
    if args.quiet:
        print(f"{report['engine_a']['name']} vs {report['engine_b']['name']} ({args.b_go}): W-D-L "
              f"{wdl['win']}-{wdl['draw']}-{wdl['loss']}, score {report['a_score']}, Elo {report['a_elo']}")
    else:
        print(json.dumps(report, indent=2))
    if args.out:
        Path(args.out).write_text(json.dumps({**report, "games": games}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
