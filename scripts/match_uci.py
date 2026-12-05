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
import time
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
    args = ap.parse_args()
    if not args.engine_b:
        raise SystemExit("engine B missing: set PIKAFISH_PATH or pass --engine-b")

    rng = random.Random(args.seed)
    prefer_rust = args.referee == "xq_core"
    a = UciEngine(args.engine_a, parse_options(args.a_option))
    b = UciEngine(args.engine_b, parse_options(args.b_option))
    games, score_a, wdl = [], 0.0, {"win": 0, "draw": 0, "loss": 0}
    reasons: Dict[str, int] = {}
    t0 = time.time()
    try:
        for pair in range(args.pairs):
            opening = random_opening(rng, args.opening_plies, prefer_rust)
            for a_is_red in (True, False):
                red, black = (a, b) if a_is_red else (b, a)
                red_go, black_go = (args.a_go, args.b_go) if a_is_red else (args.b_go, args.a_go)
                for e in (a, b):  # an engine that crashed or hung (killed) loses one game, not the match
                    if not e.alive():
                        print(f"restarting {e.name} (exit code {e.proc.returncode})", file=sys.stderr)
                        e.restart()
                g = play_game(red, black, red_go, black_go, opening, args.max_plies, prefer_rust, args.keep_info)
                pts_red = {"1-0": 1.0, "0-1": 0.0}.get(g.result, 0.5)
                pts_a = pts_red if a_is_red else 1.0 - pts_red
                score_a += pts_a
                wdl["win" if pts_a == 1 else "loss" if pts_a == 0 else "draw"] += 1
                reasons[g.reason.split(" ")[0]] = reasons.get(g.reason.split(" ")[0], 0) + 1
                games.append({"pair": pair, "a_is_red": a_is_red, **g.__dict__})
                print(
                    f"game {len(games):3d}: red={g.red:<28} black={g.black:<28} {g.result:<7} "
                    f"{g.reason} ({len(g.moves)} plies)",
                    file=sys.stderr,
                )
    finally:
        a.close()
        b.close()

    n = len(games)
    report = {
        "metadata": dict(VERSION_METADATA),
        "report_type": "uci_match_dev",  # not a milestone benchmark
        "engine_a": {"name": a.name, "go": args.a_go, "options": parse_options(args.a_option)},
        "engine_b": {"name": b.name, "go": args.b_go, "options": parse_options(args.b_option)},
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
