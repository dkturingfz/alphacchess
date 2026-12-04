#!/usr/bin/env python3
"""Differential test: Rust core (``xq_core``) vs the Python reference rules.

The Python reference (``XiangqiState`` with rules v2) is itself cross-checked against
Pikafish by ``scripts/crosscheck_rules_vs_pikafish.py``. Here both implementations are
driven in lockstep and compared after every ply:

  * legal action list (exact order), side to move, FEN, rule60 counter
  * terminal flag, terminal reason and returns

Workloads:
  games   - random playouts from the start position
  cycles  - repetition cycles biased toward perpetual check / chase (same generator as
            the Pikafish cross-check)
  perft   - optional: perft(depth) of random positions vs Pikafish (needs PIKAFISH_PATH)

Build the extension first:  (cd rust/xq-core && maturin develop --release)
Exit code 1 on any mismatch.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import random
import sys
import time
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import xq_core  # noqa: E402

from alphacchess.notation import iccs_to_action  # noqa: E402
from alphacchess.pikafish_uci import PikafishUCI, pikafish_path_from_env  # noqa: E402
from alphacchess.versions import VERSION_METADATA  # noqa: E402
from alphacchess.xiangqi_game import INITIAL_FEN, XiangqiState  # noqa: E402

_spec = importlib.util.spec_from_file_location("xc_pf", ROOT / "scripts" / "crosscheck_rules_vs_pikafish.py")
xc_pf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(xc_pf)


def snapshot_py(st: XiangqiState) -> Dict:
    term = st.is_terminal()
    return {
        "fen": st.to_fen(),
        "player": st.current_player(),
        "rule60": st.rule60,
        "legal": st.legal_actions(),
        "terminal": term,
        "reason": st.terminal_reason() if term else "none",
        "returns": st.returns(),
    }


def snapshot_rs(p) -> Dict:
    term = p.is_terminal()
    return {
        "fen": p.to_fen(),
        "player": p.current_player(),
        "rule60": p.rule60,
        "legal": p.legal_actions(),
        "terminal": term,
        "reason": p.terminal_reason() if term else "none",
        "returns": p.returns(),
    }


def compare(py: XiangqiState, rs, ctx: Dict, mismatches: List[Dict]) -> bool:
    a, b = snapshot_py(py), snapshot_rs(rs)
    diff = {k: (a[k], b[k]) for k in a if a[k] != b[k]}
    if diff:
        if "legal" in diff:
            pa, pb = set(a["legal"]), set(b["legal"])
            diff["legal"] = {"only_python": sorted(pa - pb), "only_rust": sorted(pb - pa), "order_only": pa == pb}
        mismatches.append({**ctx, "diff": diff})
        return False
    return True


def run_sequence(start_fen: str, actions: List[int], mismatches: List[Dict], ctx: Dict) -> int:
    py = XiangqiState.from_fen(start_fen)
    rs = xq_core.Position(start_fen)
    plies = 0
    if not compare(py, rs, {**ctx, "ply": 0}, mismatches):
        return plies
    for i, a in enumerate(actions):
        if py.is_terminal() or a not in py.legal_actions():
            break
        py.apply_action(a)
        rs.apply_action(a)
        plies += 1
        if not compare(py, rs, {**ctx, "ply": i + 1, "actions": actions[: i + 1]}, mismatches):
            break
    return plies


def random_games(rng: random.Random, n: int, max_plies: int, mismatches: List[Dict]) -> Dict:
    plies = 0
    for g in range(n):
        rs = xq_core.Position(INITIAL_FEN)
        actions: List[int] = []
        while len(actions) < max_plies and not rs.is_terminal():
            a = rng.choice(rs.legal_actions())
            rs.apply_action(a)
            actions.append(a)
        plies += run_sequence(INITIAL_FEN, actions, mismatches, {"workload": "games", "game": g})
    return {"games": n, "plies": plies}


def biased_cycles(rng: random.Random, n: int, prefer_check: float, prefer_chase: float, mismatches: List[Dict]) -> Dict:
    plies, done, reasons = 0, 0, {}
    while done < n:
        start = xc_pf.random_position(rng, 20, 160)
        if rng.random() < 0.15:
            start = XiangqiState.from_fen(f"{start.to_fen()} - - {rng.randint(108, 118)} 1")
        seq = None
        for _ in range(12):  # oversample cycles the reference judges as perpetual check/chase
            cand = xc_pf.build_cycle(start, rng, prefer_check, prefer_chase)
            if cand is None:
                continue
            seq = cand
            if xc_pf._our_final_reason(start, cand) in ("perpetual_check", "perpetual_chase"):
                break
        if seq is None:
            continue
        done += 1
        fen = f"{start.to_fen()} - - {start.rule60} 1"
        actions = [iccs_to_action(m) for m in seq]
        plies += run_sequence(fen, actions, mismatches, {"workload": "cycles", "fen": fen, "moves": seq})
        end = XiangqiState.from_fen(fen)
        for a in actions:
            if end.is_terminal() or a not in end.legal_actions():
                break
            end.apply_action(a)
        r = end.terminal_reason() if end.is_terminal() else "none"
        reasons[r] = reasons.get(r, 0) + 1
    return {"cycles": n, "plies": plies, "final_reasons": reasons}


def perft_vs_pikafish(rng: random.Random, n: int, depth: int, mismatches: List[Dict]) -> Dict:
    path = pikafish_path_from_env()
    if not path:
        return {"skipped": "PIKAFISH_PATH not set"}
    with PikafishUCI(path) as pf:
        for _ in range(n):
            st = xc_pf.random_position(rng, 0, 120)
            rs = xq_core.Position(st.to_fen())
            ours, theirs = rs.perft(depth), pf.perft(f"{st.to_fen()} - - 0 1", depth)
            if ours != theirs:
                mismatches.append({"workload": "perft", "fen": st.to_fen(), "depth": depth, "rust": ours, "pikafish": theirs})
    return {"positions": n, "depth": depth}


def speed(rng: random.Random) -> Dict:
    """Rough legal-move-generation throughput, Python reference vs Rust core."""
    fens = [xc_pf.random_position(rng, 0, 80).to_fen() for _ in range(50)]
    t = time.perf_counter()
    for f in fens:
        XiangqiState.from_fen(f).legal_actions()
    py_dt = time.perf_counter() - t
    t = time.perf_counter()
    for _ in range(20):
        for f in fens:
            xq_core.Position(f).legal_actions()
    rs_dt = (time.perf_counter() - t) / 20
    p = xq_core.Position(INITIAL_FEN)
    t = time.perf_counter()
    nodes = p.perft(4)
    perft_dt = time.perf_counter() - t
    return {
        "legal_actions_python_ms": round(1000 * py_dt / len(fens), 3),
        "legal_actions_rust_ms": round(1000 * rs_dt / len(fens), 4),
        "speedup": round(py_dt / rs_dt, 1),
        "rust_perft4_nodes_per_s": round(nodes / perft_dt),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--games", type=int, default=50)
    ap.add_argument("--max-plies", type=int, default=300)
    ap.add_argument("--cycles", type=int, default=100)
    ap.add_argument("--prefer-check", type=float, default=0.5)
    ap.add_argument("--prefer-chase", type=float, default=0.5)
    ap.add_argument("--perft-positions", type=int, default=20)
    ap.add_argument("--perft-depth", type=int, default=3)
    ap.add_argument("--speed", action="store_true")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    mismatches: List[Dict] = []
    report = {
        "metadata": dict(VERSION_METADATA),
        "seed": args.seed,
        "games": random_games(rng, args.games, args.max_plies, mismatches),
        "cycles": biased_cycles(rng, args.cycles, args.prefer_check, args.prefer_chase, mismatches),
        "perft": perft_vs_pikafish(rng, args.perft_positions, args.perft_depth, mismatches),
    }
    if args.speed:
        report["speed"] = speed(rng)
    report["mismatch_count"] = len(mismatches)
    report["mismatches"] = mismatches[:20]
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text)
    print(text)
    return 1 if mismatches else 0


if __name__ == "__main__":
    raise SystemExit(main())
