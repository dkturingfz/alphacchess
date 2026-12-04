#!/usr/bin/env python3
"""Differential test of the Python rules (v2) against Pikafish.

Checks:
  movegen  - legal move sets on positions from random playouts (Pikafish ``go perft 1``),
             plus perft(2) on a sample of them.
  judge    - game-ending judgements (repetition / perpetual check / perpetual chase /
             rule 60) on randomly generated move cycles. For every ply of a cycle the
             Pikafish root score of that single move (``go depth 1 searchmoves m``) is
             compared with our judgement of the resulting position:
               mover wins  <-> 'mate N' with N > 0
               mover loses <-> 'mate N' with N <= 0
               draw        <-> 'cp 0'
             A non-judged position whose engine score happens to be 'cp 0' is reported as
             ambiguous, not as a mismatch.

Engine path: PIKAFISH_PATH environment variable (or --engine). Exit code 1 on mismatch.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alphacchess.notation import action_to_iccs, iccs_to_action
from alphacchess.pikafish_uci import PikafishUCI, pikafish_path_from_env
from alphacchess.versions import VERSION_METADATA
from alphacchess.xiangqi_game import INITIAL_FEN, XiangqiState


def engine_fen(st: XiangqiState) -> str:
    return f"{st.to_fen()} - - {st.rule60} 1"


def random_position(rng: random.Random, min_plies: int, max_plies: int) -> XiangqiState:
    while True:
        st = XiangqiState.from_fen(INITIAL_FEN)
        for _ in range(rng.randint(min_plies, max_plies)):
            if st.is_terminal():
                break
            st.apply_action(rng.choice(st.legal_actions()))
        if not st.is_terminal():
            # Restart the history at this position so both sides see the same window.
            return XiangqiState.from_fen(st.to_fen())


def classify_engine(score: Tuple[str, int]) -> str:
    kind, val = score
    if kind == "mate":
        return "win" if val > 0 else "loss"
    return "draw" if val == 0 else "none"


def classify_ours(st: XiangqiState, mover: int) -> str:
    if not st.is_terminal():
        return "none"
    reason = st.terminal_reason()
    if reason in ("no_legal_moves", "red_general_captured", "black_general_captured"):
        return "mate"  # ordinary mate, judged by search rather than rule_judge
    w = st.returns()[0 if mover == 1 else 1]
    return "win" if w > 0 else ("loss" if w < 0 else "draw")


def check_movegen(pf: PikafishUCI, rng: random.Random, n_positions: int, perft2_every: int) -> Dict:
    mismatches: List[Dict] = []
    perft2 = 0
    for k in range(n_positions):
        st = random_position(rng, 0, 120)
        ours = {action_to_iccs(a) for a in st.legal_actions()}
        theirs = pf.legal_moves(engine_fen(st))
        if ours != theirs:
            mismatches.append({"fen": st.to_fen(), "only_ours": sorted(ours - theirs), "only_engine": sorted(theirs - ours)})
        if perft2_every and k % perft2_every == 0:
            ours2 = 0
            for a in st.legal_actions():
                child = st.clone()
                child.apply_action(a)
                ours2 += 0 if child.is_terminal() and child.terminal_reason().endswith("captured") else len(child.legal_actions())
            theirs2 = pf.perft(engine_fen(st), 2)
            perft2 += 1
            if ours2 != theirs2:
                mismatches.append({"fen": st.to_fen(), "perft2_ours": ours2, "perft2_engine": theirs2})
    return {"positions": n_positions, "perft2_checked": perft2, "mismatches": mismatches}


def reversible_moves(st: XiangqiState) -> List[int]:
    out = []
    for a in st.legal_actions():
        mv = action_to_iccs(a)
        if st.board[9 - int(mv[3])]["abcdefghi".index(mv[2])] != ".":
            continue  # captures reset the repetition window
        out.append(a)
    return out


def _fresh_chase(st: XiangqiState, a: int) -> bool:
    """Move ``a`` makes the mover newly attack an enemy piece (rules_v2.chased semantics)."""
    from alphacchess.rules_v2 import chased

    ids = {(r, c): r * 9 + c for r in range(10) for c in range(9)}
    mover = st.current_player()
    before = chased(st.board, mover, ids)
    child = st.clone()
    child.apply_action(a)
    frm, to = child._history[-1].move
    ids2 = dict(ids)
    ids2[to] = ids2[frm]
    return bool(chased(child.board, mover, ids2) - before)


def build_cycle(st: XiangqiState, rng: random.Random, prefer_check: float, prefer_chase: float = 0.0) -> Optional[List[str]]:
    """Two reversible moves per side, played back and forth twice (third occurrence)."""
    seq: List[str] = []
    sim = st.clone()
    half: List[str] = []
    for _ in range(2):
        cands = reversible_moves(sim)
        if not cands:
            return None
        checking = []
        for a in cands:
            c = sim.clone()
            c.apply_action(a)
            if c._history[-1].in_check:
                checking.append(a)
        pool = checking if checking and rng.random() < prefer_check else cands
        if rng.random() < prefer_chase:
            chasing = [a for a in cands if _fresh_chase(sim, a)]
            pool = chasing or pool
        a = rng.choice(pool)
        half.append(action_to_iccs(a))
        sim.apply_action(a)
        if sim.is_terminal():
            return None
    back = [m[2:] + m[:2] for m in half]
    cycle = [half[0], half[1], back[0], back[1]]
    seq = cycle * 3
    return seq


def _our_final_reason(start: XiangqiState, seq: List[str]) -> str:
    st = start.clone()
    for mv in seq:
        a = iccs_to_action(mv)
        if a not in st.legal_actions():
            return "illegal"
        st.apply_action(a)
        if st.is_terminal():
            return st.terminal_reason()
    return "none"


def check_judge(pf: PikafishUCI, rng: random.Random, n_cycles: int, prefer_check: float,
                prefer_chase: float = 0.0) -> Dict:
    stats = {"cycles": 0, "plies_compared": 0, "judged": {}, "ambiguous": 0, "ambiguous_cases": []}
    mismatches: List[Dict] = []
    while stats["cycles"] < n_cycles:
        start = random_position(rng, 20, 160)
        if rng.random() < 0.15:
            start = XiangqiState.from_fen(f"{start.to_fen()} - - {rng.randint(108, 118)} 1")
        seq = None
        for _ in range(12):  # oversample cycles that our rules judge as check/chase
            cand = build_cycle(start, rng, prefer_check, prefer_chase)
            if cand is None:
                continue
            seq = cand
            if _our_final_reason(start, cand) in ("perpetual_check", "perpetual_chase"):
                break
        if seq is None:
            continue
        stats["cycles"] += 1
        st = start.clone()
        fen = engine_fen(start)
        for j, mv in enumerate(seq):
            a = iccs_to_action(mv)
            if a not in st.legal_actions():
                break
            mover = st.current_player()
            st.apply_action(a)
            ours = classify_ours(st, mover)
            theirs = classify_engine(pf.score_of_move(fen, seq[:j], mv))
            stats["plies_compared"] += 1
            if ours == "mate":
                break
            if ours != "none":
                stats["judged"][st.terminal_reason()] = stats["judged"].get(st.terminal_reason(), 0) + 1
            if ours == theirs or (ours == "none" and theirs in ("win", "loss") and False):
                pass
            elif ours == "none" and theirs == "draw":
                stats["ambiguous"] += 1
                stats["ambiguous_cases"].append({"fen": fen, "moves": seq[: j + 1]})
            elif ours == "none" and theirs in ("win", "loss", "none"):
                pass  # engine found a tactical mate / eval: not a rule judgement
            else:
                mismatches.append({"fen": fen, "moves": seq[: j + 1], "ours": ours, "engine": theirs,
                                   "reason": st.terminal_reason()})
            if st.is_terminal():
                break
    stats["mismatches"] = mismatches
    return stats


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", default=None, help="Pikafish binary (default: $PIKAFISH_PATH)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--positions", type=int, default=200)
    ap.add_argument("--perft2-every", type=int, default=20)
    ap.add_argument("--cycles", type=int, default=100)
    ap.add_argument("--prefer-check", type=float, default=0.5)
    ap.add_argument("--prefer-chase", type=float, default=0.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    path = args.engine or pikafish_path_from_env()
    if not path:
        print("Pikafish not found: set PIKAFISH_PATH or pass --engine", file=sys.stderr)
        return 2
    rng = random.Random(args.seed)
    with PikafishUCI(path) as pf:
        report = {
            "metadata": dict(VERSION_METADATA),
            "seed": args.seed,
            "movegen": check_movegen(pf, rng, args.positions, args.perft2_every),
            "judge": check_judge(pf, rng, args.cycles, args.prefer_check, args.prefer_chase),
        }
    text = json.dumps(report, indent=2)
    if args.out:
        Path(args.out).write_text(text)
    print(text if len(text) < 20000 else text[:20000])
    bad = report["movegen"]["mismatches"] or report["judge"]["mismatches"]
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
