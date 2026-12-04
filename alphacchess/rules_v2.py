"""Rules v2: game-ending rules beyond checkmate, ported from Pikafish.

Reference: Pikafish ``src/position.cpp`` (``Position::rule_judge``, ``detect_chases``,
``chased``, ``chase_legal``, ``update_blockers``) and the rule60 / check10 bookkeeping in
``Position::do_move``. Behaviour is that of ``rule_judge`` called at the root (``ply == 0``):

* Repetition: judged when the current position occurs for the third time since the last
  capture. If one side gave check on every one of its moves in the window and the other
  did not, the checking side loses; if both did, draw. Otherwise perpetual-chase detection
  decides (chasing side loses; both or neither chasing -> draw).
* Rule 60: 120 plies without capture -> draw, unless the side to move has no legal move.
  Checks beyond a side's tenth do not advance the counter (Pikafish ``check10``).
* Insufficient material (no pawns and only the cannon/advisor/bishop patterns Pikafish
  lists) -> draw, with a mate-in-one exception for the ``MATE_DRAW`` level.

The implementation favours readability over speed: it is the correctness oracle for the
future fast core, not a search-time component.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Dict, List, Optional, Set, Tuple

if TYPE_CHECKING:  # pragma: no cover
    from .xiangqi_game import XiangqiState

RULES_V1 = "v1_python_rules"
RULES_V2 = "v2_pikafish_compat"
SUPPORTED_RULES_VERSIONS = (RULES_V1, RULES_V2)

RULE60_LIMIT_PLIES = 120
CHECK10_LIMIT = 10

Square = Tuple[int, int]

# Judgement relative to the side to move in the judged position.
WIN = 1
LOSS = -1
DRAW = 0


@dataclass(frozen=True)
class HistEntry:
    """One position in the game history (index 0 is the start position)."""

    key: str  # 90 board chars + side char ('w'/'b'); identifies the position
    in_check: bool  # side to move is in check
    move: Optional[Tuple[Square, Square]]  # move that produced this position
    captured: bool  # that move was a capture


def position_key(board: List[List[str]], side_is_red: bool) -> str:
    return "".join("".join(row) for row in board) + ("w" if side_is_red else "b")


def board_from_key(key: str) -> List[List[str]]:
    return [list(key[r * 9 : (r + 1) * 9]) for r in range(10)]


def _color(piece: str) -> int:
    return 1 if piece.isupper() else -1


def _own_half(color: int, r: int) -> bool:
    return r >= 5 if color == 1 else r <= 4


def _state(board: List[List[str]], side: int) -> "XiangqiState":
    from .xiangqi_game import XiangqiState

    return XiangqiState(board, side, rules_version=RULES_V1)


def _chase_legal(st: "XiangqiState", color: int, frm: Square, to: Square) -> bool:
    """Move of ``color`` from ``frm`` to ``to`` does not leave its own general attacked."""
    b = st.board
    piece, captured = b[frm[0]][frm[1]], b[to[0]][to[1]]
    b[to[0]][to[1]] = piece
    b[frm[0]][frm[1]] = "."
    ok = not st._is_in_check(color)
    b[frm[0]][frm[1]] = piece
    b[to[0]][to[1]] = captured
    return ok


def _knight_leg(knight: Square, target: Square) -> Square:
    dr, dc = target[0] - knight[0], target[1] - knight[1]
    if abs(dr) == 2:
        return knight[0] + dr // 2, knight[1]
    return knight[0], knight[1] + dc // 2


def _blockers_and_pinners(st: "XiangqiState", color: int) -> Tuple[Set[Square], Set[Square]]:
    """Pikafish ``update_blockers<color>``: blockers of ``color``'s general and the enemy
    snipers that pin one of ``color``'s pieces."""
    b = st.board
    g = st._locate_general(color)
    blockers: Set[Square] = set()
    pinners: Set[Square] = set()
    if g is None:
        return blockers, pinners
    kr, kc = g
    line_snipers: List[Square] = []
    knight_snipers: List[Square] = []
    for r in range(10):
        for c in range(9):
            p = b[r][c]
            if p == "." or _color(p) == color:
                continue
            t = p.upper()
            if t in "RCK" and (r == kr) != (c == kc):
                line_snipers.append((r, c))
            elif t == "N" and sorted((abs(r - kr), abs(c - kc))) == [1, 2]:
                knight_snipers.append((r, c))
    non_cannon = {s for s in line_snipers + knight_snipers if b[s[0]][s[1]].upper() != "C"}

    def occupied(sq: Square, cannon: bool) -> bool:
        if b[sq[0]][sq[1]] == ".":
            return False
        return cannon or sq not in non_cannon

    for s in line_snipers:
        is_cannon = b[s[0]][s[1]].upper() == "C"
        if s[0] == kr:
            step = 1 if s[1] > kc else -1
            between = [(kr, c) for c in range(kc + step, s[1], step)]
        else:
            step = 1 if s[0] > kr else -1
            between = [(r, kc) for r in range(kr + step, s[0], step)]
        blk = [sq for sq in between if occupied(sq, is_cannon)]
        if (not is_cannon and len(blk) == 1) or (is_cannon and len(blk) == 2):
            blockers.update(blk)
            if any(_color(b[sq[0]][sq[1]]) == color for sq in blk):
                pinners.add(s)
    for s in knight_snipers:
        leg = _knight_leg(s, (kr, kc))
        if occupied(leg, cannon=False):
            blockers.add(leg)
            if _color(b[leg[0]][leg[1]]) == color:
                pinners.add(s)
    return blockers, pinners


def chased(board: List[List[str]], color: int, ids: Dict[Square, int]) -> Set[int]:
    """Pikafish ``Position::chased(color)``: ids of enemy pieces that ``color`` chases."""
    st = _state([row[:] for row in board], color)
    b = st.board
    blockers, pinners = _blockers_and_pinners(st, color)
    out: Set[int] = set()
    for r in range(10):
        for c in range(9):
            p = b[r][c]
            if p == "." or _color(p) != color or p.upper() in "KP":
                continue
            frm = (r, c)
            atype = p.upper()
            targets = []
            for tr, tc in st._pseudo_piece_moves(r, c, p):
                v = b[tr][tc]
                if v == "." or _color(v) == color:
                    continue
                vt = v.upper()
                if frm in blockers:
                    if (tr, tc) in pinners and vt != "K":
                        targets.append((tr, tc))
                elif vt not in "KP" or (vt == "P" and _own_half(color, tr)):
                    targets.append((tr, tc))
            for to in targets:
                if not _chase_legal(st, color, frm, to):
                    continue
                vt = b[to[0]][to[1]].upper()
                if atype in "NC" and vt == "R":
                    out.add(ids[to])
                elif atype in "AB" and vt in "RCN":
                    out.add(ids[to])
                elif not _has_recapture(st, color, frm, to):
                    if atype == vt:
                        leg_blocked = False
                        if atype == "N":
                            leg = _knight_leg(to, frm)
                            leg_blocked = b[leg[0]][leg[1]] != "."
                        if leg_blocked or not _chase_legal(st, -color, to, frm):
                            out.add(ids[to])
                    else:
                        out.add(ids[to])
    return out


def _has_recapture(st: "XiangqiState", color: int, frm: Square, to: Square) -> bool:
    """After ``color`` captures on ``to``, can the victim legally capture back on ``to``?"""
    b = st.board
    piece, victim = b[frm[0]][frm[1]], b[to[0]][to[1]]
    b[to[0]][to[1]] = piece
    b[frm[0]][frm[1]] = "."
    try:
        for r in range(10):
            for c in range(9):
                q = b[r][c]
                if q == "." or _color(q) == color:
                    continue
                # Pikafish attackers_to(): the general only recaptures from an adjacent
                # palace square (flying-general captures never target a non-general).
                for tr, tc in st._pseudo_piece_moves(r, c, q):
                    if (tr, tc) != to:
                        continue
                    if q.upper() == "K" and abs(tr - r) + abs(tc - c) != 1:
                        continue
                    if _chase_legal(st, -color, (r, c), to):
                        return True
        return False
    finally:
        b[frm[0]][frm[1]] = piece
        b[to[0]][to[1]] = victim


def detect_chases(hist: List[HistEntry], d: int) -> int:
    """Pikafish ``detect_chases(d)`` over the last ``d`` moves, relative to the side to move."""
    n = len(hist)
    window = hist[n - 1 - d :]  # P_0 .. P_d
    if any(e.in_check for e in window[1:]):
        return DRAW
    start = board_from_key(window[0].key)
    ids: Dict[Square, int] = {}
    for r in range(10):
        for c in range(9):
            if start[r][c] != ".":
                ids[(r, c)] = len(ids)
    chase: Dict[int, Optional[Set[int]]] = {1: None, -1: None}
    for k in range(1, d + 1):
        before_key, after_entry = window[k - 1].key, window[k]
        mover = 1 if before_key[-1] == "w" else -1
        frm, to = after_entry.move
        new_ids = dict(ids)
        new_ids[to] = new_ids.pop(frm)
        if chase[mover] is not None and not chase[mover]:
            ids = new_ids
            continue
        before = chased(board_from_key(before_key), mover, ids)
        after = chased(board_from_key(after_entry.key), mover, new_ids)
        ids = new_ids
        fresh = after - before
        chase[mover] = fresh if chase[mover] is None else chase[mover] & fresh
    us = 1 if window[-1].key[-1] == "w" else -1
    chase_us, chase_them = bool(chase[us]), bool(chase[-us])
    if chase_us != chase_them:
        return LOSS if chase_us else WIN
    return DRAW


def judge_repetition(hist: List[HistEntry], rep_window: int) -> Optional[Tuple[int, str]]:
    """Root-level (ply 0) repetition part of Pikafish ``rule_judge``."""
    if rep_window < 4:
        return None
    cur = hist[-1]

    def prev(i: int) -> HistEntry:
        return hist[-1 - i]

    cnt = 0
    check_them = cur.in_check and prev(2).in_check
    check_us = prev(1).in_check and prev(3).in_check
    i = 4
    while i <= rep_window:
        stp = prev(i)
        check_them = check_them and stp.in_check
        if stp.key == cur.key:
            cnt += 1
            if cnt == 2:
                if not check_them and not check_us:
                    res = detect_chases(hist, i)
                    reason = {DRAW: "repetition_draw", WIN: "perpetual_chase", LOSS: "perpetual_chase"}[res]
                else:
                    res = WIN if not check_us else (LOSS if not check_them else DRAW)
                    reason = "repetition_draw" if res == DRAW else "perpetual_check"
                return res, reason
        if i + 1 <= rep_window:
            check_us = check_us and prev(i + 1).in_check
        i += 2
    return None


def insufficient_material_level(board: List[List[str]]) -> str:
    """Pikafish draw-by-insufficient-material level: 'none', 'direct' or 'mate'."""
    counts: Dict[str, int] = {}
    for row in board:
        for p in row:
            if p != ".":
                counts[p] = counts.get(p, 0) + 1

    def n(piece: str, color: int) -> int:
        return counts.get(piece.upper() if color == 1 else piece.lower(), 0)

    if n("P", 1) or n("P", -1):
        return "none"

    def majors(color: int) -> Tuple[int, int, int]:
        return n("R", color), n("C", color), n("N", color)

    total = [sum(majors(1)), sum(majors(-1))]
    if total == [0, 0]:
        return "direct"
    one_cannon = {c for c in (1, -1) if majors(c) == (0, 1, 0)}
    if sorted(total) == [0, 1] and one_cannon:
        cs = one_cannon.pop()
        if n("A", cs) == 0:
            if n("A", -cs) == 0:
                return "direct"
            if n("A", -cs) == 1:
                return "direct" if n("B", cs) == 0 else "mate"
            if n("B", cs) == 0:
                return "mate"
    if majors(1) == (0, 1, 0) and majors(-1) == (0, 1, 0) and n("A", 1) + n("A", -1) == 0:
        return "direct" if n("B", 1) + n("B", -1) == 0 else "mate"
    return "none"
