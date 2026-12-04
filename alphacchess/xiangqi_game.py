from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

from . import rules_v2
from .rules_v2 import RULES_V1, RULES_V2, HistEntry
from .versions import VERSION_METADATA

BOARD_RANKS = 10
BOARD_FILES = 9
ACTION_SPACE_SIZE = BOARD_RANKS * BOARD_FILES * BOARD_RANKS * BOARD_FILES

RED = 1
BLACK = -1

PIECE_TO_PLANE = {
    "K": 0,
    "A": 1,
    "B": 2,
    "N": 3,
    "R": 4,
    "C": 5,
    "P": 6,
    "k": 7,
    "a": 8,
    "b": 9,
    "n": 10,
    "r": 11,
    "c": 12,
    "p": 13,
}

INITIAL_FEN = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w"


def to_square(r: int, c: int) -> int:
    return r * BOARD_FILES + c


def from_square(sq: int) -> Tuple[int, int]:
    return sq // BOARD_FILES, sq % BOARD_FILES


def encode_action(from_sq: int, to_sq: int) -> int:
    return from_sq * 90 + to_sq


def decode_action(action: int) -> Tuple[int, int]:
    return action // 90, action % 90


def color_of(piece: str) -> int:
    return RED if piece.isupper() else BLACK


def in_palace(color: int, r: int, c: int) -> bool:
    if c < 3 or c > 5:
        return False
    if color == RED:
        return 7 <= r <= 9
    return 0 <= r <= 2


def crossed_river(color: int, r: int) -> bool:
    return r <= 4 if color == RED else r >= 5


@dataclass
class Move:
    from_sq: int
    to_sq: int


class XiangqiGame:
    def __init__(self, rules_version: str = RULES_V2):
        if rules_version not in rules_v2.SUPPORTED_RULES_VERSIONS:
            raise ValueError(f"Unsupported rules_version {rules_version!r}")
        self.rules_version = rules_version

    def new_initial_state(self) -> "XiangqiState":
        return XiangqiState.from_fen(INITIAL_FEN, rules_version=self.rules_version)

    def num_distinct_actions(self) -> int:
        return ACTION_SPACE_SIZE

    def observation_tensor_shape(self) -> Tuple[int, int, int]:
        return (15, BOARD_RANKS, BOARD_FILES)


class XiangqiState:
    def __init__(
        self,
        board: List[List[str]],
        current_player: int,
        move_number: int = 0,
        rules_version: str = RULES_V2,
        rule60: int = 0,
    ):
        if rules_version not in rules_v2.SUPPORTED_RULES_VERSIONS:
            raise ValueError(f"Unsupported rules_version {rules_version!r}")
        self.board = board
        self._current_player = current_player
        self.move_number = move_number
        self.rules_version = rules_version
        self._winner: Optional[int] = None
        self._terminal_reason: Optional[str] = None
        # Rules v2 bookkeeping (Pikafish StateInfo: rule60, check10, repWindow + history).
        self.rule60 = rule60
        self._check10: Dict[int, int] = {RED: 0, BLACK: 0}
        self._rep_window = 0
        self._history: List[HistEntry] = []
        if rules_version == RULES_V2:
            self._history.append(self._hist_entry(None, False))

    @classmethod
    def from_fen(cls, fen: str, rules_version: str = RULES_V2) -> "XiangqiState":
        fields = fen.strip().split()
        board_part, side = fields[:2]
        # Optional Pikafish/UCI fields: "<board> <side> - - <rule60 plies> <fullmove>".
        rule60 = int(fields[4]) if len(fields) >= 5 and fields[4].isdigit() else 0
        if not 0 <= rule60 < rules_v2.RULE60_LIMIT_PLIES:
            raise ValueError("FEN rule60 counter out of range")
        ranks = board_part.split("/")
        if len(ranks) != BOARD_RANKS:
            raise ValueError("Invalid FEN rank count")
        board: List[List[str]] = []
        for rank in ranks:
            row: List[str] = []
            for ch in rank:
                if ch.isdigit():
                    row.extend(["."] * int(ch))
                else:
                    row.append(ch)
            if len(row) != BOARD_FILES:
                raise ValueError("Invalid FEN row width")
            board.append(row)
        current = RED if side.lower() in ("w", "r") else BLACK
        st = cls(board, current, rules_version=rules_version, rule60=rule60)
        st._recompute_winner()
        return st

    def clone(self) -> "XiangqiState":
        cloned = XiangqiState(
            [row[:] for row in self.board], self._current_player, self.move_number, rules_version=RULES_V1
        )
        cloned.rules_version = self.rules_version
        cloned._winner = self._winner
        cloned._terminal_reason = self._terminal_reason
        cloned.rule60 = self.rule60
        cloned._check10 = dict(self._check10)
        cloned._rep_window = self._rep_window
        cloned._history = list(self._history)
        return cloned

    def _hist_entry(self, move: Optional[Tuple[Tuple[int, int], Tuple[int, int]]], captured: bool) -> HistEntry:
        g = self._locate_general(self._current_player)
        in_check = g is not None and self._is_in_check(self._current_player)
        return HistEntry(
            key=rules_v2.position_key(self.board, self._current_player == RED),
            in_check=in_check,
            move=move,
            captured=captured,
        )

    def current_player(self) -> int:
        return self._current_player

    def is_terminal(self) -> bool:
        if self._winner is not None:
            return True
        if not self.legal_actions():
            self._winner = -self._current_player
            self._terminal_reason = "no_legal_moves"
            return True
        return False

    def returns(self) -> List[float]:
        if not self.is_terminal():
            return [0.0, 0.0]
        if self._winner == RED:
            return [1.0, -1.0]
        if self._winner == BLACK:
            return [-1.0, 1.0]
        return [0.0, 0.0]

    def terminal_reason(self) -> str:
        if not self.is_terminal():
            return "none"
        return self._terminal_reason or "unknown"

    def observation_tensor(self) -> List[List[List[int]]]:
        planes = [[[0 for _ in range(BOARD_FILES)] for _ in range(BOARD_RANKS)] for _ in range(15)]
        for r in range(BOARD_RANKS):
            for c in range(BOARD_FILES):
                piece = self.board[r][c]
                if piece in PIECE_TO_PLANE:
                    planes[PIECE_TO_PLANE[piece]][r][c] = 1
        stm_value = 1 if self._current_player == RED else 0
        for r in range(BOARD_RANKS):
            for c in range(BOARD_FILES):
                planes[14][r][c] = stm_value
        return planes

    def legal_actions(self) -> List[int]:
        actions: List[int] = []
        for r in range(BOARD_RANKS):
            for c in range(BOARD_FILES):
                piece = self.board[r][c]
                if piece == "." or color_of(piece) != self._current_player:
                    continue
                from_sq = to_square(r, c)
                for nr, nc in self._pseudo_piece_moves(r, c, piece):
                    captured = self.board[nr][nc]
                    self.board[nr][nc] = piece
                    self.board[r][c] = "."
                    ok = not self._is_in_check(self._current_player)
                    self.board[r][c] = piece
                    self.board[nr][nc] = captured
                    if ok:
                        actions.append(encode_action(from_sq, to_square(nr, nc)))
        return sorted(set(actions))

    def apply_action(self, action: int) -> None:
        from_sq, to_sq = decode_action(action)
        fr, fc = from_square(from_sq)
        tr, tc = from_square(to_sq)
        piece = self.board[fr][fc]
        if piece == ".":
            raise ValueError("No piece at source")
        if color_of(piece) != self._current_player:
            raise ValueError("Wrong side piece")
        legal = set(self.legal_actions())
        if action not in legal:
            raise ValueError(f"Illegal action {action}")
        captured = self.board[tr][tc]
        self.board[tr][tc] = piece
        self.board[fr][fc] = "."
        self._current_player = -self._current_player
        self.move_number += 1
        self._recompute_winner()
        if self.rules_version == RULES_V2:
            self._after_move_v2(((fr, fc), (tr, tc)), captured != ".")

    def _after_move_v2(self, move: Tuple[Tuple[int, int], Tuple[int, int]], is_capture: bool) -> None:
        mover = -self._current_player
        prev = self._history[-1]
        entry = self._hist_entry(move, is_capture)
        self._history.append(entry)
        # Pikafish do_move(): rule60 / check10 bookkeeping.
        gives_check = entry.in_check
        counts = True
        if gives_check:
            self._check10[mover] += 1
            counts = self._check10[mover] <= rules_v2.CHECK10_LIMIT
        if counts:
            if self._check10[-mover] > rules_v2.CHECK10_LIMIT and prev.in_check:
                self._check10[-mover] += 1
            else:
                self.rule60 += 1
        self._rep_window += 1
        if is_capture:
            self._check10 = {RED: 0, BLACK: 0}
            self.rule60 = 0
            self._rep_window = 0
        if self._winner is None:
            self._judge_v2()

    def _judge_v2(self) -> None:
        """Root-level Pikafish rule_judge: repetition, rule 60, insufficient material."""
        stm = self._current_player
        rep = rules_v2.judge_repetition(self._history, self._rep_window)
        if rep is not None:
            res, reason = rep
            self._winner = 0 if res == rules_v2.DRAW else (stm if res == rules_v2.WIN else -stm)
            self._terminal_reason = reason
            return
        if self.rule60 >= rules_v2.RULE60_LIMIT_PLIES:
            if self.legal_actions():
                self._winner, self._terminal_reason = 0, "rule60_draw"
            else:
                self._winner, self._terminal_reason = -stm, "no_legal_moves"
            return
        level = rules_v2.insufficient_material_level(self.board)
        if level == "none":
            return
        if level == "mate":
            legal = self.legal_actions()
            if not legal:
                self._winner, self._terminal_reason = -stm, "no_legal_moves"
                return
            for a in legal:
                sim = self.clone()
                sim.rules_version = RULES_V1  # plain move application for the mate probe
                sim.apply_action(a)
                if not sim.legal_actions():
                    return  # a mate in one exists: not a draw yet
        self._winner, self._terminal_reason = 0, "insufficient_material"

    def _locate_general(self, color: int) -> Optional[Tuple[int, int]]:
        target = "K" if color == RED else "k"
        for r in range(BOARD_RANKS):
            for c in range(BOARD_FILES):
                if self.board[r][c] == target:
                    return r, c
        return None

    def _recompute_winner(self) -> None:
        red_g = self._locate_general(RED)
        black_g = self._locate_general(BLACK)
        if red_g is None and black_g is None:
            self._winner = 0
            self._terminal_reason = "both_generals_missing"
        elif red_g is None:
            self._winner = BLACK
            self._terminal_reason = "red_general_captured"
        elif black_g is None:
            self._winner = RED
            self._terminal_reason = "black_general_captured"
        else:
            self._winner = None
            self._terminal_reason = None

    def _is_in_check(self, color: int) -> bool:
        g = self._locate_general(color)
        if g is None:
            return True
        gr, gc = g
        for r in range(BOARD_RANKS):
            for c in range(BOARD_FILES):
                piece = self.board[r][c]
                if piece == "." or color_of(piece) == color:
                    continue
                for nr, nc in self._pseudo_piece_moves(r, c, piece, attacks_only=True):
                    if nr == gr and nc == gc:
                        return True
        # flying general rule
        other = self._locate_general(-color)
        if other and other[1] == gc:
            step = 1 if other[0] > gr else -1
            rr = gr + step
            blocked = False
            while rr != other[0]:
                if self.board[rr][gc] != ".":
                    blocked = True
                    break
                rr += step
            if not blocked:
                return True
        return False

    def _pseudo_piece_moves(self, r: int, c: int, piece: str, attacks_only: bool = False) -> List[Tuple[int, int]]:
        color = color_of(piece)
        out: List[Tuple[int, int]] = []

        def add(nr: int, nc: int):
            if 0 <= nr < BOARD_RANKS and 0 <= nc < BOARD_FILES:
                target = self.board[nr][nc]
                if target == "." or color_of(target) != color:
                    out.append((nr, nc))

        kind = piece.upper()
        if kind == "K":
            for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                nr, nc = r + dr, c + dc
                if in_palace(color, nr, nc):
                    add(nr, nc)
            # flying general capture
            step = -1 if color == RED else 1
            rr = r + step
            while 0 <= rr < BOARD_RANKS:
                target = self.board[rr][c]
                if target != ".":
                    if target.upper() == "K" and color_of(target) != color:
                        out.append((rr, c))
                    break
                rr += step
        elif kind == "A":
            for dr, dc in [(-1, -1), (-1, 1), (1, -1), (1, 1)]:
                nr, nc = r + dr, c + dc
                if in_palace(color, nr, nc):
                    add(nr, nc)
        elif kind == "B":
            for dr, dc in [(-2, -2), (-2, 2), (2, -2), (2, 2)]:
                nr, nc = r + dr, c + dc
                eye_r, eye_c = r + dr // 2, c + dc // 2
                if not (0 <= nr < BOARD_RANKS and 0 <= nc < BOARD_FILES):
                    continue
                if self.board[eye_r][eye_c] != ".":
                    continue
                if color == RED and nr < 5:
                    continue
                if color == BLACK and nr > 4:
                    continue
                add(nr, nc)
        elif kind == "N":
            for dr, dc, lr, lc in [
                (-2, -1, -1, 0), (-2, 1, -1, 0), (2, -1, 1, 0), (2, 1, 1, 0),
                (-1, -2, 0, -1), (1, -2, 0, -1), (-1, 2, 0, 1), (1, 2, 0, 1),
            ]:
                leg_r, leg_c = r + lr, c + lc
                if not (0 <= leg_r < BOARD_RANKS and 0 <= leg_c < BOARD_FILES):
                    continue
                if self.board[leg_r][leg_c] != ".":
                    continue
                nr, nc = r + dr, c + dc
                add(nr, nc)
        elif kind == "R":
            out.extend(self._ray_moves(r, c, color, cannon=False))
        elif kind == "C":
            out.extend(self._ray_moves(r, c, color, cannon=True))
        elif kind == "P":
            dr = -1 if color == RED else 1
            add(r + dr, c)
            if crossed_river(color, r):
                add(r, c - 1)
                add(r, c + 1)
        return out

    def _ray_moves(self, r: int, c: int, color: int, cannon: bool) -> List[Tuple[int, int]]:
        out: List[Tuple[int, int]] = []
        for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = r + dr, c + dc
            jumped = False
            while 0 <= nr < BOARD_RANKS and 0 <= nc < BOARD_FILES:
                target = self.board[nr][nc]
                if not cannon:
                    if target == ".":
                        out.append((nr, nc))
                    else:
                        if color_of(target) != color:
                            out.append((nr, nc))
                        break
                else:
                    if not jumped:
                        if target == ".":
                            out.append((nr, nc))
                        else:
                            jumped = True
                    else:
                        if target != ".":
                            if color_of(target) != color:
                                out.append((nr, nc))
                            break
                nr += dr
                nc += dc
        return out

    def to_fen(self) -> str:
        ranks = []
        for r in range(BOARD_RANKS):
            empties = 0
            out = ""
            for c in range(BOARD_FILES):
                piece = self.board[r][c]
                if piece == ".":
                    empties += 1
                else:
                    if empties:
                        out += str(empties)
                        empties = 0
                    out += piece
            if empties:
                out += str(empties)
            ranks.append(out)
        side = "w" if self._current_player == RED else "b"
        return f"{'/'.join(ranks)} {side}"

    def version_metadata(self) -> Dict[str, str]:
        meta = dict(VERSION_METADATA)
        meta["rules_version"] = self.rules_version
        return meta
