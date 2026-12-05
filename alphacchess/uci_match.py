"""Engine-vs-engine matches over UCI, refereed by our rules core.

Both engines receive ``position fen <start> moves ...`` with the full move list, so their own
repetition logic sees the whole game. Every move is checked and every position judged by the
referee (``xq_core.Position`` if the extension is built, otherwise the Python reference
``XiangqiState``; both follow rules ``v2_pikafish_compat``).

Match semantics (same as benchmark v1): no resignation, no draw adjudication, reaching
``max_plies`` is a draw. An engine that returns an illegal move, ``(none)`` in a
non-terminal position, or dies, loses the game.
"""

from __future__ import annotations

import math
import os
import queue
import random
import shlex
import subprocess
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

from alphacchess.notation import action_to_iccs, iccs_to_action
from alphacchess.xiangqi_game import INITIAL_FEN, XiangqiState

START_FEN = f"{INITIAL_FEN} - - 0 1"


class EngineError(RuntimeError):
    pass


class UciEngine:
    """A UCI engine process. Every read waits at most ``timeout`` seconds for the next line:
    an engine that stops answering (crashed search thread, deadlock) is killed and raises
    EngineError instead of blocking a match or a data generator forever; ``restart()`` brings it
    back with the same options."""

    DEFAULT_TIMEOUT = 600.0  # seconds without any output line

    def __init__(self, command: str, options: Optional[Dict[str, str]] = None, cwd: Optional[str] = None,
                 timeout: Optional[float] = DEFAULT_TIMEOUT):
        argv = shlex.split(command)
        if cwd is None and os.path.isfile(argv[0]):
            cwd = os.path.dirname(os.path.abspath(argv[0]))  # Pikafish loads its net from cwd
            argv[0] = os.path.abspath(argv[0])
        self.command = command
        self._argv, self._cwd = argv, cwd
        self.timeout = timeout
        self.name = command
        self.options = dict(options or {})
        self._start()

    def _start(self) -> None:
        self.proc = subprocess.Popen(
            self._argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
            text=True, bufsize=1, cwd=self._cwd,
        )
        # A reader thread feeds a queue so reads can time out (portable; select() does not
        # work on Windows pipes). None marks end of output.
        self._lines: "queue.Queue[Optional[str]]" = queue.Queue()
        threading.Thread(target=self._pump, args=(self.proc.stdout, self._lines), daemon=True).start()
        self.send("uci")
        for line in self.read_until("uciok"):
            if line.startswith("id name "):
                self.name = line[len("id name "):].strip()
        for k, v in self.options.items():
            self.send(f"setoption name {k} value {v}")
        self.init_lines = self.sync()  # e.g. "info string error: ..." while loading a network

    def send(self, line: str) -> None:
        try:
            assert self.proc.stdin is not None
            self.proc.stdin.write(line + "\n")
            self.proc.stdin.flush()
        except (BrokenPipeError, OSError) as e:
            raise EngineError(f"{self.name}: cannot write ({e})") from e

    @staticmethod
    def _pump(stdout, lines: "queue.Queue[Optional[str]]") -> None:
        try:
            for line in stdout:
                lines.put(line.rstrip("\n"))
        except (OSError, ValueError):
            pass
        lines.put(None)

    def alive(self) -> bool:
        return self.proc.poll() is None

    def restart(self) -> None:
        """Kill the process if needed and start a fresh one with the same options."""
        self.close()
        self._start()

    def read_until(self, prefix: str) -> List[str]:
        lines: List[str] = []
        while True:
            try:
                line = self._lines.get(timeout=self.timeout)
            except queue.Empty:
                self.proc.kill()
                try:
                    self.proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    pass
                raise EngineError(f"{self.name}: no output for {self.timeout:.0f} s while waiting for "
                                  f"'{prefix}' (engine killed)") from None
            if line is None:
                raise EngineError(f"{self.name}: exited unexpectedly")
            lines.append(line)
            if line.startswith(prefix):
                return lines

    def sync(self) -> List[str]:
        self.send("isready")
        return self.read_until("readyok")

    def new_game(self) -> None:
        self.send("ucinewgame")
        self.sync()

    def search(self, fen: str, moves: Sequence[str], go: str) -> List[str]:
        """Run ``go`` on a position; returns every output line up to and including bestmove."""
        cmd = f"position fen {fen}" + (" moves " + " ".join(moves) if moves else "")
        self.send(cmd)
        self.send(f"go {go}")
        return self.read_until("bestmove")

    def best_move(self, fen: str, moves: Sequence[str], go: str) -> tuple[str, str]:
        """Returns (bestmove, last info line)."""
        cmd = f"position fen {fen}" + (" moves " + " ".join(moves) if moves else "")
        self.send(cmd)
        self.send(f"go {go}")
        lines = self.read_until("bestmove")
        info = next((l for l in reversed(lines[:-1]) if l.startswith("info") and " pv " in l), "")
        parts = lines[-1].split()
        return (parts[1] if len(parts) > 1 else "(none)"), info

    def close(self) -> None:
        try:
            self.send("quit")
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()
            try:
                self.proc.wait(timeout=5)
            except Exception:
                pass


class Referee:
    """Thin adapter over xq_core.Position / XiangqiState."""

    def __init__(self, fen: str, prefer_rust: bool = True):
        self.kind = "python"
        self.p = None
        if prefer_rust:
            try:
                import xq_core  # noqa: F401

                self.p = xq_core.Position(fen)
                self.kind = "xq_core"
            except ImportError:
                pass
        if self.p is None:
            self.p = XiangqiState.from_fen(fen)

    def legal_iccs(self) -> List[str]:
        return [action_to_iccs(a) for a in self.p.legal_actions()]

    def play(self, move: str) -> None:
        self.p.apply_action(iccs_to_action(move))

    def is_terminal(self) -> bool:
        return self.p.is_terminal()

    def reason(self) -> str:
        return self.p.terminal_reason()

    def fen(self) -> str:
        """Board + side to move (also used as the repetition key)."""
        return self.p.to_fen()

    def rule60(self) -> int:
        return int(self.p.rule60)

    def in_check(self) -> bool:
        return bool(self.p.in_check() if self.kind == "xq_core" else self.p._is_in_check(self.p.current_player()))

    def red_return(self) -> float:
        return float(self.p.returns()[0])

    def current_player(self) -> int:
        return self.p.current_player()  # +1 red, -1 black


@dataclass
class GameRecord:
    red: str
    black: str
    opening: List[str]
    moves: List[str] = field(default_factory=list)
    result: str = "*"  # "1-0" red wins, "0-1" black wins, "1/2-1/2"
    reason: str = ""
    referee: str = ""
    infos: List[str] = field(default_factory=list)


def random_opening(rng: random.Random, plies: int, prefer_rust: bool = True) -> List[str]:
    ref = Referee(START_FEN, prefer_rust)
    moves: List[str] = []
    for _ in range(plies):
        if ref.is_terminal():
            break
        m = rng.choice(ref.legal_iccs())
        ref.play(m)
        moves.append(m)
    return moves


def play_game(
    red: UciEngine, black: UciEngine, red_go: str, black_go: str, opening: Sequence[str],
    max_plies: int, prefer_rust: bool = True, keep_info: bool = False,
) -> GameRecord:
    ref = Referee(START_FEN, prefer_rust)
    rec = GameRecord(red=red.name, black=black.name, opening=list(opening), referee=ref.kind)
    for m in opening:
        ref.play(m)
        rec.moves.append(m)
    for e, loss in ((red, "0-1"), (black, "1-0")):
        try:
            e.new_game()
        except EngineError as err:
            rec.result, rec.reason = loss, f"engine_error: {err}"
            return rec
    while True:
        if ref.is_terminal():
            r = ref.red_return()
            rec.result = "1-0" if r > 0 else "0-1" if r < 0 else "1/2-1/2"
            rec.reason = ref.reason()
            return rec
        if len(rec.moves) >= max_plies:
            rec.result, rec.reason = "1/2-1/2", "max_plies"
            return rec
        red_to_move = ref.current_player() == 1
        eng, go = (red, red_go) if red_to_move else (black, black_go)
        loss = "0-1" if red_to_move else "1-0"
        try:
            mv, info = eng.best_move(START_FEN, rec.moves, go)
        except EngineError as e:
            rec.result, rec.reason = loss, f"engine_error: {e}"
            return rec
        if keep_info:
            rec.infos.append(info)
        if mv not in ref.legal_iccs():
            rec.result, rec.reason = loss, f"illegal_move {mv} by {eng.name}"
            return rec
        ref.play(mv)
        rec.moves.append(mv)


def elo_from_score(score: float, games: int) -> Dict[str, Optional[float]]:
    """Elo difference estimate with a ~95% interval (normal approximation)."""
    if games == 0 or score <= 0.0 or score >= 1.0:
        return {"elo": None, "elo_95_low": None, "elo_95_high": None}

    def elo(p: float) -> float:
        return -400.0 * math.log10(1.0 / p - 1.0)

    se = math.sqrt(score * (1 - score) / games)
    lo, hi = max(score - 1.96 * se, 1e-6), min(score + 1.96 * se, 1 - 1e-6)
    return {"elo": round(elo(score), 1), "elo_95_low": round(elo(lo), 1), "elo_95_high": round(elo(hi), 1)}
