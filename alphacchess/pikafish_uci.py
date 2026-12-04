"""Minimal UCI client for Pikafish, used as a correctness oracle in cross-checks.

The engine path comes from the ``PIKAFISH_PATH`` environment variable (never from a
versioned config). Pikafish is optional: nothing in the core path imports this module.
"""

from __future__ import annotations

import os
import subprocess
from typing import List, Optional, Sequence, Set, Tuple


def pikafish_path_from_env() -> Optional[str]:
    path = os.environ.get("PIKAFISH_PATH")
    return path if path and os.path.isfile(path) else None


class PikafishUCI:
    def __init__(self, path: str, threads: int = 1, hash_mb: int = 16):
        self.proc = subprocess.Popen(
            [path],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            bufsize=1,
            cwd=os.path.dirname(os.path.abspath(path)),
        )
        self._send("uci")
        self._read_until("uciok")
        self._send(f"setoption name Threads value {threads}")
        self._send(f"setoption name Hash value {hash_mb}")
        self._sync()

    def _send(self, line: str) -> None:
        assert self.proc.stdin is not None
        self.proc.stdin.write(line + "\n")
        self.proc.stdin.flush()

    def _read_until(self, prefix: str) -> List[str]:
        assert self.proc.stdout is not None
        lines: List[str] = []
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Pikafish exited unexpectedly")
            line = line.rstrip("\n")
            lines.append(line)
            if line.startswith(prefix):
                return lines

    def _sync(self) -> None:
        self._send("isready")
        self._read_until("readyok")

    def _position(self, fen: str, moves: Sequence[str]) -> None:
        cmd = f"position fen {fen}"
        if moves:
            cmd += " moves " + " ".join(moves)
        self._send(cmd)

    def legal_moves(self, fen: str, moves: Sequence[str] = ()) -> Set[str]:
        """Legal moves (ICCS) via ``go perft 1``."""
        self._position(fen, moves)
        self._send("go perft 1")
        out: Set[str] = set()
        for line in self._read_until("Nodes searched"):
            if ":" in line and len(line.split(":")[0].strip()) == 4:
                out.add(line.split(":")[0].strip())
        return out

    def perft(self, fen: str, depth: int, moves: Sequence[str] = ()) -> int:
        self._position(fen, moves)
        self._send(f"go perft {depth}")
        last = self._read_until("Nodes searched")[-1]
        return int(last.split(":")[1])

    def score_of_move(self, fen: str, moves: Sequence[str], move: str, depth: int = 1) -> Tuple[str, int]:
        """Root score ('cp' or 'mate', value) of searching only ``move`` after ``moves``."""
        self._send("ucinewgame")
        self._sync()
        self._position(fen, moves)
        self._send(f"go depth {depth} searchmoves {move}")
        score: Optional[Tuple[str, int]] = None
        for line in self._read_until("bestmove"):
            parts = line.split()
            if parts[:1] == ["info"] and "score" in parts:
                i = parts.index("score")
                score = (parts[i + 1], int(parts[i + 2]))
        if score is None:
            raise RuntimeError("no score reported")
        return score

    def close(self) -> None:
        try:
            self._send("quit")
            self.proc.wait(timeout=5)
        except Exception:  # pragma: no cover - best effort shutdown
            self.proc.kill()

    def __enter__(self) -> "PikafishUCI":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
