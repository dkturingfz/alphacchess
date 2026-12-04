"""Distillation data from a UCI teacher engine (Pikafish): self-play games + labelled positions.

Design (docs/distill_data.md):

* Games: the teacher plays itself from the start position after ``opening_random_plies``
  uniformly random plies; during the first ``sample_plies`` plies the move is sampled among
  the MultiPV moves (softmax over expected score / ``sample_tau``, blunders beyond
  ``sample_max_drop`` excluded), afterwards the best move is played.
* Labels: a position chosen for labelling (probability ``label_fraction``) is searched with
  ``label_go`` and MultiPV ``label_multipv``; that same search also picks the move, so with
  ``label_fraction = 1`` there is one search per position. Unlabelled positions use the
  cheaper ``play_go`` search.
* Raw teacher output is stored (per MultiPV move: cp / mate score, the teacher's WDL, depth);
  training targets (policy distribution, value) are derived later by
  ``alphacchess.distill_loader`` so their calibration can change without regenerating.
* The observation encoding v1 has no history and no rule-60 counter, but the teacher's score
  depends on both. Each record carries ``rule60`` and repetition fields so the loader can
  filter positions whose label depends on history; full games are stored so any position
  can be rebuilt with its history.

Games are refereed by our rules core (``xq_core`` or the Python reference), rules
``v2_pikafish_compat``; reaching ``max_plies`` ends the game as a draw (reason ``max_plies``).
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from alphacchess.notation import iccs_to_action
from alphacchess.uci_match import START_FEN, EngineError, Referee, UciEngine

DISTILL_SCHEMA_VERSION = "pikafish_distill_v1"


@dataclass(frozen=True)
class DistillConfig:
    """Generation semantics (no machine-specific paths: the engine path is passed separately)."""

    label_go: str = "nodes 20000"
    label_multipv: int = 8
    label_fraction: float = 1.0
    play_go: str = "nodes 5000"
    opening_random_plies: int = 2
    sample_plies: int = 20
    sample_multipv: int = 4  # MultiPV of the cheap play search while sampling
    sample_tau: float = 0.08
    sample_max_drop: float = 0.15
    max_plies: int = 300
    hash_mb: int = 64

    def config_hash(self) -> str:
        return hashlib.sha256(json.dumps(asdict(self), sort_keys=True).encode()).hexdigest()[:16]


@dataclass
class PvLine:
    move: str
    multipv: int
    depth: int
    score_type: str  # "cp" | "mate"
    score: int  # side to move's view
    wdl: Optional[Tuple[int, int, int]]  # teacher's per-mille W/D/L, side to move's view
    bound: str  # "" | "lowerbound" | "upperbound"
    nodes: int

    def expected_score(self) -> float:
        """W + D/2 in [0, 1] from the teacher's WDL, or from the score if WDL is missing."""
        if self.wdl is not None:
            w, d, _ = self.wdl
            return (w + 0.5 * d) / 1000.0
        if self.score_type == "mate":
            return 1.0 if self.score > 0 else 0.0
        return 1.0 / (1.0 + math.exp(-self.score / 100.0))


def parse_multipv(lines: Sequence[str]) -> Tuple[str, List[PvLine]]:
    """Latest line for each MultiPV index (exact scores preferred over bounds), best first."""
    best: Dict[int, PvLine] = {}
    bestmove = "(none)"
    for line in lines:
        if line.startswith("bestmove"):
            parts = line.split()
            bestmove = parts[1] if len(parts) > 1 else "(none)"
            continue
        if not line.startswith("info ") or " pv " not in line or " score " not in line:
            continue
        head, pv = line.split(" pv ", 1)
        t = head.split()
        try:
            get = lambda k: t[t.index(k) + 1]  # noqa: E731
            st = get("score")
            sc = int(t[t.index("score") + 2])
            mpv = int(get("multipv")) if "multipv" in t else 1
            depth = int(get("depth"))
            nodes = int(get("nodes")) if "nodes" in t else 0
            wdl = None
            if "wdl" in t:
                i = t.index("wdl")
                wdl = (int(t[i + 1]), int(t[i + 2]), int(t[i + 3]))
        except (ValueError, IndexError):
            continue
        bound = "lowerbound" if "lowerbound" in t else "upperbound" if "upperbound" in t else ""
        rec = PvLine(pv.split()[0], mpv, depth, st, sc, wdl, bound, nodes)
        prev = best.get(mpv)
        if prev is None or not (bound and not prev.bound and prev.depth >= depth):
            best[mpv] = rec
    out = sorted(best.values(), key=lambda r: r.multipv)
    # A move may appear under two indices when the last iteration was cut off: keep the first.
    seen, uniq = set(), []
    for r in out:
        if r.move not in seen:
            seen.add(r.move)
            uniq.append(r)
    return bestmove, uniq


def sample_move(lines: List[PvLine], tau: float, max_drop: float, rng: random.Random) -> Optional[str]:
    if not lines:
        return None
    top = max(l.expected_score() for l in lines)
    cand = [l for l in lines if top - l.expected_score() <= max_drop]
    weights = [math.exp((l.expected_score() - top) / max(tau, 1e-6)) for l in cand]
    return rng.choices(cand, weights=weights)[0].move


@dataclass
class GameResult:
    game_id: int
    seed: int
    moves: List[str] = field(default_factory=list)
    result_red: float = 0.0  # +1 red wins, -1 black wins, 0 draw
    reason: str = ""
    positions: List[dict] = field(default_factory=list)


class TeacherSession:
    """One teacher engine process (one per worker)."""

    def __init__(self, engine_path: str, cfg: DistillConfig, prefer_rust: bool = True):
        self.cfg = cfg
        self.prefer_rust = prefer_rust
        self.engine = UciEngine(
            engine_path, {"Threads": "1", "Hash": str(cfg.hash_mb), "UCI_ShowWDL": "true", "MultiPV": "1"}
        )
        self._multipv = 1

    def _set_multipv(self, n: int) -> None:
        if n != self._multipv:
            self.engine.send(f"setoption name MultiPV value {n}")
            self._multipv = n

    def close(self) -> None:
        self.engine.close()

    def play_game(self, game_id: int, seed: int) -> GameResult:
        cfg = self.cfg
        rng = random.Random(seed)
        ref = Referee(START_FEN, self.prefer_rust)
        g = GameResult(game_id=game_id, seed=seed)
        self.engine.new_game()
        keys: List[str] = [ref.fen()]  # repetition keys since the game start
        last_reset = 0  # index in keys of the last irreversible position (capture)
        while True:
            if ref.is_terminal():
                g.result_red, g.reason = ref.red_return(), ref.reason()
                break
            if len(g.moves) >= cfg.max_plies:
                g.result_red, g.reason = 0.0, "max_plies"
                break
            ply = len(g.moves)
            legal = ref.legal_iccs()
            if ply < cfg.opening_random_plies:
                mv = rng.choice(legal)
            else:
                label = rng.random() < cfg.label_fraction
                sampling = ply < cfg.sample_plies
                if label:
                    self._set_multipv(cfg.label_multipv)
                    go = cfg.label_go
                else:
                    self._set_multipv(cfg.sample_multipv if sampling else 1)
                    go = cfg.play_go
                out = self.engine.search(START_FEN, g.moves, go)
                bestmove, lines = parse_multipv(out)
                lines = [l for l in lines if l.move in legal]
                if bestmove not in legal or not lines:
                    raise EngineError(f"teacher returned {bestmove!r} in a non-terminal position (game {game_id}, ply {ply})")
                mv = bestmove
                if sampling:
                    mv = sample_move(lines, cfg.sample_tau, cfg.sample_max_drop, rng) or bestmove
                if label:
                    window = keys[last_reset:]
                    cur = window[-1]
                    g.positions.append(
                        {
                            "game_id": game_id,
                            "ply": ply,
                            "fen": f"{ref.fen()} - - {ref.rule60()} {ply // 2 + 1}",
                            "stm": "w" if ref.current_player() == 1 else "b",
                            "rule60": ref.rule60(),
                            "in_check": ref.in_check(),
                            "rep_count": window.count(cur) - 1,
                            "window_has_repeat": len(set(window)) < len(window),
                            "legal_count": len(legal),
                            "bestmove": bestmove,
                            "played": mv,
                            "multipv": [
                                {
                                    "move": l.move,
                                    "action": iccs_to_action(l.move),
                                    "score_type": l.score_type,
                                    "score": l.score,
                                    "wdl": list(l.wdl) if l.wdl else None,
                                    "depth": l.depth,
                                    "bound": l.bound,
                                }
                                for l in lines
                            ],
                            "nodes": max((l.nodes for l in lines), default=0),
                        }
                    )
            ref.play(mv)
            g.moves.append(mv)
            keys.append(ref.fen())
            if ref.rule60() == 0:
                last_reset = len(keys) - 1
        for p in g.positions:
            p["result_red"] = g.result_red
            p["game_reason"] = g.reason
            p["game_plies"] = len(g.moves)
        return g
