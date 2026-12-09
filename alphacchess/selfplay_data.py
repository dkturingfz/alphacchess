"""Self-play data (``selfplay_v1``): generation config and record schema.

The games are played by the Rust generator ``xq-selfplay`` (rust/xq-selfplay); the shards
are written by ``scripts/gen_selfplay_data.py``. Field meanings: docs/selfplay_data.md.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from typing import List

SELFPLAY_SCHEMA_VERSION = "selfplay_v1"


@dataclass(frozen=True)
class SelfplayConfig:
    """Everything that shapes the games (its hash goes into the manifest)."""

    visits: int = 800  # full search (recorded as a training position)
    fast_visits: int = 160  # fast search (not recorded)
    full_prob: float = 0.25  # probability that a move gets a full search
    noise_alpha: float = 0.3  # Dirichlet noise at the root of full searches
    noise_eps: float = 0.25
    temp: float = 1.0  # move sampling temperature for the first temp_plies plies
    temp_plies: int = 20
    max_plies: int = 300  # reached = draw ("max_plies")
    tree_reuse: int = 1
    game_minibatch: int = 8  # leaves gathered per game per network batch

    def config_hash(self) -> str:
        raw = json.dumps(asdict(self), sort_keys=True).encode()
        return hashlib.sha256(raw).hexdigest()[:16]

    def engine_args(self) -> List[str]:
        out: List[str] = []
        for k, v in asdict(self).items():
            out += ["--" + k.replace("_", "-"), str(v)]
        return out


POSITION_FIELDS = {
    "game_id", "ply", "fen", "stm", "rule60", "in_check", "rep_count", "window_has_repeat", "legal_count",
    "root_visits", "children", "root_q", "orig_q", "best", "played", "result_red", "game_reason", "game_plies",
}
GAME_FIELDS = {
    "game_id", "seed", "start_fen", "moves", "full", "result_red", "reason", "plies", "positions", "nn_evals",
    "elapsed_s",
}


def validate_position(rec: dict) -> None:
    """Raise ValueError if a position record does not follow ``selfplay_v1``."""
    missing = POSITION_FIELDS - set(rec)
    if missing:
        raise ValueError(f"position record lacks {sorted(missing)}")
    if rec["stm"] not in ("w", "b") or rec["fen"].split()[1] != rec["stm"]:
        raise ValueError(f"bad stm {rec['stm']} for fen {rec['fen']}")
    if rec["result_red"] not in (-1, 0, 1):
        raise ValueError(f"bad result_red {rec['result_red']}")
    kids = rec["children"]
    if not kids or any(len(c) != 4 for c in kids):
        raise ValueError("children must be non-empty [action, visits, q, prior] lists")
    if any(not (0 <= c[0] < 8100) or c[1] <= 0 for c in kids):
        raise ValueError("children: action outside 0..8099 or zero visits")
    if len({c[0] for c in kids}) != len(kids):
        raise ValueError("children: duplicate action")
    if sum(c[1] for c in kids) > rec["root_visits"]:
        raise ValueError("children visits exceed root visits")
    if not -1.0 <= rec["root_q"] <= 1.0:
        raise ValueError(f"root_q out of range: {rec['root_q']}")
    if len(kids) > rec["legal_count"]:
        raise ValueError("more children than legal moves")


def validate_game(game: dict) -> None:
    missing = GAME_FIELDS - set(game)
    if missing:
        raise ValueError(f"game record lacks {sorted(missing)}")
    if len(game["moves"]) != game["plies"] or len(game["full"]) != game["plies"]:
        raise ValueError("moves / full flags do not match plies")
    if game["positions"] != game["full"].count("1"):
        raise ValueError("one recorded position per full search expected")
