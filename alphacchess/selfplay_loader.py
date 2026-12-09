"""Read self-play data (``selfplay_v1``) into training batches (docs/selfplay_training.md).

Targets are derived at training time from the recorded search statistics:

* policy: the root visit distribution of the full search. With ``policy_prune`` (KataGo's
  policy target pruning) visits that Dirichlet noise forced onto weak moves are removed
  first: a non-best child loses up to ``sqrt(prune_k * prior * N)`` visits, but only as far
  as its PUCT score stays at or below the best child's (so it would still not have been
  chosen); a child left with a single visit is dropped.
* value (WDL, side to move): ``(1 - value_q_weight) * game_result + value_q_weight * q_wdl``,
  where ``q_wdl = [max(q, 0), 1 - |q|, max(-q, 0)]`` turns the root search value ``root_q``
  into a WDL with the same expectation. Games ended by ``max_plies`` (an artificial draw)
  use ``q_wdl`` only.
* filters: as for the distillation data, positions whose result depends on history the
  v1 encoding cannot see (rule-60 counter above ``max_rule60``, a repetition in the window
  since the last capture) are dropped by default.

Batches have the same arrays as ``distill_loader``: planes, policy, wdl, legal_mask.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np

from alphacchess.distill_loader import _encoder, _read_gz, batched, encode_batch, shuffled
from alphacchess.selfplay_data import SELFPLAY_SCHEMA_VERSION
from alphacchess.versions import VERSION_METADATA


@dataclass(frozen=True)
class SelfplayTargetConfig:
    policy_prune: bool = True
    prune_k: float = 2.0
    value_q_weight: float = 0.25
    max_rule60: int = 80
    drop_window_repeat: bool = True
    drop_in_check: bool = False
    with_legal_mask: bool = True


@dataclass(frozen=True)
class Cpuct:
    """The search's exploration constant (Lc0 form), read from the generator's header."""

    init: float
    base: float
    factor: float

    def __call__(self, n: float) -> float:
        return self.init + self.factor * math.log((n + self.base) / self.base)


def drop_reason(rec: dict, cfg: SelfplayTargetConfig) -> Optional[str]:
    if rec["rule60"] > cfg.max_rule60:
        return "rule60"
    if cfg.drop_window_repeat and rec["window_has_repeat"]:
        return "window_repeat"
    if cfg.drop_in_check and rec["in_check"]:
        return "in_check"
    return None


def pruned_visits(rec: dict, cpuct: Cpuct, k: float) -> Dict[int, float]:
    """Child visits after KataGo-style policy target pruning (see the module notes)."""
    kids = rec["children"]  # [action, visits, q, prior], visits > 0
    n_root = rec["root_visits"]
    # same exploration term as the search: cpuct(N) * sqrt(N - 1)
    c = cpuct(n_root) * math.sqrt(max(n_root - 1, 1))
    best = max(kids, key=lambda ch: (ch[1], ch[3]))
    best_score = best[2] + c * best[3] / (1 + best[1])
    out: Dict[int, float] = {}
    for a, n, q, p in kids:
        if a == best[0]:
            out[a] = float(n)
            continue
        keep = float(n)
        if best_score > q and p > 0:
            # fewest visits with q + c * p / (1 + n') <= best_score
            n_min = math.ceil(c * p / (best_score - q) - 1 - 1e-9)
            forced = math.floor(math.sqrt(k * p * n_root))
            keep = float(min(n, max(n - forced, n_min, 0)))
        if keep <= 1:
            continue
        out[a] = keep
    return out


def policy_target(rec: dict, cfg: SelfplayTargetConfig, cpuct: Optional[Cpuct]) -> Dict[int, float]:
    if cfg.policy_prune and cpuct is not None:
        visits = pruned_visits(rec, cpuct, cfg.prune_k)
    else:
        visits = {a: float(n) for a, n, _, _ in rec["children"]}
    total = sum(visits.values())
    return {a: n / total for a, n in visits.items()}


def q_to_wdl(q: float) -> Tuple[float, float, float]:
    q = max(-1.0, min(1.0, q))
    return max(q, 0.0), 1.0 - abs(q), max(-q, 0.0)


def value_target(rec: dict, q_weight: float) -> Tuple[float, float, float]:
    qw = q_to_wdl(rec["root_q"])
    if rec["game_reason"] == "max_plies":
        return qw
    r = rec["result_red"] * (1 if rec["stm"] == "w" else -1)
    z = (1.0, 0.0, 0.0) if r > 0 else (0.0, 0.0, 1.0) if r < 0 else (0.0, 1.0, 0.0)
    return tuple((1 - q_weight) * a + q_weight * b for a, b in zip(z, qw))  # type: ignore[return-value]


class SelfplayDataset:
    kind = "selfplay"

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        if self.manifest.get("selfplay_schema_version") != SELFPLAY_SCHEMA_VERSION:
            raise ValueError(f"unsupported selfplay schema {self.manifest.get('selfplay_schema_version')}")
        for k in ("action_encoding_version", "observation_encoding_version"):
            if self.manifest["metadata"][k] != VERSION_METADATA[k]:
                raise ValueError(f"dataset {k}={self.manifest['metadata'][k]}, expected {VERSION_METADATA[k]}")
        ec = (self.manifest.get("engine") or {}).get("config") or {}
        self.cpuct: Optional[Cpuct] = (
            Cpuct(ec["cpuct_init"], ec["cpuct_base"], ec["cpuct_factor"])
            if all(k in ec for k in ("cpuct_init", "cpuct_base", "cpuct_factor"))
            else None
        )
        self.shards = sorted(self.path.glob("positions-*.jsonl.gz"))
        # positions count only with their game record from the same run (see gen_selfplay_data.py)
        self.valid_games = {
            (g["game_id"], g.get("run_token")) for p in sorted(self.path.glob("games-*.jsonl.gz")) for g in _read_gz(p)
        }

    def games(self) -> Iterator[dict]:
        for p in sorted(self.path.glob("games-*.jsonl.gz")):
            yield from _read_gz(p)

    def split_filter(self, val_permille: int, want_val: bool) -> Callable[[int], bool]:
        """Game-level train/validation split (positions of one game never straddle it)."""
        salt = f"{self.manifest['generation_config_hash']}:{self.manifest['seed']}"

        def f(game_id: int) -> bool:
            h = int(hashlib.sha256(f"{salt}:{game_id}".encode()).hexdigest()[:8], 16) % 1000
            return (h < val_permille) == want_val

        return f

    def records(self, shards: Optional[List[Path]] = None) -> Iterator[dict]:
        for p in shards or self.shards:
            for rec in _read_gz(p):
                if (rec["game_id"], rec.get("run_token")) in self.valid_games:
                    yield rec

    def targets(self, cfg: SelfplayTargetConfig) -> Callable[[dict], Tuple[Dict[int, float], Tuple[float, float, float]]]:
        def f(rec: dict):
            return policy_target(rec, cfg, self.cpuct), value_target(rec, cfg.value_q_weight)

        return f

    def stats(self, cfg: SelfplayTargetConfig = SelfplayTargetConfig()) -> dict:
        n, kept, drops = 0, 0, {}
        value_sum = np.zeros(3)
        mass_kept, support_raw, support_kept = [], [], []
        targets = self.targets(cfg)
        for rec in self.records():
            n += 1
            r = drop_reason(rec, cfg)
            if r:
                drops[r] = drops.get(r, 0) + 1
                continue
            kept += 1
            pol, val = targets(rec)
            value_sum += val
            raw = sum(ch[1] for ch in rec["children"])
            mass_kept.append(sum(pruned_visits(rec, self.cpuct, cfg.prune_k).values()) / raw if self.cpuct else 1.0)
            support_raw.append(len(rec["children"]))
            support_kept.append(len(pol))
        return {
            "positions": n,
            "kept": kept,
            "dropped": drops,
            "mean_wdl_target": [round(x, 4) for x in (value_sum / max(kept, 1)).tolist()],
            "mean_children": round(float(np.mean(support_raw)), 2) if support_raw else None,
            "mean_policy_support": round(float(np.mean(support_kept)), 2) if support_kept else None,
            "mean_visit_mass_kept_by_pruning": round(float(np.mean(mass_kept)), 4) if mass_kept else None,
        }

    def batches(
        self,
        batch_size: int,
        cfg: SelfplayTargetConfig = SelfplayTargetConfig(),
        shuffle_buffer: int = 50_000,
        seed: int = 0,
        shards: Optional[List[Path]] = None,
        game_filter: Optional[Callable[[int], bool]] = None,
    ) -> Iterator[Dict[str, np.ndarray]]:
        """One pass over the data (or the given shards), shuffled like ``DistillDataset.batches``."""
        rng = random.Random(seed)
        shards = list(shards if shards is not None else self.shards)
        rng.shuffle(shards)
        recs = (
            r
            for r in self.records(shards)
            if not drop_reason(r, cfg) and (game_filter is None or game_filter(r["game_id"]))
        )
        enc = _encoder()
        targets = self.targets(cfg)
        for group in batched(shuffled(recs, shuffle_buffer, rng), batch_size):
            yield encode_batch(group, targets, enc, cfg.with_legal_mask)


def replay_window(dirs: List[str], max_positions: int) -> List[str]:
    """The newest self-play directories (``dirs`` is oldest first) holding at most about
    ``max_positions`` positions: whole directories, newest first, while the total stays
    within the window; the newest one is always kept. 0 = all."""
    if max_positions <= 0:
        return list(dirs)
    out: List[str] = []
    total = 0
    for d in reversed(dirs):
        n = json.loads((Path(d) / "manifest.json").read_text()).get("positions", 0)
        if out and total + n > max_positions:
            break
        out.append(d)
        total += n
    return list(reversed(out))
