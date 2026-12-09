"""Read Pikafish distillation data (``pikafish_distill_v1``) into training batches.

Targets are derived here from the raw teacher output, so filters and calibration are
training-time choices (docs/distill_data.md):

* policy: softmax over the teacher's MultiPV moves of ``(E_i - E_best) / policy_tau``,
  where ``E = W + D/2`` is the teacher's expected score for the side to move; moves outside
  the MultiPV list get 0.
* value (WDL, side to move): ``(1 - result_weight) * teacher_wdl + result_weight * game_result``;
  games ended by ``max_plies`` (an artificial draw) use the teacher WDL only.
* filters: positions whose label depends on history the v1 encoding cannot see
  (rule-60 counter above ``max_rule60``, a repetition in the window since the last
  capture) are dropped by default.

Batches are numpy arrays: planes float32 [B,15,10,9] (v1_15planes), policy float32
[B,8100], wdl float32 [B,3], legal_mask bool [B,8100] (optional).
"""

from __future__ import annotations

import gzip
import zlib
import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, Iterator, List, Optional, Tuple

import numpy as np

from alphacchess.distill import DISTILL_SCHEMA_VERSION
from alphacchess.versions import VERSION_METADATA

NUM_ACTIONS = 8100


@dataclass(frozen=True)
class TargetConfig:
    policy_tau: float = 0.05
    result_weight: float = 0.25
    max_rule60: int = 80
    drop_window_repeat: bool = True
    drop_in_check: bool = False
    with_legal_mask: bool = True


def _expected(line: dict) -> float:
    if line.get("wdl"):
        w, d, _ = line["wdl"]
        return (w + 0.5 * d) / 1000.0
    if line["score_type"] == "mate":
        return 1.0 if line["score"] > 0 else 0.0
    return 1.0 / (1.0 + math.exp(-line["score"] / 100.0))


def drop_reason(rec: dict, cfg: TargetConfig) -> Optional[str]:
    if not rec.get("multipv"):
        return "no_teacher_lines"
    if rec["rule60"] > cfg.max_rule60:
        return "rule60"
    if cfg.drop_window_repeat and rec["window_has_repeat"]:
        return "window_repeat"
    if cfg.drop_in_check and rec["in_check"]:
        return "in_check"
    return None


def policy_target(rec: dict, tau: float) -> Dict[int, float]:
    lines = rec["multipv"]
    es = [_expected(l) for l in lines]
    top = max(es)
    ws = [math.exp((e - top) / max(tau, 1e-6)) for e in es]
    z = sum(ws)
    out: Dict[int, float] = {}
    for l, w in zip(lines, ws):
        out[l["action"]] = out.get(l["action"], 0.0) + w / z
    return out


def value_target(rec: dict, result_weight: float) -> Tuple[float, float, float]:
    best = rec["multipv"][0]
    if best.get("wdl"):
        t = [x / 1000.0 for x in best["wdl"]]
    else:
        e = _expected(best)
        t = [e, 0.0, 1.0 - e]
    if rec.get("game_reason") == "max_plies" or result_weight <= 0:
        return tuple(t)  # type: ignore[return-value]
    r = rec["result_red"] * (1 if rec["stm"] == "w" else -1)
    z = [1.0, 0.0, 0.0] if r > 0 else [0.0, 0.0, 1.0] if r < 0 else [0.0, 1.0, 0.0]
    return tuple((1 - result_weight) * a + result_weight * b for a, b in zip(t, z))  # type: ignore[return-value]


def _encoder():
    try:
        import xq_core

        def enc(fen: str):
            p = xq_core.Position(fen)
            return p.observation_tensor(), p.legal_actions()

        return enc
    except ImportError:
        from alphacchess.xiangqi_game import XiangqiState

        def enc(fen: str):
            s = XiangqiState.from_fen(fen)
            return s.observation_tensor(), s.legal_actions()

        return enc


def _read_gz(path: Path) -> Iterator[dict]:
    """Records of a shard; a tail cut off by an interrupted run is ignored."""
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    return
                if "_header" not in rec:
                    yield rec
    except (EOFError, OSError, zlib.error):
        return


class DistillDataset:
    kind = "distill"

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.manifest = json.loads((self.path / "manifest.json").read_text())
        if self.manifest.get("distill_schema_version") != DISTILL_SCHEMA_VERSION:
            raise ValueError(f"unsupported distill schema {self.manifest.get('distill_schema_version')}")
        for k in ("action_encoding_version", "observation_encoding_version"):
            if self.manifest["metadata"][k] != VERSION_METADATA[k]:
                raise ValueError(f"dataset {k}={self.manifest['metadata'][k]}, expected {VERSION_METADATA[k]}")
        self.shards = sorted(self.path.glob("positions-*.jsonl.gz"))
        # A position is valid only if its game record was written in the same run
        # (positions of a game interrupted before its record are left over on resume).
        # Data without game shards (synthetic test sets) is taken as is.
        game_shards = sorted(self.path.glob("games-*.jsonl.gz"))
        self.valid_games = (
            {(g["game_id"], g.get("run_token")) for p in game_shards for g in _read_gz(p)}
            if game_shards else None
        )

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
                if self.valid_games is None or (rec["game_id"], rec.get("run_token")) in self.valid_games:
                    yield rec

    def stats(self, cfg: TargetConfig = TargetConfig()) -> dict:
        n, kept, drops, depth, nlines, value_sum = 0, 0, {}, [], [], np.zeros(3)
        for rec in self.records():
            n += 1
            r = drop_reason(rec, cfg)
            if r:
                drops[r] = drops.get(r, 0) + 1
                continue
            kept += 1
            depth.append(rec["multipv"][0]["depth"])
            nlines.append(len(rec["multipv"]))
            value_sum += value_target(rec, cfg.result_weight)
        return {
            "positions": n,
            "kept": kept,
            "dropped": drops,
            "mean_teacher_depth": round(float(np.mean(depth)), 2) if depth else None,
            "mean_multipv_lines": round(float(np.mean(nlines)), 2) if nlines else None,
            "mean_wdl_target": [round(x, 4) for x in (value_sum / max(kept, 1)).tolist()],
        }

    def batches(
        self,
        batch_size: int,
        cfg: TargetConfig = TargetConfig(),
        shuffle_buffer: int = 50_000,
        seed: int = 0,
        shards: Optional[List[Path]] = None,
        game_filter: Optional[Callable[[int], bool]] = None,
    ) -> Iterator[Dict[str, np.ndarray]]:
        """One pass over the data (or the given shards) with a shuffle buffer; shard order is
        shuffled too. ``game_filter(game_id)`` selects games (train / validation split)."""
        rng = random.Random(seed)
        shards = list(shards if shards is not None else self.shards)
        rng.shuffle(shards)
        recs = (
            r
            for r in self.records(shards)
            if not drop_reason(r, cfg) and (game_filter is None or game_filter(r["game_id"]))
        )
        enc = _encoder()

        def targets(rec: dict) -> Tuple[Dict[int, float], Tuple[float, float, float]]:
            return policy_target(rec, cfg.policy_tau), value_target(rec, cfg.result_weight)

        for group in batched(shuffled(recs, shuffle_buffer, rng), batch_size):
            yield encode_batch(group, targets, enc, cfg.with_legal_mask)


def shuffled(records: Iterator[dict], buffer: int, rng: random.Random) -> Iterator[dict]:
    """Shuffle-buffer order: fill ``buffer`` records, then emit a random one per new record;
    the rest is shuffled at the end."""
    buf: List[dict] = []
    for rec in records:
        if len(buf) < buffer:
            buf.append(rec)
            continue
        j = rng.randrange(len(buf))
        yield buf[j]
        buf[j] = rec
    rng.shuffle(buf)
    yield from buf


def batched(records: Iterator[dict], size: int) -> Iterator[List[dict]]:
    group: List[dict] = []
    for rec in records:
        group.append(rec)
        if len(group) == size:
            yield group
            group = []
    if group:
        yield group


def encode_batch(
    recs: List[dict],
    targets: Callable[[dict], Tuple[Dict[int, float], Tuple[float, float, float]]],
    enc: Callable[[str], tuple],
    with_legal_mask: bool,
) -> Dict[str, np.ndarray]:
    """Training arrays for ``recs``; ``targets(rec)`` gives (policy {action: p}, (w, d, l))."""
    b = len(recs)
    planes = np.zeros((b, 15, 10, 9), np.float32)
    pol = np.zeros((b, NUM_ACTIONS), np.float32)
    wdl = np.zeros((b, 3), np.float32)
    mask = np.zeros((b, NUM_ACTIONS), bool) if with_legal_mask else None
    for i, rec in enumerate(recs):
        obs, legal = enc(rec["fen"])
        planes[i] = obs
        policy, value = targets(rec)
        for a, p in policy.items():
            pol[i, a] = p
        wdl[i] = value
        if mask is not None:
            mask[i, legal] = True
    out = {"planes": planes, "policy": pol, "wdl": wdl}
    if mask is not None:
        out["legal_mask"] = mask
    return out
