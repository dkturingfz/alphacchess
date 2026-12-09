"""Training of ``XqNet`` on distillation (``pikafish_distill_v1``) and/or self-play
(``selfplay_v1``) data.

* data: one or more dataset directories (the kind is read from each manifest); DataLoader
  workers split the shards; a game-level train/validation split (``val_permille``) keeps
  positions of one game on one side.
* mixing: with both kinds, every batch holds ``round(distill_fraction * batch_size)``
  distillation positions and self-play positions for the rest. ``replay_window`` keeps only
  the newest self-play directories (given oldest first) up to that many positions.
* ``init_from``: start from a checkpoint's weights (not its optimiser state), e.g. the
  distilled network for self-play training (docs/selfplay_training.md).
* optimiser: AdamW, linear warm-up then cosine decay to ``lr_final_frac * lr``.
* precision: bf16 autocast on CUDA, fp32 elsewhere; losses are computed in fp32.
* checkpoints (``ckpt-<step>.pt``, ``latest.pt``) carry version metadata, net / training
  configs, dataset identities (manifest config hash, seed, teacher) and optimiser state for
  ``resume``; ``train_log.jsonl`` records every log/eval step; the final model is exported
  to ONNX (docs/nn_model_contract.md).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Union

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from alphacchess.distill_loader import DistillDataset, TargetConfig
from alphacchess.selfplay_loader import SelfplayDataset, SelfplayTargetConfig, replay_window
from alphacchess.versions import VERSION_METADATA
from alphacchess.xqnet import NetConfig, XqNet, export_onnx, losses

TRAIN_SCHEMA_VERSION = "distill_train_v1"


@dataclass(frozen=True)
class TrainConfig:
    steps: int = 10_000
    batch_size: int = 512
    lr: float = 1e-3
    lr_final_frac: float = 0.1
    warmup_steps: int = 500
    weight_decay: float = 1e-4
    value_weight: float = 1.0
    val_permille: int = 20
    val_batches: int = 20
    eval_every: int = 500
    log_every: int = 50
    ckpt_every: int = 2000
    shuffle_buffer: int = 50_000
    loader_workers: int = 4
    seed: int = 0
    targets: TargetConfig = field(default_factory=TargetConfig)
    # self-play training (defaults leave pure distillation runs and their run hashes unchanged)
    selfplay_targets: SelfplayTargetConfig = field(default_factory=SelfplayTargetConfig)
    distill_fraction: float = 0.2
    replay_window: int = 0
    init_from: str = ""


# Fields added for self-play training: left out of the run hash while at their defaults,
# so existing distillation runs keep their run hash (and checkpoint ids).
_LATER_FIELDS = ("selfplay_targets", "distill_fraction", "replay_window", "init_from")

Dataset = Union[DistillDataset, SelfplayDataset]


def open_dataset(path: str | Path) -> Dataset:
    m = json.loads((Path(path) / "manifest.json").read_text())
    if "selfplay_schema_version" in m:
        return SelfplayDataset(path)
    return DistillDataset(path)


class _Stream(IterableDataset):
    """Endless stream of batches over the shards assigned to this DataLoader worker."""

    def __init__(self, dirs: List[str], cfg: TrainConfig, want_val: bool, epoch_seed: int, endless: bool = True,
                 kind: Optional[str] = None):
        """``kind`` ("distill" / "selfplay"): only that kind's datasets, unmixed."""
        self.dirs, self.cfg, self.want_val, self.epoch_seed, self.endless = dirs, cfg, want_val, epoch_seed, endless
        self.kind = kind

    def _kind_stream(self, datasets: List[Dataset], batch_size: int, wid: int, nw: int, endless: bool):
        work = [(ds, s) for ds in datasets for s in ds.shards]
        mine = work[wid::nw] or work  # more workers than shards: share
        epoch = 0
        if datasets and all(ds.kind == "selfplay" for ds in datasets) and len(datasets) > 1:
            # several self-play generations: one shuffled pool of all their shards, so
            # batches mix generations (distillation data keeps the per-directory order)
            while True:
                yield from selfplay_pool_batches(
                    mine, batch_size, self.cfg.selfplay_targets, self.cfg.shuffle_buffer,
                    self.epoch_seed * 1_000_003 + epoch * 7919 + wid, self.cfg.val_permille, self.want_val,
                )
                epoch += 1
                if not endless:
                    return
        while True:
            for ds in datasets:
                shards = [s for d, s in mine if d is ds]
                if not shards:
                    continue
                yield from ds.batches(
                    batch_size,
                    self.cfg.selfplay_targets if ds.kind == "selfplay" else self.cfg.targets,
                    shuffle_buffer=self.cfg.shuffle_buffer,
                    seed=self.epoch_seed * 1_000_003 + epoch * 7919 + wid,
                    shards=shards,
                    game_filter=ds.split_filter(self.cfg.val_permille, self.want_val),
                )
            epoch += 1
            if not endless:
                return

    def __iter__(self) -> Iterator[Dict[str, np.ndarray]]:
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        datasets = [open_dataset(d) for d in self.dirs]
        if self.kind is not None:
            datasets = [ds for ds in datasets if ds.kind == self.kind]
        kinds = {k: [ds for ds in datasets if ds.kind == k] for k in ("distill", "selfplay")}
        n_distill = mixed_distill_count(self.cfg, bool(kinds["distill"]), bool(kinds["selfplay"]))
        if n_distill is None:
            yield from self._kind_stream(datasets, self.cfg.batch_size, wid, nw, self.endless)
            return
        # each batch: n_distill distillation positions + the rest self-play; a validation
        # pass ends when either kind runs out
        d = self._kind_stream(kinds["distill"], n_distill, wid, nw, self.endless)
        s = self._kind_stream(kinds["selfplay"], self.cfg.batch_size - n_distill, wid, nw, self.endless)
        for bd, bs in zip(d, s):
            if set(bd) != set(bs):
                raise ValueError(f"distill / self-play batches differ in arrays: {sorted(bd)} vs {sorted(bs)}")
            yield {k: np.concatenate([bd[k], bs[k]]) for k in bd}


def selfplay_pool_batches(work, batch_size: int, targets_cfg: SelfplayTargetConfig, shuffle_buffer: int,
                          seed: int, val_permille: int, want_val: bool) -> Iterator[Dict[str, np.ndarray]]:
    """One pass over self-play shards of several datasets in a random order, through one
    shuffle buffer (``work``: (dataset, shard) pairs)."""
    import random

    from alphacchess.distill_loader import _encoder, batched, encode_batch, shuffled
    from alphacchess.selfplay_loader import drop_reason as sp_drop

    rng = random.Random(seed)
    work = list(work)
    rng.shuffle(work)
    filters = {id(ds): ds.split_filter(val_permille, want_val) for ds, _ in work}
    tfun = {id(ds): ds.targets(targets_cfg) for ds, _ in work}

    def recs():
        for ds, shard in work:
            f = filters[id(ds)]
            for r in ds.records([shard]):
                if not sp_drop(r, targets_cfg) and f(r["game_id"]):
                    r["_t"] = id(ds)
                    yield r

    enc = _encoder()
    for group in batched(shuffled(recs(), shuffle_buffer, rng), batch_size):
        yield encode_batch(group, lambda r: tfun[r["_t"]](r), enc, targets_cfg.with_legal_mask)


def mixed_distill_count(cfg: TrainConfig, has_distill: bool, has_selfplay: bool) -> Optional[int]:
    """Distillation positions per batch when both kinds are mixed (None: no mixing)."""
    if not (has_distill and has_selfplay):
        return None
    if not 0.0 < cfg.distill_fraction < 1.0:
        raise ValueError(f"distill_fraction must be in (0, 1) to mix both kinds, got {cfg.distill_fraction}")
    n = round(cfg.distill_fraction * cfg.batch_size)
    if not 0 < n < cfg.batch_size:
        raise ValueError(f"distill_fraction {cfg.distill_fraction} leaves no room for one kind in batch {cfg.batch_size}")
    return n


def _to_torch(b: Dict[str, np.ndarray], device: torch.device) -> Dict[str, torch.Tensor]:
    # DataLoader workers already convert numpy arrays to tensors
    return {k: (v if torch.is_tensor(v) else torch.from_numpy(v)).to(device, non_blocking=True) for k, v in b.items()}


def lr_at(step: int, cfg: TrainConfig) -> float:
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    t = (step - cfg.warmup_steps) / max(1, cfg.steps - cfg.warmup_steps)
    lo = cfg.lr * cfg.lr_final_frac
    return lo + 0.5 * (cfg.lr - lo) * (1 + math.cos(math.pi * min(t, 1.0)))


def dataset_identity(dirs: List[str]) -> List[dict]:
    out = []
    for d in dirs:
        ds = open_dataset(d)
        m = ds.manifest
        ident = {"path": str(d)}
        if ds.kind == "distill":
            ident.update(distill_schema_version=m["distill_schema_version"])
        else:
            ident.update(kind="selfplay", selfplay_schema_version=m["selfplay_schema_version"])
        ident.update(generation_config_hash=m["generation_config_hash"], seed=m["seed"])
        if ds.kind == "distill":
            ident["teacher"] = m["teacher"]
        else:
            ident["network"] = m["network"]
        ident.update(games=m.get("games"), positions=m.get("positions"), metadata=m["metadata"])
        out.append(ident)
    return out


def _hashed_train_config(cfg: TrainConfig) -> dict:
    d = asdict(cfg)
    default = asdict(TrainConfig())
    for k in _LATER_FIELDS:
        if d[k] == default[k]:
            del d[k]
    return d


def split_dirs(dirs: List[str], cfg: TrainConfig) -> List[str]:
    """Training directories after the replay window (self-play ones are taken oldest first)."""
    kinds = [(d, open_dataset(d).kind) for d in dirs]
    sp = [d for d, k in kinds if k == "selfplay"]
    window = set(replay_window(sp, cfg.replay_window))
    return [d for d, k in kinds if k == "distill" or d in window]


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def evaluate(model: XqNet, batches: List[Dict[str, torch.Tensor]], amp: bool) -> Dict[str, float]:
    model.eval()
    sums: Dict[str, float] = {}
    n = 0
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        for b in batches:
            pol, wdl = model(b["planes"])
            for k, v in losses(pol, wdl, b).items():
                sums[k] = sums.get(k, 0.0) + float(v) * len(b["wdl"])
            n += len(b["wdl"])
    model.train()
    return {f"val_{k}": round(v / max(n, 1), 5) for k, v in sums.items()}


def train(
    data_dirs: List[str],
    out_dir: str,
    net: NetConfig,
    cfg: TrainConfig,
    device_name: str = "auto",
    resume: bool = False,
    log=print,
) -> Path:
    """Train; returns the path of the exported ONNX model."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = pick_device(device_name)
    amp = device.type == "cuda"
    torch.manual_seed(cfg.seed)
    model = XqNet(net).to(device)
    decay = [p for n_, p in model.named_parameters() if p.ndim > 1]
    no_decay = [p for n_, p in model.named_parameters() if p.ndim <= 1]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr
    )
    step = 0
    data_dirs = split_dirs(data_dirs, cfg)
    ident = dataset_identity(data_dirs)
    run_meta = {
        "metadata": dict(VERSION_METADATA),
        "train_schema_version": TRAIN_SCHEMA_VERSION,
        "net_config": asdict(net),
        "train_config": _hashed_train_config(cfg),
        "datasets": ident,
    }
    init_ck = None
    if cfg.init_from:
        init_ck = torch.load(cfg.init_from, map_location=device, weights_only=False)
        if init_ck["net_config"] != asdict(net):
            raise SystemExit(f"init_from: checkpoint net {init_ck['net_config']} differs from {asdict(net)}")
        for k in ("action_encoding_version", "observation_encoding_version"):
            if init_ck["metadata"][k] != VERSION_METADATA[k]:
                raise SystemExit(f"init_from: checkpoint {k}={init_ck['metadata'][k]}")
        run_meta["init_from"] = {"checkpoint_id": init_ck["checkpoint_id"], "step": init_ck["step"]}
    run_hash = hashlib.sha256(json.dumps(run_meta, sort_keys=True, default=str).encode()).hexdigest()[:12]
    if resume and (out / "latest.pt").exists():
        ck = torch.load(out / "latest.pt", map_location=device, weights_only=False)
        if ck["run_hash"] != run_hash:
            raise SystemExit("resume: net / training config or datasets differ from the checkpoint's run")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["optimizer"])
        step = ck["step"]
        log(f"resumed at step {step}")
    elif any(out.glob("ckpt-*.pt")):
        raise SystemExit(f"{out} already has checkpoints (use --resume)")
    elif init_ck is not None:
        model.load_state_dict(init_ck["model"])
        log(f"initialised from {init_ck['checkpoint_id']}")
    del init_ck
    params = sum(p.numel() for p in model.parameters())
    log(f"net {net.tag()} ({params / 1e6:.2f}M params) on {device}, run {run_hash}")
    (out / "run.json").write_text(json.dumps({**run_meta, "run_hash": run_hash, "params": params}, indent=2, default=str))

    def ckpt_id(s: int) -> str:
        return f"xq_{net.tag()}_{run_hash}_s{s}"

    def save(s: int) -> None:
        ck = {
            **run_meta,
            "run_hash": run_hash,
            "checkpoint_id": ckpt_id(s),
            "step": s,
            "model": model.state_dict(),
            "optimizer": opt.state_dict(),
        }
        torch.save(ck, out / f"ckpt-{s}.pt")
        torch.save(ck, out / "latest.pt")

    def val_batches(kind: Optional[str]) -> List[Dict[str, torch.Tensor]]:
        out: List[Dict[str, torch.Tensor]] = []
        for b in _Stream(data_dirs, cfg, want_val=True, epoch_seed=cfg.seed, endless=False, kind=kind):
            out.append(_to_torch(b, device))
            if len(out) >= cfg.val_batches:
                break
        return out

    kinds_present = sorted({d.get("kind", "distill") for d in ident})
    # mixed runs validate each kind on its own (val_<kind>_*); val_* is the self-play one
    # (the distillation one when the self-play split is empty)
    val_sets = {k: val_batches(k) for k in kinds_present} if len(kinds_present) > 1 else {"": val_batches(None)}
    val_sets = {k: v for k, v in val_sets.items() if v}
    main_val = "selfplay" if "selfplay" in val_sets else next(iter(val_sets), None)

    def validate() -> Dict[str, float]:
        res: Dict[str, float] = {}
        for k, batches in val_sets.items():
            m = evaluate(model, batches, amp)
            if k:
                res.update({f"val_{k}_{n[4:]}": v for n, v in m.items()})
            if k == main_val:
                res.update(m)
        return res

    val = bool(val_sets)
    if not val:
        log("warning: empty validation split")
    train_stream = _Stream(data_dirs, cfg, want_val=False, epoch_seed=cfg.seed + step)
    loader = DataLoader(
        train_stream,
        batch_size=None,
        num_workers=cfg.loader_workers,
        pin_memory=device.type == "cuda",
        persistent_workers=cfg.loader_workers > 0,
        prefetch_factor=4 if cfg.loader_workers > 0 else None,
    )
    logf = open(out / "train_log.jsonl", "a")
    if val and step == 0 and cfg.init_from:
        # where the starting network stands on this data
        rec0 = {"step": 0, **validate()}
        logf.write(json.dumps(rec0) + "\n")
        logf.flush()
        log(json.dumps(rec0))
    model.train()
    t0, seen, acc = time.time(), 0, {}
    it = iter(loader)
    while step < cfg.steps:
        b = _to_torch(next(it), device)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            pol, wdl = model(b["planes"])
        L = losses(pol, wdl, b)
        loss = L["policy_ce"] + cfg.value_weight * L["value_ce"]
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        opt.step()
        step += 1
        seen += len(b["wdl"])
        for k, v in L.items():
            acc[k] = acc.get(k, 0.0) + float(v.detach())
        rec = None
        if step % cfg.log_every == 0 or step == cfg.steps:
            dt = time.time() - t0
            rec = {"step": step, "lr": round(lr_at(step - 1, cfg), 7), "samples_per_s": round(seen / dt, 1)}
            rec.update({k: round(v / cfg.log_every, 5) for k, v in acc.items()})
            acc, seen, t0 = {}, 0, time.time()
        if val and (step % cfg.eval_every == 0 or step == cfg.steps):
            rec = {**(rec or {"step": step}), **validate()}
        if rec:
            logf.write(json.dumps(rec) + "\n")
            logf.flush()
            log(json.dumps(rec))
        if step % cfg.ckpt_every == 0 or step == cfg.steps:
            save(step)
    logf.close()
    onnx_path = out / f"{ckpt_id(step)}.onnx"
    export_onnx(
        model,
        str(onnx_path),
        {
            "checkpoint_id": ckpt_id(step),
            "train_schema_version": TRAIN_SCHEMA_VERSION,
            "datasets": json.dumps(
                [{k: d[k] for k in ("generation_config_hash", "seed", "teacher", "network") if k in d} for d in ident]
            ),
        },
    )
    log(f"exported {onnx_path}")
    return onnx_path
