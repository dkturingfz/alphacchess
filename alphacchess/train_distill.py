"""Supervised (distillation) training of ``XqNet`` on ``pikafish_distill_v1`` data.

* data: one or more dataset directories; DataLoader workers split the shards; a game-level
  train/validation split (``val_permille``) keeps positions of one game on one side.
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
from typing import Dict, Iterator, List, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from alphacchess.distill_loader import DistillDataset, TargetConfig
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


class _Stream(IterableDataset):
    """Endless stream of batches over the shards assigned to this DataLoader worker."""

    def __init__(self, dirs: List[str], cfg: TrainConfig, want_val: bool, epoch_seed: int, endless: bool = True):
        self.dirs, self.cfg, self.want_val, self.epoch_seed, self.endless = dirs, cfg, want_val, epoch_seed, endless

    def __iter__(self) -> Iterator[Dict[str, np.ndarray]]:
        info = get_worker_info()
        wid, nw = (info.id, info.num_workers) if info else (0, 1)
        datasets = [DistillDataset(d) for d in self.dirs]
        work = [(ds, s) for ds in datasets for s in ds.shards]
        mine = work[wid::nw] or work  # more workers than shards: share
        epoch = 0
        while True:
            for ds in datasets:
                shards = [s for d, s in mine if d is ds]
                if not shards:
                    continue
                yield from ds.batches(
                    self.cfg.batch_size,
                    self.cfg.targets,
                    shuffle_buffer=self.cfg.shuffle_buffer,
                    seed=self.epoch_seed * 1_000_003 + epoch * 7919 + wid,
                    shards=shards,
                    game_filter=ds.split_filter(self.cfg.val_permille, self.want_val),
                )
            epoch += 1
            if not self.endless:
                return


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
        m = DistillDataset(d).manifest
        out.append(
            {
                "path": str(d),
                "distill_schema_version": m["distill_schema_version"],
                "generation_config_hash": m["generation_config_hash"],
                "seed": m["seed"],
                "teacher": m["teacher"],
                "games": m.get("games"),
                "positions": m.get("positions"),
                "metadata": m["metadata"],
            }
        )
    return out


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
    ident = dataset_identity(data_dirs)
    run_meta = {
        "metadata": dict(VERSION_METADATA),
        "train_schema_version": TRAIN_SCHEMA_VERSION,
        "net_config": asdict(net),
        "train_config": asdict(cfg),
        "datasets": ident,
    }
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

    val_stream = _Stream(data_dirs, cfg, want_val=True, epoch_seed=cfg.seed, endless=False)
    val = []
    for b in val_stream:
        val.append(_to_torch(b, device))
        if len(val) >= cfg.val_batches:
            break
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
            rec = {**(rec or {"step": step}), **evaluate(model, val, amp)}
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
            "datasets": json.dumps([{k: d[k] for k in ("generation_config_hash", "seed", "teacher")} for d in ident]),
        },
    )
    log(f"exported {onnx_path}")
    return onnx_path
