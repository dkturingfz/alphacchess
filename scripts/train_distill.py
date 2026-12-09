#!/usr/bin/env python3
"""Train the policy/value network on distillation and/or self-play data and export it to ONNX.

    python scripts/train_distill.py --data data/distill/run1 --out runs/d1 --net 10x128 \
        --steps 100000 --batch-size 1024 --device cuda

Self-play training from a distilled network (docs/selfplay_training.md): self-play
directories oldest first; distillation data is mixed in at --distill-fraction per batch:

    python scripts/train_distill.py --data runs/distill_v1/data data/selfplay/gen1 data/selfplay/gen2 \
        --out runs/rl1/train-gen2 --net 20x256 --init-from runs/distill_v4/train/latest.pt \
        --lr 2e-4 --warmup-steps 200 --steps 9000 --replay-window 5000000

Writes <out>/run.json, train_log.jsonl, ckpt-<step>.pt, latest.pt and the final
<checkpoint_id>.onnx (docs/nn_model_contract.md), loadable by xq-uci (Evaluator=onnx).
Continue an interrupted run with --resume (same arguments).
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import fields
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alphacchess.distill_loader import TargetConfig  # noqa: E402
from alphacchess.selfplay_loader import SelfplayTargetConfig  # noqa: E402
from alphacchess.train_distill import TrainConfig, train  # noqa: E402
from alphacchess.xqnet import NetConfig  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True,
                    help="dataset directories (distillation and/or self-play; self-play ones oldest first)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--net", default="10x128", help="<blocks>x<filters>")
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu | cuda:1 ...")
    ap.add_argument("--resume", action="store_true")
    nested = ("targets", "selfplay_targets")
    for f in fields(TrainConfig):
        if f.name not in nested:
            ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)

    def add_targets(cls, prefix: str) -> None:
        for f in fields(cls):
            dest = prefix.replace("-", "_") + f.name
            flag = "--" + prefix + f.name.replace("_", "-")
            if isinstance(f.default, bool):
                ap.add_argument(flag, dest=dest, type=lambda s: s.lower() in ("1", "true", "yes"), default=f.default)
            else:
                ap.add_argument(flag, dest=dest, type=type(f.default), default=f.default)

    add_targets(TargetConfig, "")  # distillation targets
    add_targets(SelfplayTargetConfig, "sp-")  # self-play targets: --sp-policy-prune, --sp-value-q-weight, ...
    a = ap.parse_args()
    targets = TargetConfig(**{f.name: getattr(a, f.name) for f in fields(TargetConfig)})
    sp = SelfplayTargetConfig(**{f.name: getattr(a, "sp_" + f.name) for f in fields(SelfplayTargetConfig)})
    cfg = TrainConfig(**{f.name: getattr(a, f.name) for f in fields(TrainConfig) if f.name not in nested},
                      targets=targets, selfplay_targets=sp)
    train(a.data, a.out, NetConfig.parse(a.net), cfg, a.device, a.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
