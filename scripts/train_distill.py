#!/usr/bin/env python3
"""Train the policy/value network on Pikafish distillation data and export it to ONNX.

    python scripts/train_distill.py --data data/distill/run1 --out runs/d1 --net 10x128 \
        --steps 100000 --batch-size 1024 --device cuda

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
from alphacchess.train_distill import TrainConfig, train  # noqa: E402
from alphacchess.xqnet import NetConfig  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", nargs="+", required=True, help="distillation dataset directories")
    ap.add_argument("--out", required=True)
    ap.add_argument("--net", default="10x128", help="<blocks>x<filters>")
    ap.add_argument("--device", default="auto", help="auto | cuda | cpu | cuda:1 ...")
    ap.add_argument("--resume", action="store_true")
    for f in fields(TrainConfig):
        if f.name != "targets":
            ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    for f in fields(TargetConfig):
        if f.type in ("bool", bool):
            ap.add_argument("--" + f.name.replace("_", "-"), type=lambda s: s.lower() in ("1", "true", "yes"),
                            default=f.default)
        else:
            ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    a = ap.parse_args()
    targets = TargetConfig(**{f.name: getattr(a, f.name) for f in fields(TargetConfig)})
    cfg = TrainConfig(**{f.name: getattr(a, f.name) for f in fields(TrainConfig) if f.name != "targets"}, targets=targets)
    train(a.data, a.out, NetConfig.parse(a.net), cfg, a.device, a.resume)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
