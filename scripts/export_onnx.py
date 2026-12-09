#!/usr/bin/env python3
"""Export a training checkpoint (ckpt-*.pt / latest.pt) to ONNX and check it.

    python scripts/export_onnx.py --ckpt runs/d1/latest.pt --out net.onnx
    python scripts/export_onnx.py --ckpt runs/d1/latest.pt --out net-fp16.onnx --fp16

The export follows docs/nn_model_contract.md; the ONNX outputs are compared with PyTorch on
random positions with onnxruntime (CPU) when it is installed.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alphacchess.xqnet import NetConfig, XqNet, export_onnx  # noqa: E402


def check_onnx(model: XqNet, path: str, n: int = 8, seed: int = 0) -> tuple[float, float, float]:
    """Compare onnxruntime (CPU) with the float32 PyTorch net on random positions.

    Returns (max |policy logit diff|, max |wdl logit diff|, policy top-1 agreement).
    """
    import random

    import numpy as np
    import onnxruntime as ort

    from alphacchess.xiangqi_game import INITIAL_FEN, XiangqiState

    rng = random.Random(seed)
    xs = []
    for _ in range(n):
        st = XiangqiState.from_fen(INITIAL_FEN)
        for _ in range(rng.randint(0, 60)):
            if st.is_terminal():
                break
            st.apply_action(rng.choice(st.legal_actions()))
        xs.append(st.observation_tensor())
    x = np.array(xs, dtype=np.float32)
    with torch.no_grad():
        tp, tw = model.eval()(torch.from_numpy(x))
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    op, ow = sess.run(["policy_logits", "wdl"], {"planes": x})
    top1 = float((op.argmax(1) == tp.numpy().argmax(1)).mean())
    return float(np.abs(op - tp.numpy()).max()), float(np.abs(ow - tw.numpy()).max()), top1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fp16", action="store_true", help="half-precision weights/compute (float32 inputs/outputs)")
    ap.add_argument("--check-positions", type=int, default=8, help="random positions compared with PyTorch")
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = XqNet(NetConfig(**ck["net_config"]))
    model.load_state_dict(ck["model"])
    extra = {
        "checkpoint_id": ck["checkpoint_id"],
        "train_schema_version": ck["train_schema_version"],
        "datasets": json.dumps([{k: d[k] for k in ("generation_config_hash", "seed", "teacher")} for d in ck["datasets"]]),
    }
    export_onnx(model, a.out, extra, fp16=a.fp16)
    try:
        dp, dw, top1 = check_onnx(model, a.out, n=a.check_positions)
        print(
            f"exported {a.out} ({ck['checkpoint_id']}, {'fp16' if a.fp16 else 'fp32'}); vs float32 torch: "
            f"max |policy diff| {dp:.2e}, max |wdl diff| {dw:.2e}, policy top-1 agreement {top1:.3f}"
        )
    except ImportError:
        print(f"exported {a.out} ({ck['checkpoint_id']}); onnxruntime not installed, not checked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
