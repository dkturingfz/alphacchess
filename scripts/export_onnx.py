#!/usr/bin/env python3
"""Export a training checkpoint (ckpt-*.pt / latest.pt) to ONNX and check it.

    python scripts/export_onnx.py --ckpt runs/d1/latest.pt --out net.onnx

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


def check_onnx(model: XqNet, path: str, n: int = 8, seed: int = 0) -> float:
    """Max abs difference between PyTorch and onnxruntime outputs on random positions."""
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
    return float(max(np.abs(op - tp.numpy()).max(), np.abs(ow - tw.numpy()).max()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    model = XqNet(NetConfig(**ck["net_config"]))
    model.load_state_dict(ck["model"])
    extra = {
        "checkpoint_id": ck["checkpoint_id"],
        "train_schema_version": ck["train_schema_version"],
        "datasets": json.dumps([{k: d[k] for k in ("generation_config_hash", "seed", "teacher")} for d in ck["datasets"]]),
    }
    export_onnx(model, a.out, extra)
    try:
        diff = check_onnx(model, a.out)
        print(f"exported {a.out} ({ck['checkpoint_id']}); max |onnx - torch| = {diff:.2e}")
    except ImportError:
        print(f"exported {a.out} ({ck['checkpoint_id']}); onnxruntime not installed, not checked")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
