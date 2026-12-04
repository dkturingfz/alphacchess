#!/usr/bin/env python3
"""Build small ONNX models that follow the engine's network contract, plus expected outputs.

Contract (docs/nn_model_contract.md): input `planes` f32 [N,15,10,9]; outputs
`policy_logits` f32 [N,8100] and `wdl` f32 [N,3] (or `value` f32 [N,1]); metadata
`action_encoding_version`, `observation_encoding_version`, `rules_version`, `checkpoint_id`.

Writes into --out:
  test_wdl.onnx, test_value.onnx      random-weight MLPs (seeded)
  test_bad_metadata.onnx              wrong action_encoding_version (must be refused)
  expected.json                       FENs + outputs computed by onnxruntime (Python) on the
                                      Python reference encoding, for the Rust parity test

Requires: onnx, onnxruntime, numpy (dev only).
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alphacchess.versions import VERSION_METADATA  # noqa: E402
from alphacchess.xiangqi_game import INITIAL_FEN, XiangqiState  # noqa: E402

HIDDEN = 64


def build(head: str, seed: int) -> onnx.ModelProto:
    rng = np.random.default_rng(seed)
    w = lambda *s: (rng.standard_normal(s) / np.sqrt(s[0])).astype(np.float32)  # noqa: E731
    inits = [
        numpy_helper.from_array(np.array([-1, 1350], dtype=np.int64), "flat_shape"),
        numpy_helper.from_array(w(1350, HIDDEN), "w1"),
        numpy_helper.from_array((rng.standard_normal(HIDDEN) * 0.1).astype(np.float32), "b1"),
        numpy_helper.from_array(w(HIDDEN, 8100), "wp"),
        numpy_helper.from_array(np.zeros(8100, np.float32), "bp"),
    ]
    nodes = [
        helper.make_node("Reshape", ["planes", "flat_shape"], ["x"]),
        helper.make_node("Gemm", ["x", "w1", "b1"], ["h0"]),
        helper.make_node("Relu", ["h0"], ["h"]),
        helper.make_node("Gemm", ["h", "wp", "bp"], ["policy_logits"]),
    ]
    if head == "wdl":
        inits += [numpy_helper.from_array(w(HIDDEN, 3), "wv"), numpy_helper.from_array(np.zeros(3, np.float32), "bv")]
        nodes.append(helper.make_node("Gemm", ["h", "wv", "bv"], ["wdl"]))
        out_v = helper.make_tensor_value_info("wdl", TensorProto.FLOAT, ["N", 3])
    else:
        inits += [numpy_helper.from_array(w(HIDDEN, 1), "wv"), numpy_helper.from_array(np.zeros(1, np.float32), "bv")]
        nodes += [helper.make_node("Gemm", ["h", "wv", "bv"], ["v0"]), helper.make_node("Tanh", ["v0"], ["value"])]
        out_v = helper.make_tensor_value_info("value", TensorProto.FLOAT, ["N", 1])
    graph = helper.make_graph(
        nodes,
        f"xq_test_{head}",
        [helper.make_tensor_value_info("planes", TensorProto.FLOAT, ["N", 15, 10, 9])],
        [helper.make_tensor_value_info("policy_logits", TensorProto.FLOAT, ["N", 8100]), out_v],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 8
    meta = {**VERSION_METADATA, "checkpoint_id": f"test_{head}_seed{seed}"}
    helper.set_model_props(model, meta)
    onnx.checker.check_model(model)
    return model


def sample_fens(n: int, seed: int) -> list[str]:
    rng = random.Random(seed)
    fens = [INITIAL_FEN]
    while len(fens) < n:
        st = XiangqiState.from_fen(INITIAL_FEN)
        for _ in range(rng.randint(1, 80)):
            if st.is_terminal():
                break
            st.apply_action(rng.choice(st.legal_actions()))
        if not st.is_terminal():
            fens.append(st.to_fen())
    return fens


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--positions", type=int, default=12)
    args = ap.parse_args()
    import onnxruntime as ort

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fens = sample_fens(args.positions, args.seed)
    x = np.array([XiangqiState.from_fen(f).observation_tensor() for f in fens], dtype=np.float32)
    expected = {"fens": fens, "models": {}}
    for head in ("wdl", "value"):
        path = out / f"test_{head}.onnx"
        onnx.save(build(head, args.seed), path)
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        pol, val = sess.run(None, {"planes": x})
        if head == "wdl":
            e = np.exp(val - val.max(axis=1, keepdims=True))
            value = (e[:, 0] - e[:, 2]) / e.sum(axis=1)
        else:
            value = val[:, 0]
        expected["models"][path.name] = {"policy_logits": pol.tolist(), "value": value.tolist()}
    bad = build("wdl", args.seed)  # wrong encoding version: the engine must refuse it
    helper.set_model_props(bad, {**VERSION_METADATA, "action_encoding_version": "v0_other"})
    onnx.save(bad, out / "test_bad_metadata.onnx")
    (out / "expected.json").write_text(json.dumps(expected))
    print(f"wrote {out}/test_wdl.onnx, test_value.onnx, expected.json ({len(fens)} positions)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
