"""Training side: network shapes, loss masking, encoder/action square consistency, ONNX export
parity, and a full train -> checkpoint -> resume -> ONNX run on a synthetic dataset.

Skipped when PyTorch is not installed."""

import gzip
import json
import random

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from alphacchess.distill import DISTILL_SCHEMA_VERSION  # noqa: E402
from alphacchess.distill_loader import DistillDataset  # noqa: E402
from alphacchess.notation import action_to_iccs  # noqa: E402
from alphacchess.train_distill import TrainConfig, lr_at, train  # noqa: E402
from alphacchess.versions import VERSION_METADATA  # noqa: E402
from alphacchess.xiangqi_game import INITIAL_FEN, XiangqiState  # noqa: E402
from alphacchess.xqnet import NetConfig, XqNet, losses  # noqa: E402


def test_forward_shapes():
    m = XqNet(NetConfig(blocks=2, filters=16))
    p, w = m(torch.zeros(3, 15, 10, 9))
    assert p.shape == (3, 8100) and w.shape == (3, 3)


def test_policy_index_is_from_times_90_plus_to():
    """The attention head's [from, to] matrix flattens to the v1_8100 action id, and the
    square index of the board tensor (row * 9 + col) is the encoder's: a legal move's
    'from' square holds a piece of the side to move in the observation planes."""
    m = XqNet(NetConfig(blocks=1, filters=8))
    st = XiangqiState.from_fen(INITIAL_FEN)
    obs = np.array(st.observation_tensor())
    for a in st.legal_actions():
        frm = a // 90
        r, c = divmod(frm, 9)
        assert obs[0:7, r, c].sum() == 1  # red to move: a red piece on the from square
    x = torch.randn(1, 8, 10, 9)
    tokens = x.flatten(2).transpose(1, 2)
    assert torch.equal(tokens[0, 4 * 9 + 7], x[0, :, 4, 7])
    q, k = torch.randn(1, 90, 4), torch.randn(1, 90, 4)
    mat = torch.bmm(q, k.transpose(1, 2)).reshape(1, 8100)
    assert torch.isclose(mat[0, 37 * 90 + 12], (q[0, 37] * k[0, 12]).sum())
    assert m(torch.zeros(1, 15, 10, 9))[0].shape == (1, 8100)


def test_losses_ignore_illegal_moves_and_stay_finite():
    logits = torch.randn(2, 8100, requires_grad=True)
    wdl = torch.randn(2, 3, requires_grad=True)
    legal = torch.zeros(2, 8100, dtype=torch.bool)
    legal[:, [5, 9, 100]] = True
    pol = torch.zeros(2, 8100)
    pol[:, 5], pol[:, 9] = 0.75, 0.25
    b = {"legal_mask": legal, "policy": pol, "wdl": torch.tensor([[1.0, 0, 0], [0.2, 0.5, 0.3]])}
    L = losses(logits, wdl, b)
    (L["policy_ce"] + L["value_ce"]).backward()
    assert all(torch.isfinite(v) for v in L.values())
    assert logits.grad[:, 6].abs().max() == 0  # illegal logits get no gradient
    assert L["policy_kl"] >= -1e-5


def test_lr_schedule():
    c = TrainConfig(steps=100, warmup_steps=10, lr=1.0, lr_final_frac=0.1)
    assert lr_at(0, c) == pytest.approx(0.1) and lr_at(9, c) == pytest.approx(1.0)
    assert lr_at(10, c) == pytest.approx(1.0) and lr_at(100, c) == pytest.approx(0.1)


def make_fake_dataset(path, games=12, seed=0):
    """Synthetic pikafish_distill_v1 data: the 'teacher' prefers low action ids."""
    rng = random.Random(seed)
    path.mkdir(parents=True)
    header = {**VERSION_METADATA, "distill_schema_version": DISTILL_SCHEMA_VERSION}
    recs = []
    for g in range(games):
        st = XiangqiState.from_fen(INITIAL_FEN)
        for ply in range(30):
            if st.is_terminal():
                break
            legal = st.legal_actions()
            lines = [
                {"move": action_to_iccs(a), "action": a, "score_type": "cp", "score": 30 - 10 * i,
                 "wdl": [300 - 50 * i, 600, 100 + 50 * i], "depth": 8, "bound": ""}
                for i, a in enumerate(sorted(legal)[:3])
            ]
            recs.append({"game_id": g, "ply": ply, "fen": f"{st.to_fen()} - - {st.rule60} 1", "stm": "w" if st.current_player() == 1 else "b",
                         "rule60": st.rule60, "in_check": False, "rep_count": 0, "window_has_repeat": False,
                         "legal_count": len(legal), "bestmove": lines[0]["move"], "played": lines[0]["move"],
                         "multipv": lines, "nodes": 1, "result_red": 0.0, "game_reason": "max_plies", "game_plies": 30})
            st.apply_action(rng.choice(legal))
    with gzip.open(path / "positions-00000.jsonl.gz", "wt") as f:
        f.write(json.dumps({"_header": header}) + "\n")
        for r in recs:
            f.write(json.dumps(r) + "\n")
    (path / "manifest.json").write_text(json.dumps({
        "metadata": dict(VERSION_METADATA), "distill_schema_version": DISTILL_SCHEMA_VERSION,
        "generation_config_hash": "fake", "seed": seed, "teacher": {"engine_name": "fake"},
        "games": games, "positions": len(recs)}))
    return len(recs)


def test_train_resume_and_export(tmp_path):
    data = tmp_path / "data"
    make_fake_dataset(data)
    assert len(list(DistillDataset(data).records())) > 0
    cfg = TrainConfig(steps=40, batch_size=32, warmup_steps=5, log_every=10, eval_every=20, ckpt_every=20,
                      val_permille=200, val_batches=2, loader_workers=0, shuffle_buffer=64, lr=3e-3)
    out = tmp_path / "run"
    onnx_path = train([str(data)], str(out), NetConfig(blocks=2, filters=16), cfg, "cpu", log=lambda *_: None)
    log = [json.loads(l) for l in (out / "train_log.jsonl").read_text().splitlines()]
    train_ce = [r["policy_ce"] for r in log if "policy_ce" in r]
    assert train_ce[-1] < train_ce[0]  # learns the synthetic teacher
    assert any("val_policy_ce" in r for r in log)
    ck = torch.load(out / "latest.pt", weights_only=False)
    assert ck["step"] == 40 and ck["metadata"] == VERSION_METADATA
    assert ck["datasets"][0]["teacher"] == {"engine_name": "fake"}

    with pytest.raises(SystemExit):  # existing checkpoints and no --resume
        train([str(data)], str(out), NetConfig(blocks=2, filters=16), cfg, "cpu", log=lambda *_: None)
    cfg2 = TrainConfig(**{**cfg.__dict__, "steps": 60})
    with pytest.raises(SystemExit):  # different run config
        train([str(data)], str(out), NetConfig(blocks=2, filters=16), cfg2, "cpu", resume=True, log=lambda *_: None)

    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    m = onnx.load(str(onnx_path))
    meta = {p.key: p.value for p in m.metadata_props}
    for k, v in VERSION_METADATA.items():
        assert meta[k] == v
    assert meta["checkpoint_id"] == ck["checkpoint_id"]
    model = XqNet(NetConfig(blocks=2, filters=16))
    model.load_state_dict(ck["model"])
    x = np.random.default_rng(0).integers(0, 2, (5, 15, 10, 9)).astype(np.float32)
    with torch.no_grad():
        tp, tw = model.eval()(torch.from_numpy(x))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    op, ow = sess.run(["policy_logits", "wdl"], {"planes": x})
    assert np.abs(op - tp.numpy()).max() < 1e-4 and np.abs(ow - tw.numpy()).max() < 1e-4


def test_fp16_export_is_a_drop_in_replacement(tmp_path):
    """--fp16 export: float32 inputs/outputs, precision metadata, close to the float32 net."""
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from alphacchess.xqnet import export_onnx

    torch.manual_seed(0)
    model = XqNet(NetConfig(blocks=2, filters=32))
    paths = {}
    for prec in ("fp32", "fp16"):
        paths[prec] = str(tmp_path / f"{prec}.onnx")
        export_onnx(model, paths[prec], {"checkpoint_id": "t"}, fp16=prec == "fp16")
        m = onnx.load(paths[prec])
        assert {p.key: p.value for p in m.metadata_props}["precision"] == prec
        for v in [*m.graph.input, *m.graph.output]:
            assert v.type.tensor_type.elem_type == onnx.TensorProto.FLOAT, v.name
    rng = random.Random(0)
    xs, legal = [], []
    while len(xs) < 32:
        st = XiangqiState.from_fen(INITIAL_FEN)
        for _ in range(rng.randint(0, 80)):
            if st.is_terminal():
                break
            st.apply_action(rng.choice(st.legal_actions()))
        if not st.is_terminal():
            xs.append(st.observation_tensor())
            legal.append(st.legal_actions())
    x = np.array(xs, dtype=np.float32)
    out = {k: ort.InferenceSession(p, providers=["CPUExecutionProvider"]).run(None, {"planes": x}) for k, p in paths.items()}
    for i, L in enumerate(legal):
        a, b = (torch.softmax(torch.from_numpy(out[k][0][i, L]).double(), 0) for k in ("fp32", "fp16"))
        assert float((a * (a / b).log()).sum()) < 1e-3
    assert np.abs(out["fp16"][1] - out["fp32"][1]).max() < 0.05
    # the float32 model is unchanged by an fp16 export
    assert next(model.parameters()).dtype == torch.float32
