"""Self-play training side (S2): target computation, replay window, distill / self-play
mixing, and a small self-play data -> init_from training -> ONNX -> xq-uci run."""

import glob
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from alphacchess.selfplay_loader import (  # noqa: E402
    Cpuct,
    SelfplayDataset,
    SelfplayTargetConfig,
    drop_reason,
    policy_target,
    pruned_visits,
    q_to_wdl,
    replay_window,
    value_target,
)
from alphacchess.train_distill import TrainConfig, _Stream, mixed_distill_count, train  # noqa: E402
from alphacchess.xqnet import NetConfig  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "rust" / "target" / "release" / "xq-selfplay"
XQ_UCI = ROOT / "rust" / "target" / "release" / "xq-uci"
# the search's defaults (Lc0)
CPUCT = Cpuct(1.745, 38739.0, 3.894)


def rec(children, root_visits=None, **kw):
    r = {"game_id": 0, "ply": 4, "fen": "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1",
         "stm": "w", "rule60": 0, "in_check": False, "window_has_repeat": False, "children": children,
         "root_visits": root_visits or 1 + sum(c[1] for c in children), "root_q": 0.2, "result_red": 1,
         "game_reason": "no_legal_moves"}
    r.update(kw)
    return r


# ---------------------------------------------------------------- targets


def test_policy_without_pruning_is_the_visit_distribution():
    r = rec([[10, 600, 0.3, 0.5], [20, 150, 0.1, 0.3], [30, 49, -0.2, 0.2]])
    p = policy_target(r, SelfplayTargetConfig(policy_prune=False), CPUCT)
    assert p == pytest.approx({10: 600 / 799, 20: 150 / 799, 30: 49 / 799})


def test_pruning_removes_forced_visits_only():
    # 800 visits; a weaker move (q 0.1, prior 0.2) got 150 visits, partly forced by its
    # prior; a bad move with a small (noise) prior got 5 visits, all of them forced
    kids = [[10, 600, 0.3, 0.5], [20, 150, 0.1, 0.2], [30, 5, -0.6, 0.02], [40, 9, -0.1, 0.0]]
    r = rec(kids)
    v = pruned_visits(r, CPUCT, 2.0)
    assert v[10] == 600  # best untouched
    assert v[20] == 150 - math.floor(math.sqrt(2 * 0.2 * 800))  # trimmed by the forced amount
    assert 30 not in v  # its visits were all forced: pruned away
    assert v[40] == 9  # prior 0: no exploration bonus, so no forced visits to remove
    p = policy_target(r, SelfplayTargetConfig(), CPUCT)
    assert sum(p.values()) == pytest.approx(1.0)
    assert p[10] > 600 / 799


def test_pruning_keeps_a_child_whose_puct_beats_the_best():
    # a child whose PUCT score is already above the best's cannot be reduced at all
    kids = [[10, 500, 0.0, 0.6], [20, 299, 0.9, 0.05]]
    assert pruned_visits(rec(kids), CPUCT, 2.0) == {10: 500.0, 20: 299.0}
    kids = [[10, 600, 0.3, 0.5], [20, 150, 0.28, 0.2]]
    assert pruned_visits(rec(kids), CPUCT, 2.0) == {10: 600.0, 20: 150.0}


def test_pruned_child_would_still_not_be_selected():
    kids = [[10, 400, 0.2, 0.4], [20, 200, 0.1, 0.35], [30, 150, 0.05, 0.25]]
    r = rec(kids)
    v = pruned_visits(r, CPUCT, 2.0)
    n = r["root_visits"]
    c = CPUCT(n) * math.sqrt(n - 1)
    best = 0.2 + c * 0.4 / 401
    for a, q, p in ((20, 0.1, 0.35), (30, 0.05, 0.25)):
        if a in v:
            assert q + c * p / (1 + v[a]) <= best + 1e-9


def test_value_target_blends_result_and_q():
    r = rec([[10, 5, 0.0, 1.0]], root_q=0.4, result_red=1, stm="w")
    assert value_target(r, 0.0) == pytest.approx((1, 0, 0))
    assert value_target(r, 1.0) == pytest.approx((0.4, 0.6, 0.0))
    assert value_target(r, 0.25) == pytest.approx((0.75 + 0.1, 0.15, 0.0))
    # black to move in a red win: a loss for the side to move
    assert value_target(rec([[10, 5, 0.0, 1.0]], root_q=-0.4, result_red=1, stm="b"), 0.0) == pytest.approx((0, 0, 1))
    # max_plies is an artificial draw: the search value only
    assert value_target(rec([[10, 5, 0.0, 1.0]], root_q=-0.5, result_red=0, game_reason="max_plies"), 0.25) == \
        pytest.approx((0.0, 0.5, 0.5))


def test_q_to_wdl_keeps_the_expectation():
    for q in (-1, -0.3, 0, 0.55, 1):
        w, d, l = q_to_wdl(q)
        assert w - l == pytest.approx(q) and w + d + l == pytest.approx(1) and min(w, d, l) >= 0


def test_history_dependent_positions_are_dropped():
    cfg = SelfplayTargetConfig()
    assert drop_reason(rec([[1, 1, 0, 1]], rule60=81), cfg) == "rule60"
    assert drop_reason(rec([[1, 1, 0, 1]], window_has_repeat=True), cfg) == "window_repeat"
    assert drop_reason(rec([[1, 1, 0, 1]], in_check=True), cfg) is None
    assert drop_reason(rec([[1, 1, 0, 1]], in_check=True), SelfplayTargetConfig(drop_in_check=True)) == "in_check"


def test_replay_window_keeps_the_newest_directories(tmp_path):
    dirs = []
    for i, n in enumerate([100, 200, 300, 400]):
        d = tmp_path / f"gen{i}"
        d.mkdir()
        (d / "manifest.json").write_text(json.dumps({"positions": n}))
        dirs.append(str(d))
    assert replay_window(dirs, 0) == dirs
    assert replay_window(dirs, 700) == dirs[2:]
    assert replay_window(dirs, 750) == dirs[2:]
    assert replay_window(dirs, 900) == dirs[1:]
    assert replay_window(dirs, 50) == dirs[3:]  # the newest is always kept


def test_mixed_distill_count():
    cfg = TrainConfig(batch_size=100, distill_fraction=0.2)
    assert mixed_distill_count(cfg, True, True) == 20
    assert mixed_distill_count(cfg, True, False) is None
    assert mixed_distill_count(cfg, False, True) is None
    with pytest.raises(ValueError):
        mixed_distill_count(TrainConfig(batch_size=100, distill_fraction=0.0), True, True)
    with pytest.raises(ValueError):
        mixed_distill_count(TrainConfig(batch_size=4, distill_fraction=0.05), True, True)


# ---------------------------------------------------------------- with generated data

needs_engine = pytest.mark.skipif(not ENGINE.exists(), reason="xq-selfplay not built")

SMALL = ["--evaluator", "random_mlp", "--hidden", "16", "--visits", "64", "--fast-visits", "16", "--full-prob", "0.5",
         "--max-plies", "120", "--temp-plies", "10", "--game-minibatch", "4", "--progress-every", "0"]


@pytest.fixture(scope="module")
def selfplay_dir(tmp_path_factory):
    if not ENGINE.exists():
        pytest.skip("xq-selfplay not built")
    out = tmp_path_factory.mktemp("sp") / "gen1"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_selfplay_data.py"), "--out", str(out),
                        "--games", "8", "--seed", "5", "--parallel", "4", *SMALL],
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr
    return out


@needs_engine
def test_selfplay_dataset_batches_and_stats(selfplay_dir):
    ds = SelfplayDataset(selfplay_dir)
    assert ds.cpuct is not None and ds.cpuct.init == pytest.approx(1.745)
    st = ds.stats()
    assert st["positions"] > 0 and st["kept"] + sum(st["dropped"].values()) == st["positions"]
    assert 0 < st["mean_visit_mass_kept_by_pruning"] <= 1
    n = 0
    for b in ds.batches(16, shuffle_buffer=32):
        assert b["planes"].shape[1:] == (15, 10, 9) and b["policy"].shape[1] == 8100
        np.testing.assert_allclose(b["policy"].sum(1), 1, atol=1e-5)
        np.testing.assert_allclose(b["wdl"].sum(1), 1, atol=1e-5)
        assert not (b["policy"] * ~b["legal_mask"]).any(), "policy mass on an illegal move"
        n += len(b["wdl"])
    assert n == st["kept"]


@needs_engine
def test_mixed_stream_puts_the_distill_share_in_every_batch(selfplay_dir, tmp_path):
    from test_train_distill import make_fake_dataset

    make_fake_dataset(tmp_path / "distill")
    cfg = TrainConfig(batch_size=10, distill_fraction=0.3, shuffle_buffer=16, val_permille=0, loader_workers=0)
    stream = _Stream([str(tmp_path / "distill"), str(selfplay_dir)], cfg, want_val=False, epoch_seed=0)
    it = iter(stream)
    for _ in range(5):
        b = next(it)
        assert len(b["wdl"]) == 10
        # the fake teacher's policy has exactly 3 moves; self-play targets come from search
        distill_rows = [i for i in range(10) if (b["policy"][i] > 0).sum() == 3 and b["wdl"][i, 1] == pytest.approx(0.6)]
        assert distill_rows == [0, 1, 2]


def _ort_lib():
    try:
        import onnxruntime
    except ImportError:
        return None
    libs = glob.glob(os.path.join(os.path.dirname(onnxruntime.__file__), "capi", "libonnxruntime.so*"))
    return libs[0] if libs else None


@needs_engine
def test_selfplay_training_from_a_checkpoint_exports_a_playable_net(selfplay_dir, tmp_path):
    from test_train_distill import make_fake_dataset

    net = NetConfig(blocks=2, filters=16)
    make_fake_dataset(tmp_path / "distill")
    base = TrainConfig(steps=10, batch_size=16, warmup_steps=2, log_every=5, eval_every=10, ckpt_every=10,
                       val_permille=200, val_batches=2, loader_workers=0, shuffle_buffer=32)
    train([str(tmp_path / "distill")], str(tmp_path / "d"), net, base, "cpu", log=lambda *_: None)
    init = tmp_path / "d" / "latest.pt"

    cfg = TrainConfig(**{**base.__dict__, "steps": 12, "lr": 2e-4, "init_from": str(init), "distill_fraction": 0.25})
    onnx_path = train([str(tmp_path / "distill"), str(selfplay_dir)], str(tmp_path / "rl"), net, cfg, "cpu",
                      log=lambda *_: None)
    run = json.loads((tmp_path / "rl" / "run.json").read_text())
    ck0 = torch.load(init, weights_only=False)
    assert run["init_from"] == {"checkpoint_id": ck0["checkpoint_id"], "step": 10}
    assert [d.get("kind", "distill") for d in run["datasets"]] == ["distill", "selfplay"]
    assert run["datasets"][1]["network"]["evaluator"] == "random_mlp"
    assert run["train_config"]["distill_fraction"] == 0.25
    log = [json.loads(l) for l in (tmp_path / "rl" / "train_log.jsonl").read_text().splitlines()]
    assert log[0]["step"] == 0 and "val_policy_ce" in log[0]  # the starting network, before any step
    assert log[-1]["step"] == 12 and "val_policy_ce" in log[-1]
    # started from the checkpoint: the first logged loss is close to where the base run ended
    ck = torch.load(tmp_path / "rl" / "latest.pt", weights_only=False)
    assert ck["checkpoint_id"] != ck0["checkpoint_id"]

    with pytest.raises(SystemExit):  # a different network shape cannot start from it
        train([str(selfplay_dir)], str(tmp_path / "bad"), NetConfig(blocks=3, filters=16), cfg, "cpu",
              log=lambda *_: None)

    lib = _ort_lib()
    if lib is None or not XQ_UCI.exists():
        pytest.skip("onnxruntime library or xq-uci not available")
    from alphacchess.uci_match import START_FEN, UciEngine

    eng = UciEngine(str(XQ_UCI), {"Evaluator": "onnx", "WeightsFile": str(onnx_path), "Backend": "cpu",
                                  "OrtLibrary": lib, "MiniBatch": "8"})
    try:
        if any("no ONNX support" in l for l in eng.init_lines):
            pytest.skip("xq-uci built without ONNX support (cargo build --release -p xq-uci --features onnx)")
        assert not any("error" in l for l in eng.init_lines), eng.init_lines
        lines = eng.search(START_FEN, [], "nodes 64")
        move = lines[-1].split()[1]
        assert len(move) == 4, lines
    finally:
        eng.close()
