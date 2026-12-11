"""scripts/rl_loop.py (S3): config checks, promotion, and two tiny generations on the CPU with
resume after an interruption. Needs PyTorch, onnxruntime, xq-selfplay and xq-uci built with
the onnx feature; skipped otherwise."""

import copy
import glob
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import rl_loop  # noqa: E402

SELFPLAY = ROOT / "rust" / "target" / "release" / "xq-selfplay"
XQ_UCI = ROOT / "rust" / "target" / "release" / "xq-uci"
ORT_LIB = (glob.glob(os.path.join(os.path.dirname(ort.__file__), "capi", "libonnxruntime.so*")) or [""])[0]

CFG = {
    "name": "rl_t",
    "start": {"run": "start"},
    "distill_data_from": ["start"],
    "generations": 2,
    "selfplay": {"games": 4, "seed": 3, "visits": 24, "fast_visits": 8, "full_prob": 0.5, "temp_plies": 8,
                 "max_plies": 80, "game_minibatch": 4},
    "train": {"net": "2x16", "steps": 8, "batch_size": 16, "warmup_steps": 2, "lr": 0.0005, "val_permille": 200,
              "val_batches": 1, "eval_every": 8, "log_every": 4, "ckpt_every": 8, "shuffle_buffer": 64,
              "loader_workers": 0, "distill_fraction": 0.25},
    "gate": {"pairs": 1, "visits": 16, "minibatch": 8, "opening_plies": 2, "max_plies": 80, "seed": 5,
             "promote_score": 0.0},
    "benchmark": {"every": 1, "pairs": 1, "visits": 16, "minibatch": 8, "opening_plies": 2, "max_plies": 80,
                  "seed": 7, "opponents": ["depth 1"]},
}


def test_check_config_and_promotion():
    cfg = copy.deepcopy(CFG)
    rl_loop.check_config(cfg)
    assert rl_loop.promoted(0.55, {"gate": {"promote_score": 0.55}})
    assert not rl_loop.promoted(0.549, {"gate": {"promote_score": 0.55}})
    for broken in (
        {k: v for k, v in cfg.items() if k != "gate"},
        {**cfg, "selfplay": {**cfg["selfplay"], "visitz": 3}},
        {**cfg, "gate": {k: v for k, v in cfg["gate"].items() if k != "promote_score"}},
        {**cfg, "start": {}},
    ):
        with pytest.raises(SystemExit):
            rl_loop.check_config(broken)


needs_engines = pytest.mark.skipif(not (SELFPLAY.exists() and XQ_UCI.exists() and ORT_LIB),
                                   reason="xq-selfplay / xq-uci / onnxruntime library missing")


def make_start(root: Path) -> None:
    """A start 'pipeline run': tiny trained net + complete distillation data."""
    sys.path.insert(0, str(ROOT / "tests"))
    from test_train_distill import make_fake_dataset

    from alphacchess.train_distill import TrainConfig, train
    from alphacchess.xqnet import NetConfig

    data = root / "start" / "data"
    make_fake_dataset(data)
    m = json.loads((data / "manifest.json").read_text())
    (data / "manifest.json").write_text(json.dumps({**m, "status": "complete"}))
    train([str(data)], str(root / "start" / "train"), NetConfig(blocks=2, filters=16),
          TrainConfig(steps=6, batch_size=16, warmup_steps=2, log_every=3, eval_every=6, ckpt_every=6,
                      val_permille=200, val_batches=1, loader_workers=0, shuffle_buffer=64),
          "cpu", log=lambda *_: None)


def loop(root: Path, cfg: dict, *extra) -> subprocess.CompletedProcess:
    path = root / "cfg.json"
    path.write_text(json.dumps(cfg))
    env = {k: v for k, v in os.environ.items() if k not in ("PIKAFISH_PATH", "ORT_DYLIB_PATH")}
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "rl_loop.py"), "--config", str(path), "--root", str(root),
                        "--backend", "cpu", "--device", "cpu", "--ort-lib", ORT_LIB, "--parallel", "4",
                        "--concurrency", "1", *extra], capture_output=True, text=True, timeout=900, env=env, cwd=ROOT)
    if "no ONNX support" in r.stdout + r.stderr:
        pytest.skip("engines built without the onnx feature")
    return r


@needs_engines
def test_two_generations_promotion_and_resume(tmp_path):
    make_start(tmp_path)
    r = loop(tmp_path, CFG)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    run_dir = tmp_path / "rl_t"
    st = json.loads((run_dir / "state.json").read_text())
    g1, g2 = st["generations"]
    assert [g["generation"] for g in st["generations"]] == [1, 2] and g1["done"] and g2["done"]
    start_id = st["start"]["id"]
    # promote_score 0: every candidate is promoted
    assert g1["selfplay_network"]["id"] == start_id
    assert g1["gate"]["promoted"] and g2["selfplay_network"]["id"] == g1["candidate"]["id"]
    assert st["best"]["id"] == g2["candidate"]["id"]
    # continuous training: candidate 2 starts from candidate 1
    run2 = json.loads((Path(g2["candidate"]["ckpt"]).parent / "run.json").read_text())
    assert run2["init_from"]["checkpoint_id"] == g1["candidate"]["id"]
    run1 = json.loads((Path(g1["candidate"]["ckpt"]).parent / "run.json").read_text())
    assert run1["init_from"]["checkpoint_id"] == start_id
    # generation 2 trains on both generations' self-play data plus the distillation data
    assert sum(1 for d in run2["datasets"] if d.get("kind") == "selfplay") == 2
    # no Pikafish: benchmarks are skipped, not failed
    assert g1["benchmark"] is None and "no Pikafish" in r.stdout
    report = (run_dir / "report.md").read_text()
    assert "| 1 |" in report and "| 2 |" in report

    # rerun: nothing is redone
    r = loop(tmp_path, CFG)
    assert r.returncode == 0
    out = r.stdout.split("generations up to 2")[1]
    assert not any(t in out for t in ("gen_selfplay_data.py", "train_distill.py", "match_uci.py")), out
    assert len(json.loads((run_dir / "state.json").read_text())["generations"]) == 2

    # interrupted during generation 2's gate: only the gate is played again
    st = json.loads((run_dir / "state.json").read_text())
    g2 = st["generations"][1]
    for k in ("gate", "best_after", "benchmark", "done", "elapsed_s"):
        g2.pop(k, None)
    st["best"] = g2["selfplay_network"]
    (run_dir / "state.json").write_text(json.dumps(st))
    (run_dir / "gens" / "g002" / "gate.json").unlink()
    r = loop(tmp_path, CFG)
    assert r.returncode == 0, r.stdout[-3000:]
    out = r.stdout.split("generations up to 2")[1]
    assert "g002 self-play: g002 complete, skipped" in out and "g002 train:" in out and "exists, skipped" in out
    assert "match_uci.py" in out and "gen_selfplay_data.py" not in out and "train_distill.py" not in out
    st = json.loads((run_dir / "state.json").read_text())
    assert st["generations"][1]["done"] and st["best"]["id"] == st["generations"][1]["candidate"]["id"]

    # a changed config cannot continue this run
    r = loop(tmp_path, {**CFG, "generations": 3})
    assert r.returncode != 0 and "different version" in r.stderr


@needs_engines
def test_rejected_candidate_keeps_the_best(tmp_path):
    make_start(tmp_path)
    cfg = {**CFG, "gate": {**CFG["gate"], "promote_score": 1.01}, "benchmark": None}
    r = loop(tmp_path, cfg, "--max-generations", "2")
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    st = json.loads((tmp_path / "rl_t" / "state.json").read_text())
    g1, g2 = st["generations"]
    assert not g1["gate"]["promoted"] and not g2["gate"]["promoted"]
    assert st["best"]["id"] == st["start"]["id"]
    # self-play keeps using the start network, training still continues from the candidates
    assert g2["selfplay_network"]["id"] == st["start"]["id"]
    run2 = json.loads((Path(g2["candidate"]["ckpt"]).parent / "run.json").read_text())
    assert run2["init_from"]["checkpoint_id"] == g1["candidate"]["id"]

    # rl_v2-style run: start from the same network, import that run's self-play data (played by
    # the start network), skip generation 1's self-play, and train each candidate from the best
    v2 = {**cfg, "name": "rl_t2", "train": {**cfg["train"], "from": "best"},
          "start": {"run": "start", "selfplay_data": ["rl_t/data/g001", "rl_t/data/g002"], "skip_first_selfplay": True}}
    r = loop(tmp_path, v2)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    st = json.loads((tmp_path / "rl_t2" / "state.json").read_text())
    h1, h2 = st["generations"]
    assert h1["selfplay"] is None and not (tmp_path / "rl_t2" / "data" / "g001").exists()
    assert h2["selfplay"]["games"] == CFG["selfplay"]["games"]
    for h, n_sp in ((h1, 2), (h2, 3)):
        run = json.loads((Path(h["candidate"]["ckpt"]).parent / "run.json").read_text())
        # rejected candidates are dropped: both start from the best (= the start network)
        assert run["init_from"]["checkpoint_id"] == st["start"]["id"]
        assert sum(1 for d in run["datasets"] if d.get("kind") == "selfplay") == n_sp

    # imported data must have been played by the start network
    bad = {**v2, "name": "rl_t3", "start": {**v2["start"], "selfplay_data": ["rl_t2/data/g002"]}}
    (tmp_path / "rl_t2" / "data" / "g002" / "manifest.json").write_text(json.dumps(
        {**json.loads((tmp_path / "rl_t2" / "data" / "g002" / "manifest.json").read_text()),
         "network": {"weights_sha256": "0" * 16}}))
    r = loop(tmp_path, bad)
    assert r.returncode == 1 and "not played by the start network" in r.stdout


def test_benchmark_skipped_while_best_unchanged(tmp_path):
    cfg = {**CFG, "benchmark": {**CFG["benchmark"], "skip_if_best_unchanged": True}}
    env = {"pikafish": "/nonexistent/pikafish"}
    best = {"id": "net_a"}
    state = {"generations": [{"generation": 1, "benchmark": [{"network": "net_a"}]}, {"generation": 2}]}
    log = lambda *_: None  # noqa: E731
    # unchanged since its last benchmark: nothing is played (a match would fail on the fake engine)
    assert rl_loop.step_benchmark(cfg, env, 2, best, tmp_path, log, rl_loop.last_benchmarked(state)) is None
    assert rl_loop.last_benchmarked({"generations": [{"generation": 1, "benchmark": None}]}) is None


def test_train_start():
    st = {"start": {"ckpt": "s.pt"}, "best": {"ckpt": "b2.pt"},
          "generations": [{"generation": 1, "candidate": {"ckpt": "c1.pt"}, "best_after_ckpt": "s.pt"},
                          {"generation": 2, "candidate": {"ckpt": "c2.pt"}, "best_after_ckpt": "c2.pt"}]}
    cont, best = CFG, {**CFG, "train": {**CFG["train"], "from": "best"}}
    assert rl_loop.train_start(cont, st, 1) == rl_loop.train_start(best, st, 1) == "s.pt"
    assert rl_loop.train_start(cont, st, 2) == "c1.pt" and rl_loop.train_start(best, st, 2) == "s.pt"
    assert rl_loop.train_start(cont, st, 3) == "c2.pt" and rl_loop.train_start(best, st, 3) == "c2.pt"
