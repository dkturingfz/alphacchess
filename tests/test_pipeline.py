"""One-click pipeline (scripts/pipeline.py): argument/config guards always; the whole smoke
pipeline (Pikafish data -> training -> ONNX -> xq-uci match -> report, then a rerun that skips
every finished stage) when PIKAFISH_PATH, PyTorch and onnxruntime are available."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _pipe(*args, env=None):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "pipeline.py"), *map(str, args)],
                          capture_output=True, text=True, cwd=ROOT, env=env, timeout=1800)


def _cfg(tmp_path, name="t", **over):
    cfg = json.loads((ROOT / "configs" / "pipeline_smoke.json").read_text())
    cfg.update(name=name, **over)
    p = tmp_path / f"{name}-{len(over)}.json"
    p.write_text(json.dumps(cfg))
    return p


def test_versioned_configs_parse():
    for p in (ROOT / "configs").glob("pipeline_*.json"):
        cfg = json.loads(p.read_text())
        assert {"name", "train", "eval"} <= set(cfg), p
        assert ("generate" in cfg) != ("data_from" in cfg), p
        assert cfg["eval"]["opponents"], p


def test_unknown_stage_and_changed_config_are_refused(tmp_path):
    r = _pipe("--config", _cfg(tmp_path), "--root", tmp_path / "runs", "--stages", "generate,bogus")
    assert r.returncode != 0 and "unknown stages" in r.stderr
    env = {k: v for k, v in os.environ.items() if k != "PIKAFISH_PATH"}
    r = _pipe("--config", _cfg(tmp_path), "--root", tmp_path / "runs", "--stages", "preflight", env=env)
    assert r.returncode == 1  # no Pikafish: a clear stop, not a traceback
    assert "Pikafish not found" in (tmp_path / "runs" / "t" / "pipeline.log").read_text()
    # same run name, different config contents -> refused, the existing run is not mixed
    r = _pipe("--config", _cfg(tmp_path, seed_note=1), "--root", tmp_path / "runs", "--stages", "preflight")
    assert r.returncode != 0 and "different version of config" in r.stderr


@pytest.mark.skipif(not os.environ.get("PIKAFISH_PATH"), reason="PIKAFISH_PATH not set")
def test_smoke_pipeline_end_to_end_and_rerun_skips(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    if not shutil.which("cargo") and not (ROOT / "rust" / "target" / "release" / "xq-uci").exists():
        pytest.skip("no cargo and no xq-uci binary")
    cfg = json.loads((ROOT / "configs" / "pipeline_smoke.json").read_text())
    cfg["generate"]["games"] = 12
    cfg["train"]["steps"] = 60
    cfg["eval"]["pairs"] = 1
    p = tmp_path / "smoke.json"
    p.write_text(json.dumps(cfg))
    root = tmp_path / "runs"
    # relative --root: the engines run in other directories, so paths must be made absolute
    r = _pipe("--config", p, "--root", os.path.relpath(root, ROOT), "--workers", 2)
    run = root / cfg["name"]
    assert r.returncode == 0, (run / "pipeline.log").read_text()[-3000:]
    rep = json.loads((run / "report.json").read_text())
    assert rep["data"]["games"] == 12
    for k in ("action_encoding_version", "observation_encoding_version", "dataset_schema_version", "rules_version"):
        assert k in rep["data"]["metadata"]
    res = rep["eval"][0]
    assert res["games"] == 2 and sum(res["wdl"].values()) == 2
    assert list((run / "train").glob("xq_*_s60.onnx"))

    r = _pipe("--config", p, "--root", root, "--workers", 2)
    assert r.returncode == 0
    tail = (run / "pipeline.log").read_text().split("stages")[-1]
    assert "generate: complete" in tail and "train: xq_" in tail and "eval: " in tail
    assert tail.count("skipped") == 3  # generate, train, the one eval match


def _bare_env():
    """A machine without Pikafish: the train-only and report-only stages must not need it."""
    return {k: v for k, v in os.environ.items() if k not in ("PIKAFISH_PATH", "ORT_DYLIB_PATH")}


def test_checked_stages():
    import importlib.util

    spec = importlib.util.spec_from_file_location("pipeline", ROOT / "scripts" / "pipeline.py")
    pipeline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pipeline)
    assert pipeline.checked_stages(["preflight"]) == ["generate", "train", "eval"]
    assert pipeline.checked_stages(pipeline.STAGES) == ["generate", "train", "eval"]
    assert pipeline.checked_stages(["preflight", "train"]) == ["train"]
    assert pipeline.checked_stages(["eval", "report"]) == ["eval"]
    assert pipeline.checked_stages(["report"]) == []
    pooled = {"data_from": ["x", "y"]}  # trains on other runs' data: nothing to generate
    assert pipeline.checked_stages(["preflight"], pooled) == ["train", "eval"]
    assert pipeline.checked_stages(pipeline.STAGES, pooled) == ["train", "eval"]
    assert pipeline.checked_stages(["generate"], pooled) == []


def _pooled_cfg(tmp_path, sources, name="pooled"):
    cfg = json.loads((ROOT / "configs" / "pipeline_smoke.json").read_text())
    del cfg["generate"]
    cfg.update(name=name, data_from=sources)
    p = tmp_path / f"{name}.json"
    p.write_text(json.dumps(cfg))
    return p


def test_data_from_config_is_validated(tmp_path):
    root = tmp_path / "runs"
    for bad, msg in (([], "non-empty list"), (["a", "a"], "distinct"), (["pooled"], "distinct")):
        r = _pipe("--config", _pooled_cfg(tmp_path, bad), "--root", root, "--stages", "report")
        assert r.returncode != 0 and msg in r.stderr, r.stderr
    both = json.loads(_pooled_cfg(tmp_path, ["a"]).read_text())
    both["generate"] = json.loads((ROOT / "configs" / "pipeline_smoke.json").read_text())["generate"]
    (tmp_path / "both.json").write_text(json.dumps(both))
    r = _pipe("--config", tmp_path / "both.json", "--root", root, "--stages", "report")
    assert r.returncode != 0 and "both 'generate' and 'data_from'" in r.stderr


def test_data_from_sources_are_checked(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    root = tmp_path / "runs"
    cfg = _pooled_cfg(tmp_path, ["a", "b"])

    def train_log():
        r = _pipe("--config", cfg, "--root", root, "--stages", "train", env=_bare_env())
        assert r.returncode == 1
        return (root / "pooled" / "pipeline.log").read_text().split("stages ['train']")[-1]

    def put(run, **over):
        (root / run / "data").mkdir(parents=True, exist_ok=True)
        m = {"status": "complete", "games": 10, "games_requested": 10, "position_shards": [], "game_shards": [],
             "generation_config_hash": "h1", "seed": 1, **over}
        (root / run / "data" / "manifest.json").write_text(json.dumps(m))

    put("a")
    tail = train_log()
    assert "Pikafish not found" not in tail and "train needs the generated data" in tail and "/b/data" in tail
    put("b", status="interrupted", games=4)
    assert "is not complete" in train_log()
    put("b", generation_config_hash="h2", seed=2)
    assert "different generation settings" in train_log()
    put("b")
    assert "same seed" in train_log()


def test_split_machine_prerequisites_without_pikafish(tmp_path):
    root = tmp_path / "runs"
    cfg = _cfg(tmp_path)
    run = root / "t"
    # report alone needs nothing
    r = _pipe("--config", cfg, "--root", root, "--stages", "report", env=_bare_env())
    assert r.returncode == 0, (run / "pipeline.log").read_text()
    assert (run / "report.md").exists()
    pytest.importorskip("torch")
    pytest.importorskip("onnx")

    def train_log():
        r = _pipe("--config", cfg, "--root", root, "--stages", "train", env=_bare_env())
        assert r.returncode == 1
        tail = (run / "pipeline.log").read_text().split("stages ['train']")[-1]
        assert "Pikafish not found" not in tail  # a training machine needs no engine
        return tail

    assert "train needs the generated data" in train_log()
    data = run / "data"
    data.mkdir()
    manifest = {"status": "interrupted", "games": 10, "position_shards": ["positions-00000.jsonl.gz"],
                "game_shards": ["games-00000.jsonl.gz"]}
    (data / "manifest.json").write_text(json.dumps(manifest))
    assert "is not complete" in train_log()
    manifest.update(status="complete", games=json.loads(cfg.read_text())["generate"]["games"])
    (data / "manifest.json").write_text(json.dumps(manifest))
    (data / "games-00000.jsonl.gz").write_bytes(b"")
    assert "positions-00000.jsonl.gz" in train_log() and "copy is incomplete" in (run / "pipeline.log").read_text()


@pytest.mark.skipif(not os.environ.get("PIKAFISH_PATH"), reason="PIKAFISH_PATH not set")
def test_stages_on_three_machines(tmp_path):
    """generate on A, train on B (no Pikafish), eval+report on C, moving only the documented files."""
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    if not shutil.which("cargo") and not (ROOT / "rust" / "target" / "release" / "xq-uci").exists():
        pytest.skip("no cargo and no xq-uci binary")
    cfg = json.loads((ROOT / "configs" / "pipeline_smoke.json").read_text())
    cfg["generate"]["games"] = 8
    cfg["train"]["steps"] = 40
    cfg["eval"]["pairs"] = 1
    p = tmp_path / "smoke.json"
    p.write_text(json.dumps(cfg))
    a, b, c = (tmp_path / m / "runs" for m in "abc")
    name = cfg["name"]

    r = _pipe("--config", p, "--root", a, "--stages", "generate", "--workers", 2)
    assert r.returncode == 0, (a / name / "pipeline.log").read_text()[-3000:]
    assert not (a / name / "train").exists()
    shutil.copytree(a / name / "data", b / name / "data")

    r = _pipe("--config", p, "--root", b, "--stages", "train", env=_bare_env())
    assert r.returncode == 0, (b / name / "pipeline.log").read_text()[-3000:]
    (c / name / "train").mkdir(parents=True)
    for f in [*(b / name / "train").glob("*.onnx"), b / name / "train" / "train_log.jsonl", b / name / "train" / "run.json"]:
        shutil.copy2(f, c / name / "train")
    (c / name / "data").mkdir()
    shutil.copy2(a / name / "data" / "manifest.json", c / name / "data")
    for s in ("generate", "train"):  # machine records travel with the outputs
        src = (a if s == "generate" else b) / name / f"preflight-{s}.json"
        shutil.copy2(src, c / name)

    r = _pipe("--config", p, "--root", c, "--stages", "eval,report")
    assert r.returncode == 0, (c / name / "pipeline.log").read_text()[-3000:]
    rep = json.loads((c / name / "report.json").read_text())
    assert rep["data"]["games"] == 8 and rep["train"]["last"]["step"] == 40
    assert rep["eval"][0]["games"] == 2
    assert set(rep["machines"]) == {"generate", "train", "eval"}
    assert rep["machines"]["train"]["checked_for"] == ["train"] and "pikafish" not in rep["machines"]["train"]


@pytest.mark.skipif(not os.environ.get("PIKAFISH_PATH"), reason="PIKAFISH_PATH not set")
def test_train_on_data_from_two_runs(tmp_path):
    """Two generate-only runs (different seeds) pooled by a data_from config: train + report."""
    pytest.importorskip("torch")
    pytest.importorskip("onnx")
    root = tmp_path / "runs"
    for name, seed in (("g1", 1), ("g2", 2)):
        cfg = json.loads((ROOT / "configs" / "pipeline_smoke.json").read_text())
        cfg["name"] = name
        cfg["generate"].update(games=6, seed=seed)
        (tmp_path / f"{name}.json").write_text(json.dumps(cfg))
        r = _pipe("--config", tmp_path / f"{name}.json", "--root", root, "--stages", "generate", "--workers", 2)
        assert r.returncode == 0, (root / name / "pipeline.log").read_text()[-3000:]
    p = _pooled_cfg(tmp_path, ["g1", "g2"])
    cfg = json.loads(p.read_text())
    cfg["train"]["steps"] = 20
    p.write_text(json.dumps(cfg))
    r = _pipe("--config", p, "--root", root, "--stages", "generate,train,report", env=_bare_env())
    log = (root / "pooled" / "pipeline.log").read_text()
    assert r.returncode == 0, log[-3000:]
    assert "generate: data comes from runs ['g1', 'g2'], skipped" in log
    assert not (root / "pooled" / "data").exists()
    run = json.loads((root / "pooled" / "train" / "run.json").read_text())
    assert len(json.dumps(run).split("generation_config_hash")) >= 3  # both datasets identified
    rep = json.loads((root / "pooled" / "report.json").read_text())
    assert rep["data"]["games"] == 12 and [s["seed"] for s in rep["data"]["sources"]] == [1, 2]
    assert rep["train"]["last"]["step"] == 20
    md = (root / "pooled" / "report.md").read_text()
    assert "12 games" in md and "g1: 6 games" in md and "g2: 6 games" in md
