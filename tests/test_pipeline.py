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
        assert {"name", "generate", "train", "eval"} <= set(cfg), p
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
