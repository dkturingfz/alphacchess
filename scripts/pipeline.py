#!/usr/bin/env python3
"""One-click distillation pipeline: preflight -> generate -> train -> eval -> report.

    python scripts/pipeline.py --config configs/pipeline_smoke.json --pikafish /path/to/pikafish
    python scripts/pipeline.py --config configs/pipeline_distill_v1.json --pikafish ... --ort-lib ...

Everything goes to <root>/<config name>/ (default root: runs/):
  data/   distillation data (scripts/gen_distill_data.py)
  train/  checkpoints, train_log.jsonl, exported ONNX (scripts/train_distill.py)
  eval/   one match report per Pikafish setting (scripts/match_uci.py)
  pipeline.log, preflight.json, report.json, report.md

Every stage is resumable: run the same command again after an interruption and finished
work is kept (complete data and exported models are skipped, partial ones resumed).
Machine-specific paths come from the command line or environment only:
  --pikafish  or PIKAFISH_PATH     teacher / opponent engine
  --ort-lib   or ORT_DYLIB_PATH    ONNX Runtime library used by xq-uci (GPU build for cuda /
                                   tensorrt); falls back to the onnxruntime Python package's
                                   CPU library with a warning
  --xq-uci                         engine binary (default rust/target/release/xq-uci, built
                                   with `cargo build --release -p xq-uci --features onnx` if
                                   missing and cargo is available)

Stages can run on different machines, in order (docs/pipeline.md): preflight only checks what
the selected stages need (e.g. `--stages train` needs neither Pikafish nor xq-uci), each stage
refuses to start without the previous stage's output, and each machine's preflight is kept in
preflight-<stage>.json for the report.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PY = sys.executable
EXE = ".exe" if os.name == "nt" else ""
STAGES = ["preflight", "generate", "train", "eval", "report"]
POSITIONS_PER_GAME = 156  # measured average (labelled positions per game, default settings)
BYTES_PER_POSITION = 100  # measured, gzip JSONL


class PipelineError(RuntimeError):
    pass


class Log:
    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.f = open(path, "a", encoding="utf-8")

    def __call__(self, msg: str = "") -> None:
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()


def run(cmd: List[str], log: Log, env: Optional[Dict[str, str]] = None) -> None:
    """Run a command, streaming its output to the console and the pipeline log."""
    log("$ " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                         cwd=ROOT, env={**os.environ, **(env or {})})
    assert p.stdout is not None
    try:
        for line in p.stdout:
            line = line.rstrip()
            if line and "Warning" not in line and "warnings.warn" not in line:
                log("  " + line)
    except KeyboardInterrupt:
        # let the child stop cleanly (it flushes its shards / checkpoints), then re-raise
        if os.name != "nt":
            p.send_signal(signal.SIGINT)
        try:
            p.wait(timeout=60)
        except subprocess.TimeoutExpired:
            p.kill()
        raise
    if p.wait() != 0:
        raise PipelineError(f"command failed (exit {p.returncode}): {cmd[1] if len(cmd) > 1 else cmd[0]}")


# ---------------------------------------------------------------------------- preflight


def find_ort_lib(cli: str, log: Log) -> tuple[str, str]:
    """(path, kind) of the ONNX Runtime library for xq-uci."""
    p = cli or os.environ.get("ORT_DYLIB_PATH", "")
    if p:
        if not os.path.isfile(p):
            raise PipelineError(f"ONNX Runtime library not found: {p}")
        return p, "given"
    try:
        out = subprocess.run([PY, str(ROOT / "scripts" / "ort_dylib_path.py")], capture_output=True, text=True)
        if out.returncode == 0 and out.stdout.strip():
            import onnxruntime

            gpu = ("CUDAExecutionProvider", "TensorrtExecutionProvider")
            providers = [p for p in onnxruntime.get_available_providers() if p in gpu]
            if providers:  # onnxruntime-gpu
                log(f"no --ort-lib / ORT_DYLIB_PATH; using the Python package's ONNX Runtime ({', '.join(providers)})")
                return out.stdout.strip(), "python-package (" + ", ".join(providers) + ")"
            log("warning: no --ort-lib / ORT_DYLIB_PATH; using the CPU ONNX Runtime of the Python package")
            return out.stdout.strip(), "python-package (CPU only)"
    except OSError:
        pass
    raise PipelineError("no ONNX Runtime library: pass --ort-lib (GPU build for cuda/tensorrt) or set ORT_DYLIB_PATH")


def ensure_xq_uci(path: str, log: Log) -> str:
    exe = Path(path) if path else ROOT / "rust" / "target" / "release" / f"xq-uci{EXE}"

    def onnx_enabled() -> bool:
        if not exe.is_file():
            return False
        from alphacchess.uci_match import UciEngine

        e = UciEngine(str(exe), {"Evaluator": "onnx"})
        try:
            e.send("isready")
            lines = e.read_until("readyok")
        finally:
            e.close()
        return not any("no ONNX support" in l for l in lines)

    if onnx_enabled():
        return str(exe)
    if path:
        raise PipelineError(f"{exe} is missing or was built without the onnx feature")
    if not shutil.which("cargo"):
        raise PipelineError("xq-uci with ONNX support is missing and cargo is not installed (https://rustup.rs)")
    log("building xq-uci with the onnx feature ...")
    run(["cargo", "build", "--release", "-p", "xq-uci", "--features", "onnx", "--manifest-path",
         str(ROOT / "rust" / "Cargo.toml")], log)
    if not onnx_enabled():
        raise PipelineError("xq-uci build finished but the binary has no ONNX support")
    return str(exe)


def probe_backend(xq_uci: str, ort_lib: str, backend: str, minibatch: int, run_dir: Path, log: Log) -> Optional[str]:
    """Load a small contract-conforming model with the requested backend; returns an error or None."""
    from alphacchess.uci_match import UciEngine

    probe_dir = run_dir / "probe"
    if not (probe_dir / "test_wdl.onnx").exists():
        run([PY, str(ROOT / "scripts" / "make_test_onnx_model.py"), "--out", str(probe_dir)], log)
    e = UciEngine(xq_uci, {"Evaluator": "onnx", "WeightsFile": str(probe_dir / "test_wdl.onnx"), "Backend": backend,
                           "MiniBatch": str(minibatch), "OrtLibrary": ort_lib,
                           "TrtCacheDir": str(run_dir / "trt_cache")})
    try:
        err = next((l for l in e.init_lines if "error" in l), None)
        if err:
            return err
        mv, _ = e.best_move("rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1", [], "nodes 64")
        return None if mv != "(none)" else "engine returned no move"
    finally:
        e.close()


def teacher_speed(pikafish: str, label_go: str, multipv: int) -> float:
    """Seconds per labelled position on this machine (one thread)."""
    from alphacchess.uci_match import START_FEN, UciEngine

    e = UciEngine(pikafish, {"Threads": "1", "Hash": "64", "MultiPV": str(multipv), "UCI_ShowWDL": "true"})
    line = ["h2e2", "h9g7", "h0g2", "i9h9", "i0h0", "b9c7", "b0c2", "c6c5"]
    try:
        t = time.time()
        for k in range(len(line) + 1):
            e.search(START_FEN, line[:k], label_go)
        return (time.time() - t) / (len(line) + 1)
    finally:
        e.close()


WORK_STAGES = ["generate", "train", "eval"]  # the stages with machine requirements


def checked_stages(stages: List[str]) -> List[str]:
    """Work stages whose requirements preflight checks: the selected ones; all of them when
    preflight runs alone (`--stages preflight`, the full check of a one-machine setup)."""
    work = [s for s in WORK_STAGES if s in stages]
    return work if work or stages != ["preflight"] else list(WORK_STAGES)


def preflight(cfg: dict, args, stages: List[str], run_dir: Path, log: Log) -> dict:
    """Check this machine for the selected stages only: generate needs Pikafish; train needs
    PyTorch and onnx; eval needs Pikafish, xq-uci and an ONNX Runtime library."""
    check = checked_stages(stages)
    info: Dict[str, object] = {"checked_for": check, "host": platform.node(), "python": sys.version.split()[0],
                               "platform": platform.platform(), "cpu_count": os.cpu_count()}
    problems: List[str] = []
    # Python packages
    if "train" in check:
        try:
            import torch

            info["torch"] = torch.__version__
            info["cuda"] = torch.cuda.is_available()
            if torch.cuda.is_available():
                info["gpu"] = torch.cuda.get_device_name(0)
                info["gpu_bf16"] = torch.cuda.is_bf16_supported()
            elif args.device in ("auto", "cuda"):
                log("warning: PyTorch has no CUDA: training will run on the CPU (slow)")
        except ImportError:
            problems.append("PyTorch is not installed (pip install torch; CUDA 12.8+ build for RTX 50xx)")
    mods = (["numpy", "onnx"] if "train" in check else []) + (["onnxruntime"] if "eval" in check else [])
    for mod in mods:
        try:
            __import__(mod)
        except ImportError:
            problems.append(f"Python package {mod} missing (pip install {mod})")
    if "generate" in check or "train" in check:
        try:
            import xq_core  # noqa: F401

            info["xq_core"] = True
        except ImportError:
            info["xq_core"] = False
            log("warning: xq_core extension not installed (make rust-python); refereeing and data encoding "
                "fall back to the slow Python reference")
    # engines
    pikafish = ""
    if "generate" in check or "eval" in check:
        pikafish = args.pikafish or os.environ.get("PIKAFISH_PATH", "")
        if not pikafish or not os.path.isfile(pikafish):
            problems.append("Pikafish not found: pass --pikafish or set PIKAFISH_PATH")
    if problems:
        raise PipelineError("preflight failed:\n  - " + "\n  - ".join(problems))
    if pikafish:
        info["pikafish"] = pikafish
    if "eval" in check:
        ort_lib, kind = find_ort_lib(args.ort_lib, log)
        info["ort_lib"], info["ort_lib_kind"] = ort_lib, kind
        xq_uci = ensure_xq_uci(args.xq_uci, log)
        info["xq_uci"] = xq_uci
        backend = args.backend or cfg["eval"]["backend"]
        err = probe_backend(xq_uci, ort_lib, backend, cfg["eval"]["minibatch"], run_dir, log)
        if err and backend != "cpu":
            log(f"warning: backend {backend} unusable ({err}); evaluation falls back to cpu")
            info["backend_error"] = err
            backend = "cpu"
            err = probe_backend(xq_uci, ort_lib, backend, cfg["eval"]["minibatch"], run_dir, log)
        if err:
            raise PipelineError(f"xq-uci cannot run the ONNX test model: {err}")
        info["eval_backend"] = backend
    if "generate" in check:  # estimates
        g = cfg["generate"]
        workers = args.workers or max(1, (os.cpu_count() or 2) - 1)
        sec = teacher_speed(pikafish, g["label_go"], g["label_multipv"])
        positions = g["games"] * POSITIONS_PER_GAME
        info.update(
            {
                "generate_workers": workers,
                "teacher_ms_per_position": round(sec * 1000, 1),
                "estimated_positions": positions,
                "estimated_generate_hours": round(positions * sec / workers / 3600, 1),
                "estimated_data_gb": round(positions * BYTES_PER_POSITION / 1e9, 2),
            }
        )
        free = shutil.disk_usage(run_dir).free
        info["disk_free_gb"] = round(free / 1e9, 1)
        if free < positions * BYTES_PER_POSITION * 1.5:
            raise PipelineError(f"not enough disk space: ~{info['estimated_data_gb']} GB needed, "
                                f"{info['disk_free_gb']} GB free")
    log("preflight: " + json.dumps(info, ensure_ascii=False))
    return info


def require_complete_data(cfg: dict, run_dir: Path) -> None:
    """train must not silently learn from partial data (e.g. an incomplete copy from another machine)."""
    m = run_dir / "data" / "manifest.json"
    if not m.exists():
        raise PipelineError(f"train needs the generated data: run the generate stage first, or copy "
                            f"<run>/data from the machine that generated it to {run_dir / 'data'}")
    mm = json.loads(m.read_text())
    want = cfg["generate"]["games"]
    if mm.get("status") != "complete" or mm.get("games") != want:
        raise PipelineError(f"data in {m.parent} is not complete (status {mm.get('status')}, "
                            f"{mm.get('games')}/{want} games): finish the generate stage first")
    missing = [s for s in mm.get("position_shards", []) + mm.get("game_shards", []) if not (m.parent / s).exists()]
    if missing:
        raise PipelineError(f"{len(missing)} data shards listed in the manifest are missing from {m.parent} "
                            f"(e.g. {missing[0]}): the copy is incomplete")


# ---------------------------------------------------------------------------- stages


def stage_generate(cfg: dict, info: dict, run_dir: Path, log: Log) -> None:
    g = dict(cfg["generate"])
    data = run_dir / "data"
    manifest = data / "manifest.json"
    cmd = [PY, str(ROOT / "scripts" / "gen_distill_data.py"), "--out", str(data), "--games", str(g.pop("games")),
           "--seed", str(g.pop("seed")), "--workers", str(info["generate_workers"]), "--engine", str(info["pikafish"])]
    for k, v in g.items():
        cmd += ["--" + k.replace("_", "-"), str(v)]
    if manifest.exists():
        m = json.loads(manifest.read_text())
        if m.get("status") == "complete" and m.get("games") == cfg["generate"]["games"]:
            log(f"generate: complete ({m['games']} games, {m['positions']} positions), skipped")
            return
        log(f"generate: resuming ({m.get('games', 0)} games done)")
        cmd.append("--resume")
    run(cmd, log)


def stage_train(cfg: dict, args, run_dir: Path, log: Log) -> Path:
    t = dict(cfg["train"])
    out = run_dir / "train"
    onnx = sorted(out.glob(f"xq_*_s{t['steps']}.onnx"))
    if onnx:
        log(f"train: {onnx[-1].name} exists, skipped")
        return onnx[-1]
    require_complete_data(cfg, run_dir)
    cmd = [PY, str(ROOT / "scripts" / "train_distill.py"), "--data", str(run_dir / "data"), "--out", str(out),
           "--net", t.pop("net"), "--device", args.device]
    for k, v in t.items():
        cmd += ["--" + k.replace("_", "-"), str(v)]
    if (out / "latest.pt").exists():
        log("train: resuming from latest.pt")
        cmd.append("--resume")
    run(cmd, log)
    onnx = sorted(out.glob(f"xq_*_s{cfg['train']['steps']}.onnx"))
    if not onnx:
        raise PipelineError("training finished without an exported ONNX model")
    return onnx[-1]


def stage_eval(cfg: dict, info: dict, model: Path, run_dir: Path, log: Log, force: bool) -> None:
    e = cfg["eval"]
    out = run_dir / "eval"
    out.mkdir(exist_ok=True)
    for opp in e["opponents"]:
        label = opp.replace(" ", "")
        rep = out / f"{model.stem}_vs_pikafish_{label}.json"
        if rep.exists() and not force:
            log(f"eval: {rep.name} exists, skipped")
            continue
        cmd = [PY, str(ROOT / "scripts" / "match_uci.py"), "--engine-a", str(info["xq_uci"]),
               "--engine-b", str(info["pikafish"]), "--a-go", f"nodes {e['visits']}", "--b-go", opp,
               "--pairs", str(e["pairs"]), "--opening-plies", str(e["opening_plies"]),
               "--max-plies", str(e["max_plies"]), "--seed", str(e["seed"]), "--out", str(rep), "--quiet"]
        for k, v in {"Evaluator": "onnx", "WeightsFile": str(model), "Backend": info["eval_backend"],
                     "MiniBatch": e["minibatch"], "OrtLibrary": info["ort_lib"],
                     "TrtCacheDir": str(run_dir / "trt_cache")}.items():
            cmd += ["--a-option", f"{k}={v}"]
        run(cmd, log)


def stage_report(cfg: dict, info: dict, run_dir: Path, log: Log) -> dict:
    rep: Dict[str, object] = {"config_name": cfg["name"], "config_hash": cfg["_hash"], "preflight": info}
    machines = {s: json.loads((run_dir / f"preflight-{s}.json").read_text())
                for s in WORK_STAGES if (run_dir / f"preflight-{s}.json").exists()}
    if machines:
        rep["machines"] = machines
    m = run_dir / "data" / "manifest.json"
    if m.exists():
        mm = json.loads(m.read_text())
        rep["data"] = {k: mm.get(k) for k in ("status", "games", "positions", "end_reasons", "teacher",
                                                "generation_config_hash", "metadata")}
    logf = run_dir / "train" / "train_log.jsonl"
    if logf.exists():
        recs = [json.loads(l) for l in logf.read_text().splitlines() if l.strip()]
        vals = [r for r in recs if "val_policy_kl" in r]
        rep["train"] = {
            "last": recs[-1] if recs else None,
            "best_val_policy_kl": min(vals, key=lambda r: r["val_policy_kl"]) if vals else None,
            "models": sorted(p.name for p in (run_dir / "train").glob("*.onnx")),
        }
    evals = []
    for p in sorted((run_dir / "eval").glob("*.json")) if (run_dir / "eval").exists() else []:
        d = json.loads(p.read_text())
        evals.append({"file": p.name, "opponent_go": d["engine_b"]["go"], "engine_b": d["engine_b"]["name"],
                      "a_go": d["engine_a"]["go"], "games": d["games_played"], "wdl": d["a_wdl"],
                      "score": d["a_score"], "elo": d.get("a_elo"), "elo_95": [d.get("a_elo_95_low"), d.get("a_elo_95_high")],
                      "end_reasons": d["end_reasons"]})
    rep["eval"] = evals
    (run_dir / "report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False))
    md = [f"# Pipeline report: {cfg['name']}", "", f"config hash `{cfg['_hash']}`", ""]
    if "data" in rep:
        d = rep["data"]
        md += [f"- data: {d['games']} games, {d['positions']} positions ({d['status']}), teacher {d['teacher']['engine_name']}"]
    if "train" in rep and rep["train"]["last"]:
        last, best = rep["train"]["last"], rep["train"]["best_val_policy_kl"]
        md += [f"- train: step {last.get('step')}; last val KL {last.get('val_policy_kl')}, val top-1 {last.get('val_policy_top1')}"]
        if best:
            md += [f"- best val KL {best['val_policy_kl']} at step {best['step']}"]
    for s, m in machines.items():
        hw = m.get("gpu") if s == "train" and m.get("cuda") else f"{m.get('cpu_count')} CPUs"
        md += [f"- {s} ran on {m.get('host') or '?'} ({hw})"]
    md += ["", "| vs Pikafish | games | W-D-L | score | Elo (95%) |", "|---|---|---|---|---|"]
    for e in evals:
        w = e["wdl"]
        md.append(f"| {e['opponent_go']} | {e['games']} | {w['win']}-{w['draw']}-{w['loss']} | {e['score']} | "
                  f"{e['elo']} ({e['elo_95'][0]}, {e['elo_95'][1]}) |")
    md += ["", "Development matches, not a milestone benchmark (docs/benchmark_protocol.md)."]
    (run_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    log("report written: " + str(run_dir / "report.md"))
    return rep


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--root", default=str(ROOT / "runs"))
    ap.add_argument("--pikafish", default="")
    ap.add_argument("--ort-lib", default="")
    ap.add_argument("--xq-uci", default="")
    ap.add_argument("--device", default="auto", help="training device: auto | cuda | cpu")
    ap.add_argument("--backend", default="", help="override eval.backend: cpu | cuda | tensorrt | tensorrt-fp32")
    ap.add_argument("--workers", type=int, default=0, help="generation workers (default: CPU count - 1)")
    ap.add_argument("--stages", default=",".join(STAGES), help="comma list, e.g. eval,report")
    ap.add_argument("--force-eval", action="store_true", help="replay matches even if their reports exist")
    args = ap.parse_args()

    raw = Path(args.config).read_bytes()
    cfg = json.loads(raw)
    cfg["_hash"] = hashlib.sha256(raw).hexdigest()[:16]
    run_dir = Path(args.root).resolve() / cfg["name"]  # absolute: engines run in other directories
    run_dir.mkdir(parents=True, exist_ok=True)
    log = Log(run_dir / "pipeline.log")
    stages = [s.strip() for s in args.stages.split(",") if s.strip()]
    unknown = set(stages) - set(STAGES)
    if unknown:
        raise SystemExit(f"unknown stages {sorted(unknown)}; valid: {STAGES}")
    cfg_copy = run_dir / "config.json"
    if cfg_copy.exists() and json.loads(cfg_copy.read_text()).get("_hash") != cfg["_hash"]:
        raise SystemExit(f"{run_dir} belongs to a different version of config '{cfg['name']}': "
                         "rename the config's name or use another --root")
    cfg_copy.write_text(json.dumps(cfg, indent=2))
    log(f"pipeline {cfg['name']} (config {cfg['_hash']}), stages {stages}, output {run_dir}")
    t0 = time.time()
    try:
        info = preflight(cfg, args, stages, run_dir, log)  # always: other stages need its paths
        (run_dir / "preflight.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
        for s in WORK_STAGES:  # which machine ran which stage, for the report
            if s in stages:
                (run_dir / f"preflight-{s}.json").write_text(json.dumps(info, indent=2, ensure_ascii=False))
        model: Optional[Path] = None
        if "generate" in stages:
            stage_generate(cfg, info, run_dir, log)
        if "train" in stages:
            model = stage_train(cfg, args, run_dir, log)
        if "eval" in stages:
            if model is None:
                found = sorted((run_dir / "train").glob(f"xq_*_s{cfg['train']['steps']}.onnx"))
                if not found:
                    raise PipelineError("eval needs a trained model: run the train stage first, or copy "
                                        f"<run>/train/xq_*_s{cfg['train']['steps']}.onnx (and train_log.jsonl, "
                                        f"run.json for the report) to {run_dir / 'train'}")
                model = found[-1]
            stage_eval(cfg, info, model, run_dir, log, args.force_eval)
        if "report" in stages:
            stage_report(cfg, info, run_dir, log)
    except PipelineError as e:
        log(f"STOPPED: {e}")
        log("fix the problem and run the same command again; finished work is kept")
        return 1
    except KeyboardInterrupt:
        log("interrupted; run the same command again to continue")
        return 130
    log(f"done in {(time.time() - t0) / 3600:.2f} h")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
