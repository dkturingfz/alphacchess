#!/usr/bin/env python3
"""Self-play reinforcement learning loop (docs/rl_loop.md):
self-play -> train -> gate -> (benchmark) -> report, one generation after another.

    python scripts/rl_loop.py --config configs/rl_smoke.json --backend cpu
    python scripts/rl_loop.py --config configs/rl_v1.json --backend tensorrt --pikafish /path/to/pikafish

Everything goes to <root>/<config name>/ (default root: runs/):
  data/gNNN/         self-play data of generation N (scripts/gen_selfplay_data.py), played by the
                     best network at that time
  gens/gNNN/train/   candidate network N, trained from candidate N-1 (generation 1: the start
                     checkpoint) on the self-play replay window plus distillation data
  gens/gNNN/gate.json        candidate N vs the best network (scripts/match_uci.py)
  gens/gNNN/bench_*.json     the best network vs Pikafish, every `benchmark.every` generations
  state.json, report.json, report.md, rl.log

Each candidate starts from the previous candidate (`train.from`: "previous_candidate", the
default) or from the best network (`train.from`: "best": a rejected candidate is dropped);
self-play always uses the best network. A candidate is promoted when it scores at least
`gate.promote_score` against the best.

A run can start from any trained network and reuse self-play data already played by it:
  "start": {"run": "rl_v1_20x256", "train_dir": "gens/g003/train",
            "selfplay_data": ["rl_v1_20x256/data/g004", ...], "skip_first_selfplay": true}
(`selfplay_data`: directories under the root, oldest first, every one played by the start
network; `skip_first_selfplay`: generation 1 trains on them without playing new games).
`benchmark.skip_if_best_unchanged`: no benchmark while the best network is the one last
benchmarked (the matches are deterministic, so they would repeat the last result).

Run the same command again after an interruption: finished steps are kept (complete data,
exported models and match reports are reused; partial ones resumed). Machine-specific paths
come from the command line or the environment only:
  --ort-lib  or ORT_DYLIB_PATH   ONNX Runtime library (GPU build for cuda / tensorrt)
  --pikafish or PIKAFISH_PATH    benchmark opponent (optional: without it benchmarks are skipped)
  --backend                      cpu | cuda | tensorrt (self-play, gate and benchmark networks)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from pipeline import PY, EXE, Log, PipelineError, ensure_xq_uci, find_ort_lib, run  # noqa: E402

from alphacchess.selfplay_data import SelfplayConfig  # noqa: E402

RL_SCHEMA_VERSION = "rl_loop_v1"
SECTIONS = ("start", "distill_data_from", "generations", "selfplay", "train", "gate")


# ---------------------------------------------------------------------------- config


def load_config(path: str) -> dict:
    raw = Path(path).read_bytes()
    cfg = json.loads(raw)
    cfg["_hash"] = hashlib.sha256(raw).hexdigest()[:16]
    check_config(cfg)
    return cfg


def check_config(cfg: dict) -> None:
    missing = [k for k in ("name", *SECTIONS) if k not in cfg]
    if missing:
        raise SystemExit(f"config lacks {missing}")
    st = cfg["start"]
    if "run" not in st:
        raise SystemExit('"start" needs "run": the pipeline run whose train/latest.pt starts the loop')
    if set(st) - {"run", "train_dir", "selfplay_data", "skip_first_selfplay"}:
        raise SystemExit(f"unknown start keys {sorted(set(st) - {'run', 'train_dir', 'selfplay_data', 'skip_first_selfplay'})}")
    if st.get("skip_first_selfplay") and not st.get("selfplay_data"):
        raise SystemExit('"start.skip_first_selfplay" needs "start.selfplay_data"')
    sp = cfg["selfplay"]
    known = {f for f in SelfplayConfig.__dataclass_fields__} | {"games", "seed"}
    if set(sp) - known:
        raise SystemExit(f"unknown selfplay keys {sorted(set(sp) - known)}")
    if "games" not in sp or "seed" not in sp:
        raise SystemExit('"selfplay" needs "games" and "seed"')
    if "net" not in cfg["train"] or "steps" not in cfg["train"]:
        raise SystemExit('"train" needs "net" and "steps"')
    if cfg["train"].get("from", "previous_candidate") not in ("previous_candidate", "best"):
        raise SystemExit('"train.from" is "previous_candidate" or "best"')
    g = cfg["gate"]
    for k in ("pairs", "visits", "minibatch", "opening_plies", "max_plies", "seed", "promote_score"):
        if k not in g:
            raise SystemExit(f'"gate" needs "{k}"')
    b = cfg.get("benchmark")
    if b:
        for k in ("every", "pairs", "visits", "minibatch", "opening_plies", "max_plies", "seed", "opponents"):
            if k not in b:
                raise SystemExit(f'"benchmark" needs "{k}"')


def promoted(score: float, cfg: dict) -> bool:
    return score >= cfg["gate"]["promote_score"]


def gen_name(g: int) -> str:
    return f"g{g:03d}"


# ---------------------------------------------------------------------------- inputs


def start_network(cfg: dict, root: Path) -> dict:
    """The start checkpoint (``<root>/<start.run>/<start.train_dir or train>/latest.pt``) and
    its exported ONNX."""
    import torch

    train = root / cfg["start"]["run"] / cfg["start"].get("train_dir", "train")
    ck_path = train / "latest.pt"
    if not ck_path.exists():
        raise PipelineError(f"start checkpoint {ck_path} missing (run the pipeline config '{cfg['start']['run']}' first)")
    ck = torch.load(ck_path, map_location="cpu", weights_only=False)
    onnx = train / f"{ck['checkpoint_id']}.onnx"
    if not onnx.exists():
        raise PipelineError(f"{onnx} missing: export it with scripts/export_onnx.py --ckpt {ck_path} --out {onnx}")
    if ck["net_config"] != _net_config(cfg["train"]["net"]):
        raise PipelineError(f"start network {ck['net_config']} differs from train.net {cfg['train']['net']}")
    return {"id": ck["checkpoint_id"], "ckpt": str(ck_path), "onnx": str(onnx), "generation": 0}


def _net_config(spec: str) -> dict:
    from dataclasses import asdict

    from alphacchess.xqnet import NetConfig

    return asdict(NetConfig.parse(spec))


def distill_dirs(cfg: dict, root: Path) -> List[Path]:
    out = []
    for name in cfg["distill_data_from"]:
        d = root / name / "data"
        m = d / "manifest.json"
        if not m.exists() or json.loads(m.read_text()).get("status") != "complete":
            raise PipelineError(f"distillation data {d} is missing or incomplete")
        out.append(d)
    return out


def imported_selfplay(cfg: dict, root: Path, start: dict) -> List[Path]:
    """``start.selfplay_data``: complete self-play directories, all played by the start network."""
    sys.path.insert(0, str(ROOT / "scripts"))
    from gen_selfplay_data import file_sha256

    want = file_sha256(start["onnx"])
    out = []
    for name in cfg["start"].get("selfplay_data", []):
        d = root / name
        m = d / "manifest.json"
        if not m.exists():
            raise PipelineError(f"imported self-play data {d} missing")
        man = json.loads(m.read_text())
        if man.get("status") != "complete":
            raise PipelineError(f"imported self-play data {d} is incomplete")
        if (man.get("network") or {}).get("weights_sha256") != want:
            raise PipelineError(f"imported self-play data {d} was not played by the start network {start['id']}")
        out.append(d)
    return out


def ensure_xq_selfplay(log: Log) -> str:
    import subprocess

    exe = ROOT / "rust" / "target" / "release" / f"xq-selfplay{EXE}"

    def onnx_enabled() -> bool:
        if not exe.is_file():
            return False
        r = subprocess.run([str(exe), "--evaluator", "onnx", "--games", "0"], capture_output=True, text=True)
        return "no ONNX support" not in r.stderr

    if onnx_enabled():
        return str(exe)
    if not shutil.which("cargo"):
        raise PipelineError("xq-selfplay with ONNX support is missing and cargo is not installed")
    log("building xq-selfplay with the onnx feature ...")
    run(["cargo", "build", "--release", "-p", "xq-selfplay", "--features", "onnx", "--manifest-path",
         str(ROOT / "rust" / "Cargo.toml")], log)
    if not onnx_enabled():
        raise PipelineError("xq-selfplay build finished but the binary has no ONNX support")
    return str(exe)


# ---------------------------------------------------------------------------- steps


def step_selfplay(cfg: dict, env: dict, g: int, best: dict, run_dir: Path, log: Log) -> Path:
    sp = dict(cfg["selfplay"])
    out = run_dir / "data" / gen_name(g)
    m = out / "manifest.json"
    if m.exists():
        man = json.loads(m.read_text())
        if man.get("status") == "complete" and man.get("games") == sp["games"]:
            log(f"{gen_name(g)} self-play: {out.name} complete, skipped")
            return out
    games, seed = sp.pop("games"), sp.pop("seed")
    cmd = [PY, str(ROOT / "scripts" / "gen_selfplay_data.py"), "--out", str(out), "--games", str(games),
           "--seed", str(seed + g), "--engine", env["xq_selfplay"], "--weights", best["onnx"],
           "--backend", env["backend"], "--trt-cache", str(run_dir / "trt_cache"), "--ort-lib", env["ort_lib"],
           "--parallel", str(env["parallel"]), "--pipeline", str(env["pipeline"]), "--progress-every", "60"]
    for k, v in sp.items():
        cmd += ["--" + k.replace("_", "-"), str(v)]
    if m.exists():
        cmd.append("--resume")
    log(f"{gen_name(g)} self-play: {games} games with {best['id']}")
    run(cmd, log)
    return out


def selfplay_dirs(run_dir: Path, g: int, imported: List[Path] = ()) -> List[Path]:
    """Training self-play data up to generation ``g``, oldest first (the replay window keeps
    the newest): imported directories, then this run's (a skipped generation has none)."""
    own = [run_dir / "data" / gen_name(i) for i in range(1, g + 1)]
    return [*imported, *(d for d in own if (d / "manifest.json").exists())]


def train_start(cfg: dict, state: dict, g: int) -> str:
    """The checkpoint candidate ``g`` is trained from."""
    if g == 1:
        return state["start"]["ckpt"]
    if cfg["train"].get("from", "previous_candidate") == "best":
        return state["generations"][g - 2]["best_after_ckpt"] if "best_after_ckpt" in state["generations"][g - 2] \
            else state["best"]["ckpt"]
    return state["generations"][g - 2]["candidate"]["ckpt"]


def step_train(cfg: dict, env: dict, g: int, init_ckpt: str, run_dir: Path, root: Path, log: Log,
               imported: List[Path] = ()) -> dict:
    t = dict(cfg["train"])
    t.pop("from", None)
    out = run_dir / "gens" / gen_name(g) / "train"
    steps = t["steps"]
    found = sorted(out.glob(f"xq_*_s{steps}.onnx"))
    if not found:
        data = [*distill_dirs(cfg, root), *selfplay_dirs(run_dir, g, imported)]
        cmd = [PY, str(ROOT / "scripts" / "train_distill.py"), "--data", *map(str, data), "--out", str(out),
               "--net", t.pop("net"), "--device", env["device"], "--init-from", init_ckpt]
        for k, v in t.items():
            cmd += ["--" + k.replace("_", "-"), str(v)]
        if (out / "latest.pt").exists():
            cmd.append("--resume")
        log(f"{gen_name(g)} train: from {Path(init_ckpt).parent.relative_to(root) if Path(init_ckpt).is_relative_to(root) else init_ckpt}")
        run(cmd, log)
        found = sorted(out.glob(f"xq_*_s{steps}.onnx"))
        if not found:
            raise PipelineError("training finished without an exported ONNX model")
    else:
        log(f"{gen_name(g)} train: {found[-1].name} exists, skipped")
    onnx = found[-1]
    return {"id": onnx.stem, "ckpt": str(out / "latest.pt"), "onnx": str(onnx), "generation": g}


def uci_options(net: dict, env: dict, minibatch: int, run_dir: Path) -> Dict[str, str]:
    return {"Evaluator": "onnx", "WeightsFile": net["onnx"], "Backend": env["backend"], "MiniBatch": str(minibatch),
            "OrtLibrary": env["ort_lib"], "TrtCacheDir": str(run_dir / "trt_cache")}


def match(out: Path, a_opts: Dict[str, str], b_engine: str, b_opts: Dict[str, str], b_go: str, m: dict,
          seed: int, env: dict, log: Log) -> dict:
    if not out.exists():
        cmd = [PY, str(ROOT / "scripts" / "match_uci.py"), "--engine-a", env["xq_uci"], "--engine-b", b_engine,
               "--a-go", f"nodes {m['visits']}", "--b-go", b_go, "--pairs", str(m["pairs"]),
               "--opening-plies", str(m["opening_plies"]), "--max-plies", str(m["max_plies"]), "--seed", str(seed),
               "--out", str(out), "--quiet", "--concurrency", str(env["concurrency"])]
        for k, v in a_opts.items():
            cmd += ["--a-option", f"{k}={v}"]
        for k, v in b_opts.items():
            cmd += ["--b-option", f"{k}={v}"]
        run(cmd, log)
    else:
        log(f"  {out.name} exists, reused")
    d = json.loads(out.read_text())
    return {"file": out.name, "games": d["games_played"], "wdl": d["a_wdl"], "score": d["a_score"],
            "elo": d.get("a_elo"), "elo_95": [d.get("a_elo_95_low"), d.get("a_elo_95_high")],
            "end_reasons": d["end_reasons"]}


def step_gate(cfg: dict, env: dict, g: int, cand: dict, best: dict, run_dir: Path, log: Log) -> dict:
    gt = cfg["gate"]
    log(f"{gen_name(g)} gate: {cand['id']} vs best {best['id']}")
    res = match(run_dir / "gens" / gen_name(g) / "gate.json", uci_options(cand, env, gt["minibatch"], run_dir),
                env["xq_uci"], uci_options(best, env, gt["minibatch"], run_dir), f"nodes {gt['visits']}", gt,
                gt["seed"] + g, env, log)
    res["promoted"] = promoted(res["score"], cfg)
    log(f"{gen_name(g)} gate: W-D-L {res['wdl']['win']}-{res['wdl']['draw']}-{res['wdl']['loss']}, score "
        f"{res['score']} -> {'promoted' if res['promoted'] else 'kept ' + best['id']}")
    return res


def last_benchmarked(state: dict) -> Optional[str]:
    for gs in reversed(state["generations"]):
        if gs.get("benchmark"):
            return gs["benchmark"][0]["network"]
    return None


def step_benchmark(cfg: dict, env: dict, g: int, best: dict, run_dir: Path, log: Log,
                   last_net: Optional[str] = None) -> Optional[list]:
    b = cfg.get("benchmark")
    if not b or not (g % b["every"] == 0 or g == cfg["generations"]):
        return None
    if b.get("skip_if_best_unchanged") and last_net == best["id"]:
        log(f"{gen_name(g)} benchmark: best {best['id']} unchanged since its last benchmark, skipped")
        return None
    if not env.get("pikafish"):
        log(f"{gen_name(g)} benchmark: no Pikafish (--pikafish / PIKAFISH_PATH), skipped")
        return None
    out = []
    for opp in b["opponents"]:
        label = opp.replace(" ", "")
        log(f"{gen_name(g)} benchmark: best {best['id']} vs Pikafish {opp}")
        r = match(run_dir / "gens" / gen_name(g) / f"bench_{label}.json", uci_options(best, env, b["minibatch"], run_dir),
                  env["pikafish"], {}, opp, b, b["seed"], env, log)
        out.append({"opponent": opp, "network": best["id"], **r})
    return out


# ---------------------------------------------------------------------------- state / report


def selfplay_summary(d: Path) -> dict:
    m = json.loads((d / "manifest.json").read_text())
    return {k: m.get(k) for k in ("games", "positions", "moves", "end_reasons", "elapsed_s_last_run")}


def train_summary(net: dict) -> dict:
    logf = Path(net["ckpt"]).parent / "train_log.jsonl"
    recs = [json.loads(l) for l in logf.read_text().splitlines() if l.strip()] if logf.exists() else []
    vals = [r for r in recs if "val_policy_kl" in r]
    keys = ("step", "val_policy_kl", "val_policy_top1", "val_value_mse", "val_distill_policy_kl")
    return {"first_val": {k: vals[0].get(k) for k in keys} if vals else None,
            "last_val": {k: vals[-1].get(k) for k in keys} if vals else None}


def write_report(cfg: dict, state: dict, run_dir: Path, log: Log) -> None:
    (run_dir / "report.json").write_text(json.dumps(state, indent=2, ensure_ascii=False))
    md = [f"# RL loop report: {cfg['name']}", "", f"config hash `{cfg['_hash']}`, start {state['start']['id']}",
          f"best network: {state['best']['id']} (generation {state['best']['generation']})", "",
          "| gen | self-play games / positions | decisive | val KL (start -> end) | gate W-D-L | score | Elo (95%) | promoted |",
          "|---|---|---|---|---|---|---|---|"]
    for gs in state["generations"]:
        sp, tr, gt = gs.get("selfplay") or {}, gs.get("train") or {}, gs.get("gate")
        er = sp.get("end_reasons") or {}
        decisive = sum(v for k, v in er.items() if k in ("no_legal_moves",)) / max(sp.get("games") or 1, 1)
        kl = ""
        if tr.get("first_val") and tr.get("last_val"):
            kl = f"{tr['first_val']['val_policy_kl']} -> {tr['last_val']['val_policy_kl']}"
        if gt:
            w = gt["wdl"]
            row = (f"{w['win']}-{w['draw']}-{w['loss']} | {gt['score']} | {gt['elo']} ({gt['elo_95'][0]}, {gt['elo_95'][1]}) | "
                   f"{'yes' if gt['promoted'] else 'no'}")
        else:
            row = " |  |  | "
        md.append(f"| {gs['generation']} | {sp.get('games')} / {sp.get('positions')} | {decisive:.0%} | {kl} | {row} |")
    bench = [(gs["generation"], b) for gs in state["generations"] for b in gs.get("benchmark") or []]
    if bench:
        md += ["", "| gen | network | vs Pikafish | games | W-D-L | score | Elo (95%) |", "|---|---|---|---|---|---|---|"]
        for g, b in bench:
            w = b["wdl"]
            md.append(f"| {g} | {b['network']} | {b['opponent']} | {b['games']} | {w['win']}-{w['draw']}-{w['loss']} | "
                      f"{b['score']} | {b['elo']} ({b['elo_95'][0]}, {b['elo_95'][1]}) |")
    md += ["", "Development matches, not a milestone benchmark (docs/benchmark_protocol.md)."]
    (run_dir / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def load_state(run_dir: Path, start: dict) -> dict:
    p = run_dir / "state.json"
    if p.exists():
        return json.loads(p.read_text())
    return {"rl_schema_version": RL_SCHEMA_VERSION, "start": start, "best": start, "generations": []}


def save_state(state: dict, run_dir: Path) -> None:
    tmp = run_dir / "state.json.tmp"
    tmp.write_text(json.dumps(state, indent=2, ensure_ascii=False))
    tmp.replace(run_dir / "state.json")


# ---------------------------------------------------------------------------- main


def run_generation(cfg: dict, env: dict, state: dict, g: int, run_dir: Path, root: Path, log: Log,
                   imported: List[Path] = ()) -> None:
    """One generation; every step reuses finished outputs, so a rerun resumes where it stopped."""
    gens = state["generations"]
    gs = next((x for x in gens if x["generation"] == g), None)
    if gs is not None and gs.get("done"):
        return
    if gs is None:
        if [x["generation"] for x in gens] != list(range(1, g)):
            raise PipelineError(f"state.json is inconsistent: generations {[x['generation'] for x in gens]} before {g}")
        # the network that plays this generation's self-play is fixed when the generation starts
        gs = {"generation": g, "selfplay_network": state["best"]}
        gens.append(gs)
        save_state(state, run_dir)
    t0 = time.time()
    best = gs["selfplay_network"]
    if g == 1 and cfg["start"].get("skip_first_selfplay"):
        log(f"{gen_name(g)} self-play: skipped, training on {len(imported)} imported directories")
        gs["selfplay"] = None
    else:
        d = step_selfplay(cfg, env, g, best, run_dir, log)
        gs["selfplay"] = selfplay_summary(d)
    save_state(state, run_dir)
    cand = step_train(cfg, env, g, train_start(cfg, state, g), run_dir, root, log, imported)
    gs["candidate"] = cand
    gs["train"] = train_summary(cand)
    save_state(state, run_dir)
    gs["gate"] = step_gate(cfg, env, g, cand, best, run_dir, log)
    if gs["gate"]["promoted"]:
        state["best"] = cand
    gs["best_after"] = state["best"]["id"]
    gs["best_after_ckpt"] = state["best"]["ckpt"]
    save_state(state, run_dir)
    gs["benchmark"] = step_benchmark(cfg, env, g, state["best"], run_dir, log, last_benchmarked(state))
    gs["elapsed_s"] = round(gs.get("elapsed_s", 0) + time.time() - t0, 1)
    gs["done"] = True
    save_state(state, run_dir)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--root", default=str(ROOT / "runs"))
    ap.add_argument("--backend", default="cuda", help="cpu | cuda | tensorrt (networks in self-play, gate, benchmark)")
    ap.add_argument("--device", default="auto", help="training device: auto | cuda | cpu")
    ap.add_argument("--ort-lib", default="")
    ap.add_argument("--xq-uci", default="")
    ap.add_argument("--pikafish", default=os.environ.get("PIKAFISH_PATH", ""))
    ap.add_argument("--parallel", type=int, default=256, help="self-play games at once (speed only)")
    ap.add_argument("--pipeline", type=int, default=2, help="self-play game groups (speed only)")
    ap.add_argument("--concurrency", type=int, default=3, help="match games at once (speed only)")
    ap.add_argument("--max-generations", type=int, default=0,
                    help="stop after this many generations in total (0 = the config's generations)")
    args = ap.parse_args()

    cfg = load_config(args.config)
    root = Path(args.root).resolve()
    run_dir = root / cfg["name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    log = Log(run_dir / "rl.log")
    cfg_copy = run_dir / "config.json"
    if cfg_copy.exists() and json.loads(cfg_copy.read_text()).get("_hash") != cfg["_hash"]:
        raise SystemExit(f"{run_dir} belongs to a different version of config '{cfg['name']}': "
                         "rename the config's name or use another --root")
    cfg_copy.write_text(json.dumps(cfg, indent=2))
    last = cfg["generations"] if args.max_generations <= 0 else min(args.max_generations, cfg["generations"])
    log(f"rl loop {cfg['name']} (config {cfg['_hash']}), generations up to {last}, output {run_dir}")
    try:
        ort_lib, _ = find_ort_lib(args.ort_lib, log)
        env = {"backend": args.backend, "device": args.device, "ort_lib": ort_lib, "parallel": args.parallel,
               "pipeline": args.pipeline, "concurrency": args.concurrency,
               "xq_uci": ensure_xq_uci(args.xq_uci, log), "xq_selfplay": ensure_xq_selfplay(log),
               "pikafish": args.pikafish if args.pikafish and os.path.isfile(args.pikafish) else ""}
        if args.pikafish and not env["pikafish"]:
            raise PipelineError(f"Pikafish not found: {args.pikafish}")
        distill_dirs(cfg, root)
        start = start_network(cfg, root)
        imported = imported_selfplay(cfg, root, start)
        state = load_state(run_dir, start)
        for g in range(1, last + 1):
            run_generation(cfg, env, state, g, run_dir, root, log, imported)
            write_report(cfg, state, run_dir, log)
    except PipelineError as e:
        log(f"STOPPED: {e}")
        log("fix the problem and run the same command again; finished work is kept")
        return 1
    except KeyboardInterrupt:
        log("interrupted; run the same command again to continue")
        return 130
    log(f"done: {last} generations, best {state['best']['id']}; report {run_dir / 'report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
