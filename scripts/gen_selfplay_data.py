#!/usr/bin/env python3
"""Generate self-play data with the Rust generator xq-selfplay (docs/selfplay_data.md).

    python scripts/gen_selfplay_data.py --out data/selfplay/run1 --games 1000 \\
        --weights runs/distill_v4_pooled_20x256/train/xq_20x256_<id>_s300000.onnx --backend tensorrt

(--backend tensorrt runs FP16 and is ~3.5x faster than cuda FP32; it needs the TensorRT 10
libraries on LD_LIBRARY_PATH. The first run per network / batch size builds an engine.)

One xq-selfplay process plays --parallel games at once with batched network evaluation and
streams finished games; this script writes gzip JSONL shards:

  <out>/manifest.json             versions, generation config + hash, network identity, seed,
                                  counts, shard list
  <out>/positions-NNNNN.jsonl.gz  recorded positions (full searches); first line {"_header": ...}
  <out>/games-NNNNN.jsonl.gz      full games (moves, full/fast flags, result)

Interrupted runs continue with --resume: same config, seed and network required; finished
games are kept, missing game ids are played. Game i always gets the same per-game seed, so
a resumed run produces the same games as an uninterrupted one (bit-exact with the CPU /
random evaluators; on a GPU only up to floating-point differences between batches).
Engine, network and ONNX Runtime paths are machine-specific and are not dataset semantics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
from dataclasses import asdict, fields
from pathlib import Path
from typing import Dict, Set

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alphacchess.jsonl_shards import ShardWriter, read_jsonl_gz  # noqa: E402
from alphacchess.selfplay_data import SELFPLAY_SCHEMA_VERSION, SelfplayConfig  # noqa: E402
from alphacchess.versions import VERSION_METADATA  # noqa: E402

DEFAULT_ENGINE = ROOT / "rust" / "target" / "release" / "xq-selfplay"


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def network_identity(args) -> Dict[str, object]:
    if args.evaluator == "onnx":
        if not args.weights or not os.path.isfile(args.weights):
            raise SystemExit(f"network not found: --weights {args.weights!r}")
        return {"evaluator": "onnx", "weights_sha256": file_sha256(args.weights),
                "weights_name": Path(args.weights).name}
    if args.evaluator == "random_mlp":
        return {"evaluator": "random_mlp", "hidden": args.hidden}
    return {"evaluator": args.evaluator}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, required=True, help="total games (game ids 0..games-1)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--engine", default=str(DEFAULT_ENGINE), help="xq-selfplay binary")
    ap.add_argument("--evaluator", choices=["onnx", "random_mlp", "uniform"], default="onnx")
    ap.add_argument("--weights", default="", help="ONNX network (--evaluator onnx)")
    ap.add_argument("--hidden", type=int, default=32, help="random_mlp hidden size (tests)")
    ap.add_argument("--backend", default="cuda",
                    help="cpu | cuda | tensorrt | tensorrt-fp32 (tensorrt = FP16, fastest; needs TensorRT 10 libraries)")
    ap.add_argument("--trt-cache", default="", help="TensorRT engine cache directory (engine default: trt_cache)")
    ap.add_argument("--ort-lib", default=os.environ.get("ORT_DYLIB_PATH", ""))
    ap.add_argument("--parallel", type=int, default=128, help="games played at once")
    ap.add_argument("--pipeline", type=int, default=2,
                    help="game groups: the network evaluates one group while the search works on the others")
    ap.add_argument("--nn-batch", type=int, default=0,
                    help="network batch (0 = engine default: one group's batch, parallel / pipeline * game_minibatch)")
    ap.add_argument("--shard-size", type=int, default=100_000, help="positions per shard")
    ap.add_argument("--progress-every", type=float, default=30.0, help="seconds between progress lines")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true",
                    help="delete this tool's files (manifest, positions-*, games-*) in --out first")
    for f in fields(SelfplayConfig):
        ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    args = ap.parse_args()
    if not os.path.isfile(args.engine):
        raise SystemExit(f"xq-selfplay not found at {args.engine}: "
                         "cd rust && cargo build --release -p xq-selfplay --features onnx")
    cfg = SelfplayConfig(**{f.name: getattr(args, f.name) for f in fields(SelfplayConfig)})
    network = network_identity(args)
    out = Path(args.out)
    manifest_path = out / "manifest.json"

    done: Set[int] = set()
    pos_index = game_index = 0
    prev: Dict = {}
    if args.overwrite and not args.resume and out.exists():
        for p in [manifest_path, *out.glob("positions-*.jsonl.gz"), *out.glob("games-*.jsonl.gz")]:
            p.unlink(missing_ok=True)
    if out.exists() and any(out.iterdir()):
        if not args.resume:
            raise SystemExit(f"{out} is not empty (use --resume to continue an interrupted run)")
        prev = json.loads(manifest_path.read_text())
        if prev["generation_config_hash"] != cfg.config_hash() or prev["seed"] != args.seed:
            raise SystemExit("--resume needs the same generation config and seed as the original run")
        if prev["network"] != network:
            raise SystemExit(f"--resume with a different network: {prev['network']} vs {network}")
        for p in sorted(out.glob("games-*.jsonl.gz")):
            done.update(r["game_id"] for r in read_jsonl_gz(p))
            game_index = max(game_index, int(p.name[6:11]) + 1)
        for p in sorted(out.glob("positions-*.jsonl.gz")):
            pos_index = max(pos_index, int(p.name[10:15]) + 1)
    out.mkdir(parents=True, exist_ok=True)

    header = {**VERSION_METADATA, "selfplay_schema_version": SELFPLAY_SCHEMA_VERSION,
              "generation_config_hash": cfg.config_hash(), "network": network, "seed": args.seed}
    manifest = {
        **prev,
        "metadata": dict(VERSION_METADATA),
        "selfplay_schema_version": SELFPLAY_SCHEMA_VERSION,
        "generation_config": asdict(cfg),
        "generation_config_hash": cfg.config_hash(),
        "network": network,
        "seed": args.seed,
        "games_requested": args.games,
        "start_fen": "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w - - 0 1",
        "status": "running",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))

    todo = [gid for gid in range(args.games) if gid not in done]
    # Positions and the game record of a game share this token; a game counts once its record
    # is written (after its positions), so positions of a game cut off by a crash are ignored
    # by the loader and the game is replayed on --resume.
    run_token = secrets.token_hex(4)
    pw = ShardWriter(out, "positions", header, args.shard_size, pos_index)
    gw = ShardWriter(out, "games", header, 10_000, game_index)
    t0 = time.time()
    interrupted, failed = False, ""
    engine_info: Dict = {}
    proc = None
    ids_file = None
    try:
        if todo:
            ids_file = tempfile.NamedTemporaryFile("w", suffix=".ids", delete=False)
            ids_file.write("\n".join(map(str, todo)) + "\n")
            ids_file.close()
            cmd = [args.engine, "--evaluator", args.evaluator, "--seed", str(args.seed),
                   "--ids-file", ids_file.name, "--parallel", str(args.parallel), "--pipeline", str(args.pipeline),
                   "--progress-every", str(args.progress_every), *cfg.engine_args()]
            if args.nn_batch > 0:
                cmd += ["--nn-batch", str(args.nn_batch)]
            if args.evaluator == "onnx":
                cmd += ["--weights", args.weights, "--backend", args.backend]
                if args.trt_cache:
                    cmd += ["--trt-cache", args.trt_cache]
                if args.ort_lib:
                    cmd += ["--ort-lib", args.ort_lib]
            elif args.evaluator == "random_mlp":
                cmd += ["--hidden", str(args.hidden)]
            print(f"{len(done)} games done, playing {len(todo)}", file=sys.stderr, flush=True)
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True, bufsize=1)
            assert proc.stdout is not None
            for line in proc.stdout:
                msg = json.loads(line)
                if "_engine" in msg:
                    engine_info = msg["_engine"]
                    if engine_info.get("selfplay_schema_version") != SELFPLAY_SCHEMA_VERSION:
                        raise SystemExit(f"engine writes {engine_info.get('selfplay_schema_version')}, "
                                         f"expected {SELFPLAY_SCHEMA_VERSION}")
                    for k in ("action_encoding_version", "observation_encoding_version", "rules_version"):
                        if engine_info.get(k) != VERSION_METADATA[k]:
                            raise SystemExit(f"engine {k}={engine_info.get(k)}, expected {VERSION_METADATA[k]}")
                    continue
                g, positions = msg["game"], msg["positions"]
                for p in positions:
                    pw.write({**p, "run_token": run_token})
                pw.flush()
                gw.write({**g, "run_token": run_token})
                gw.flush()
            rc = proc.wait()
            if rc != 0:
                failed = f"xq-selfplay exited with code {rc}"
    except KeyboardInterrupt:
        interrupted = True
        print("interrupted: finished games are kept, rerun with --resume", file=sys.stderr, flush=True)
    finally:
        if proc is not None and proc.poll() is None:
            proc.kill()
            proc.wait()
        if ids_file is not None:
            os.unlink(ids_file.name)
        pw.close()
        gw.close()
        games = {}
        for p in sorted(out.glob("games-*.jsonl.gz")):
            for r in read_jsonl_gz(p):
                games[r["game_id"]] = r
        reasons: Dict[str, int] = {}
        for r in games.values():
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
        n_games = len(games)
        status = "complete" if n_games == args.games else (
            "interrupted" if interrupted else "failed" if failed else "partial")
        manifest.update({
            "status": status,
            "games": n_games,
            "positions": sum(r["positions"] for r in games.values()),
            "moves": sum(r["plies"] for r in games.values()),
            "nn_evals": sum(r["nn_evals"] for r in games.values()),
            "end_reasons": reasons,
            "engine": engine_info or prev.get("engine", {}),
            "position_shards": sorted(p.name for p in out.glob("positions-*.jsonl.gz")),
            "game_shards": sorted(p.name for p in out.glob("games-*.jsonl.gz")),
            "elapsed_s_last_run": round(time.time() - t0, 1),
            "parallel_last_run": args.parallel,
        })
        if failed:
            manifest["error_last_run"] = failed
        manifest_path.write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in ("status", "games", "positions", "end_reasons")}, indent=2))
    if failed:
        print(failed, file=sys.stderr)
        return 1
    return 130 if interrupted else 0


if __name__ == "__main__":
    raise SystemExit(main())
