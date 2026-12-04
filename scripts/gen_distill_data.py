#!/usr/bin/env python3
"""Generate distillation data with Pikafish as the teacher (see docs/distill_data.md).

    python scripts/gen_distill_data.py --out data/distill/run1 --games 20000 --workers 16

Each worker owns one single-threaded Pikafish process and plays whole games; the main
process writes gzip JSONL shards:

  <out>/manifest.json            versions, generation config + hash, teacher identity, seed,
                                 counts, shard list
  <out>/positions-NNNNN.jsonl.gz labelled positions (first line: {"_header": {...}})
  <out>/games-NNNNN.jsonl.gz     full games (start FEN, moves, result) for history rebuilds

Interrupted runs continue with --resume (same config required; finished games are kept,
missing game ids are played). The engine path comes from --engine or PIKAFISH_PATH and is
not stored as dataset semantics.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import multiprocessing as mp
import os
import secrets
import signal
import zlib
import sys
import time
from dataclasses import asdict, fields
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Set

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from alphacchess.distill import DISTILL_SCHEMA_VERSION, DistillConfig, TeacherSession  # noqa: E402
from alphacchess.uci_match import START_FEN, EngineError  # noqa: E402
from alphacchess.versions import VERSION_METADATA  # noqa: E402

_session: Optional[TeacherSession] = None
_engine_args: tuple = ()


def _init_worker(engine_path: str, cfg_dict: dict, prefer_rust: bool) -> None:
    global _session, _engine_args
    # Ctrl-C is handled by the parent, which stops the pool and finalizes the manifest.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    _engine_args = (engine_path, DistillConfig(**cfg_dict), prefer_rust)
    _session = TeacherSession(*_engine_args)


def _play(task: tuple) -> dict:
    global _session
    game_id, seed = task
    try:
        g = _session.play_game(game_id, seed)
        return {"ok": True, "game": asdict(g)}
    except EngineError as e:
        try:  # restart the teacher for the next game
            _session.close()
        except Exception:
            pass
        _session = TeacherSession(*_engine_args)
        return {"ok": False, "game_id": game_id, "error": str(e)}


def game_seed(seed: int, game_id: int) -> int:
    return int(hashlib.sha256(f"{seed}:{game_id}".encode()).hexdigest()[:15], 16)


def file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


class ShardWriter:
    def __init__(self, out: Path, prefix: str, header: dict, shard_size: int, start_index: int):
        self.out, self.prefix, self.header, self.shard_size = out, prefix, header, shard_size
        self.index, self.count, self.fh, self.files = start_index, 0, None, []

    def write(self, rec: dict) -> None:
        if self.fh is None or self.count >= self.shard_size:
            self.close()
            name = f"{self.prefix}-{self.index:05d}.jsonl.gz"
            self.fh = gzip.open(self.out / name, "wt", encoding="utf-8")
            self.fh.write(json.dumps({"_header": self.header}) + "\n")
            self.files.append(name)
            self.index += 1
            self.count = 0
        self.fh.write(json.dumps(rec, separators=(",", ":")) + "\n")
        self.count += 1

    def flush(self) -> None:
        """Make everything written so far readable even if the process dies (gzip sync flush)."""
        if self.fh is not None:
            self.fh.flush()

    def close(self) -> None:
        if self.fh is not None:
            self.fh.close()
            self.fh = None


def read_jsonl_gz(path: Path) -> Iterable[dict]:
    """Records of a shard; a tail cut off by an interrupted run is ignored."""
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    return
                if "_header" not in rec:
                    yield rec
    except (EOFError, OSError, zlib.error):
        return


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, required=True, help="total games (game ids 0..games-1)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--engine", default=os.environ.get("PIKAFISH_PATH", ""))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard-size", type=int, default=100_000, help="positions per shard")
    ap.add_argument("--referee", choices=["xq_core", "python"], default="xq_core")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--overwrite", action="store_true",
                    help="delete this tool's files (manifest, positions-*, games-*) in --out first")
    for f in fields(DistillConfig):
        ap.add_argument("--" + f.name.replace("_", "-"), type=type(f.default), default=f.default)
    args = ap.parse_args()
    if not args.engine or not os.path.isfile(args.engine):
        raise SystemExit("teacher engine not found: pass --engine or set PIKAFISH_PATH")
    cfg = DistillConfig(**{f.name: getattr(args, f.name) for f in fields(DistillConfig)})
    out = Path(args.out)
    manifest_path = out / "manifest.json"

    done: Set[int] = set()
    pos_index = game_index = 0
    prev_manifest: Dict = {}
    if args.overwrite and not args.resume and out.exists():
        for p in [out / "manifest.json", *out.glob("positions-*.jsonl.gz"), *out.glob("games-*.jsonl.gz")]:
            p.unlink(missing_ok=True)
    if out.exists() and any(out.iterdir()):
        if not args.resume:
            raise SystemExit(f"{out} is not empty (use --resume to continue an interrupted run)")
        prev_manifest = json.loads(manifest_path.read_text())
        if prev_manifest["generation_config_hash"] != cfg.config_hash() or prev_manifest["seed"] != args.seed:
            raise SystemExit("--resume needs the same generation config and seed as the original run")
        for p in sorted(out.glob("games-*.jsonl.gz")):
            done.update(r["game_id"] for r in read_jsonl_gz(p))
            game_index = max(game_index, int(p.name[6:11]) + 1)
        for p in sorted(out.glob("positions-*.jsonl.gz")):
            pos_index = max(pos_index, int(p.name[10:15]) + 1)
        # positions of games whose game record was lost are ignored by the loader (game_id join)
    out.mkdir(parents=True, exist_ok=True)

    probe = TeacherSession(args.engine, cfg, args.referee == "xq_core")
    teacher = {"engine_name": probe.engine.name, "engine_binary_sha256": file_sha256(args.engine)}
    probe.close()
    header = {
        **VERSION_METADATA,
        "distill_schema_version": DISTILL_SCHEMA_VERSION,
        "generation_config_hash": cfg.config_hash(),
        "teacher": teacher,
        "seed": args.seed,
    }
    if prev_manifest and prev_manifest.get("teacher") != teacher:
        raise SystemExit(f"--resume with a different teacher: {prev_manifest.get('teacher')} vs {teacher}")
    manifest = {
        **prev_manifest,
        "metadata": dict(VERSION_METADATA),
        "distill_schema_version": DISTILL_SCHEMA_VERSION,
        "generation_config": asdict(cfg),
        "generation_config_hash": cfg.config_hash(),
        "teacher": teacher,
        "seed": args.seed,
        "games_requested": args.games,
        "start_fen": START_FEN,
        "referee": args.referee,
        "status": "running",
    }
    manifest_path.write_text(json.dumps(manifest, indent=2))

    # Positions and the game record of a game share this token; a game counts only once its
    # record is written (after its positions), so positions left by an interrupted game are
    # ignored by the loader, and the game is replayed on --resume.
    run_token = secrets.token_hex(4)
    todo = [(gid, game_seed(args.seed, gid)) for gid in range(args.games) if gid not in done]
    pw = ShardWriter(out, "positions", header, args.shard_size, pos_index)
    gw = ShardWriter(out, "games", header, 10_000, game_index)
    n_games, n_pos, errors, reasons = len(done), prev_manifest.get("positions", 0), [], dict(prev_manifest.get("end_reasons", {}))
    t0, last = time.time(), 0.0
    interrupted = False
    ctx = mp.get_context("spawn")
    try:
        with ctx.Pool(args.workers, _init_worker, (args.engine, asdict(cfg), args.referee == "xq_core")) as pool:
            for res in pool.imap_unordered(_play, todo):
                if not res["ok"]:
                    errors.append({"game_id": res["game_id"], "error": res["error"]})
                    continue
                g = res["game"]
                positions = g.pop("positions")
                for p in positions:
                    pw.write({**p, "run_token": run_token})
                pw.flush()
                gw.write({**g, "start_fen": START_FEN, "run_token": run_token, "labelled": len(positions)})
                gw.flush()
                n_pos += len(positions)
                n_games += 1
                reasons[g["reason"]] = reasons.get(g["reason"], 0) + 1
                now = time.time()
                if now - last > 30 or n_games == args.games:
                    last = now
                    rate = (n_pos - prev_manifest.get("positions", 0)) / max(now - t0, 1e-9) * 3600
                    print(f"[{now - t0:7.0f}s] games {n_games}/{args.games}  positions {n_pos}  "
                          f"{rate:,.0f} positions/h  errors {len(errors)}", file=sys.stderr, flush=True)
    except KeyboardInterrupt:
        interrupted = True
        print("interrupted: finished games are kept, rerun with --resume", file=sys.stderr, flush=True)
    finally:
        pw.close()
        gw.close()
        games_recs = [r for p in sorted(out.glob("games-*.jsonl.gz")) for r in read_jsonl_gz(p)]
        n_games = len({r["game_id"] for r in games_recs})
        n_pos = sum(r.get("labelled", 0) for r in games_recs)
        reasons = {}
        for r in games_recs:
            reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
        manifest.update(
            {
                "status": "complete" if n_games == args.games else ("interrupted" if interrupted else "partial"),
                "games": n_games,
                "positions": n_pos,
                "end_reasons": reasons,
                "errors": prev_manifest.get("errors", []) + errors,
                "position_shards": sorted(p.name for p in out.glob("positions-*.jsonl.gz")),
                "game_shards": sorted(p.name for p in out.glob("games-*.jsonl.gz")),
                "elapsed_s_last_run": round(time.time() - t0, 1),
                "workers_last_run": args.workers,
            }
        )
        manifest_path.write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in ("status", "games", "positions", "end_reasons")}, indent=2))
    return 130 if interrupted else (0 if not errors else 1)


if __name__ == "__main__":
    raise SystemExit(main())
