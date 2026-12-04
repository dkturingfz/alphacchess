"""Distillation data: teacher-output parsing, target derivation, and (with PIKAFISH_PATH)
the generator end to end incl. resume and reconstruction of every position from its game."""

import gzip
import json
import os
import random
import subprocess
import sys
from pathlib import Path

import pytest

from alphacchess.distill import PvLine, parse_multipv, sample_move
from alphacchess.distill_loader import DistillDataset, TargetConfig, drop_reason, policy_target, value_target
from alphacchess.versions import VERSION_METADATA

ROOT = Path(__file__).resolve().parents[1]

LINES = [
    "info depth 1 seldepth 1 multipv 1 score cp 10 wdl 50 900 50 nodes 20 nps 1 time 1 pv h2e2",
    "info depth 1 seldepth 1 multipv 2 score cp 5 wdl 40 910 50 nodes 25 nps 1 time 1 pv b0c2",
    "info depth 2 seldepth 3 multipv 1 score cp 30 wdl 100 880 20 nodes 90 nps 1 time 1 pv b0c2 h9g7",
    "info depth 2 seldepth 3 multipv 1 score cp 40 lowerbound wdl 120 870 10 nodes 95 nps 1 time 1 pv b0c2",
    "info depth 2 seldepth 3 multipv 2 score mate -3 wdl 0 0 1000 nodes 99 nps 1 time 1 pv a0a1 h9g7",
    "info depth 3 seldepth 3 multipv 3 score cp -5 upperbound nodes 120 nps 1 time 1 pv b0c2",
    "bestmove b0c2 ponder h9g7",
]


def test_parse_multipv_keeps_latest_exact_line_per_index():
    best, lines = parse_multipv(LINES)
    assert best == "b0c2"
    assert [l.move for l in lines] == ["b0c2", "a0a1"]  # index 3 repeats b0c2 -> dropped
    assert lines[0].score == 30 and lines[0].bound == "" and lines[0].wdl == (100, 880, 20)
    assert lines[1].score_type == "mate" and lines[1].score == -3 and lines[1].expected_score() == 0.0


def test_sample_move_excludes_blunders():
    lines = [
        PvLine("a", 1, 5, "cp", 50, (300, 600, 100), "", 1),
        PvLine("b", 2, 5, "cp", 40, (280, 620, 100), "", 1),
        PvLine("c", 3, 5, "cp", -300, (10, 300, 690), "", 1),
    ]
    rng = random.Random(1)
    picks = {sample_move(lines, tau=1.0, max_drop=0.15, rng=rng) for _ in range(200)}
    assert picks == {"a", "b"}


def _rec(**kw):
    rec = {
        "fen": "x", "stm": "w", "rule60": 10, "in_check": False, "window_has_repeat": False,
        "result_red": 1.0, "game_reason": "no_legal_moves",
        "multipv": [
            {"move": "m1", "action": 1, "score_type": "cp", "score": 50, "wdl": [500, 400, 100], "depth": 9},
            {"move": "m2", "action": 2, "score_type": "cp", "score": 0, "wdl": [300, 600, 100], "depth": 9},
        ],
    }
    rec.update(kw)
    return rec


def test_targets():
    pol = policy_target(_rec(), tau=0.05)  # E = 0.7 vs 0.6 -> ratio e^-2
    assert abs(sum(pol.values()) - 1) < 1e-9 and abs(pol[2] / pol[1] - 2.718281828 ** -2) < 1e-6
    v = value_target(_rec(), 0.25)  # red to move, red won
    assert v == pytest.approx((0.75 * 0.5 + 0.25, 0.75 * 0.4, 0.75 * 0.1))
    v = value_target(_rec(stm="b"), 0.25)  # same game, black to move: black lost
    assert v == pytest.approx((0.375, 0.3, 0.075 + 0.25))
    assert value_target(_rec(game_reason="max_plies"), 0.25) == pytest.approx((0.5, 0.4, 0.1))
    cfg = TargetConfig()
    assert drop_reason(_rec(), cfg) is None
    assert drop_reason(_rec(rule60=81), cfg) == "rule60"
    assert drop_reason(_rec(window_has_repeat=True), cfg) == "window_repeat"


def _gen(out, games, *extra):
    cmd = [sys.executable, str(ROOT / "scripts" / "gen_distill_data.py"), "--out", str(out), "--games", str(games),
           "--workers", "2", "--label-go", "nodes 1500", "--play-go", "nodes 500", "--max-plies", "60", *extra]
    return subprocess.run(cmd, capture_output=True, text=True)


@pytest.mark.skipif(not os.environ.get("PIKAFISH_PATH"), reason="PIKAFISH_PATH not set")
def test_generator_end_to_end_with_resume(tmp_path):
    from alphacchess.uci_match import Referee, START_FEN

    out = tmp_path / "d"
    r = _gen(out, 2, "--label-fraction", "0.7")
    assert r.returncode == 0, r.stderr
    r = _gen(out, 4, "--label-fraction", "0.7")
    assert r.returncode != 0 and "--resume" in r.stderr  # refuses a non-empty directory
    r = _gen(out, 4, "--label-fraction", "0.7", "--label-multipv", "4", "--resume")
    assert r.returncode != 0 and "same generation config" in r.stderr
    r = _gen(out, 4, "--label-fraction", "0.7", "--resume")
    assert r.returncode == 0, r.stderr

    m = json.loads((out / "manifest.json").read_text())
    assert m["status"] == "complete" and m["games"] == 4
    assert m["metadata"]["rules_version"] == "v2_pikafish_compat"
    assert m["teacher"]["engine_name"].startswith("Pikafish")

    games = {}
    for p in sorted(out.glob("games-*.jsonl.gz")):
        with gzip.open(p, "rt") as f:
            hdr = json.loads(f.readline())["_header"]
            assert hdr["distill_schema_version"] == "pikafish_distill_v1"
            for line in f:
                g = json.loads(line)
                games[g["game_id"]] = g
    assert sorted(games) == [0, 1, 2, 3]

    ds = DistillDataset(out)
    recs = list(ds.records())
    assert 0 < len(recs) < sum(len(g["moves"]) for g in games.values())  # label_fraction < 1
    for rec in recs:
        g = games[rec["game_id"]]
        ref = Referee(START_FEN)
        for mv in g["moves"][: rec["ply"]]:
            ref.play(mv)
        assert rec["fen"].split()[:2] == ref.fen().split()
        assert rec["rule60"] == ref.rule60()
        assert g["moves"][rec["ply"]] == rec["played"]
        legal = set(ref.legal_iccs())
        assert rec["bestmove"] in legal and all(l["move"] in legal for l in rec["multipv"])
        assert rec["result_red"] == g["result_red"]
    n = sum(len(b["wdl"]) for b in ds.batches(16, TargetConfig(drop_window_repeat=False, max_rule60=200)))
    assert n == len(recs)


def test_loader_drops_orphan_positions_and_tolerates_cut_shards(tmp_path):
    """After an interrupted run: positions whose game record was never written (or was written
    by another run, i.e. the game was replayed on --resume) are ignored, and a shard cut off
    mid-stream or left empty does not stop loading."""
    hdr = json.dumps({"_header": {}}) + "\n"

    def pos(gid, ply, tok):
        return json.dumps({"game_id": gid, "ply": ply, "run_token": tok}) + "\n"

    with gzip.open(tmp_path / "positions-00000.jsonl.gz", "wt") as f:  # interrupted run "a"
        f.write(hdr + pos(0, 0, "a") + pos(0, 1, "a") + pos(1, 0, "a") + pos(2, 0, "a"))
    with gzip.open(tmp_path / "games-00000.jsonl.gz", "wt") as f:  # only game 0 finished in run "a"
        f.write(hdr + json.dumps({"game_id": 0, "run_token": "a", "labelled": 2}) + "\n")
    with gzip.open(tmp_path / "positions-00001.jsonl.gz", "wt") as f:  # resume run "b" replays 1 and 2
        f.write(hdr + pos(1, 0, "b") + pos(2, 0, "b") + pos(2, 1, "b"))
    with gzip.open(tmp_path / "games-00001.jsonl.gz", "wt") as f:
        f.write(hdr + "".join(json.dumps({"game_id": g, "run_token": "b"}) + "\n" for g in (1, 2)))
    # a shard whose gzip stream was cut off (process killed) and an empty one
    blob = gzip.compress((hdr + pos(3, 0, "c") * 50).encode())
    (tmp_path / "positions-00002.jsonl.gz").write_bytes(blob[: len(blob) // 2])
    (tmp_path / "games-00002.jsonl.gz").write_bytes(b"")

    (tmp_path / "manifest.json").write_text(json.dumps({"distill_schema_version": "pikafish_distill_v1", "metadata": VERSION_METADATA}))
    recs = sorted((r["game_id"], r["ply"], r["run_token"]) for r in DistillDataset(tmp_path).records())
    assert recs == [(0, 0, "a"), (0, 1, "a"), (1, 0, "b"), (2, 0, "b"), (2, 1, "b")]


def test_generator_reader_tolerates_cut_shards(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    from gen_distill_data import read_jsonl_gz

    blob = gzip.compress(("".join(json.dumps({"game_id": i}) + "\n" for i in range(2000))).encode())
    (tmp_path / "cut.jsonl.gz").write_bytes(blob[: len(blob) // 2])
    (tmp_path / "empty.jsonl.gz").write_bytes(b"")
    got = [r["game_id"] for r in read_jsonl_gz(tmp_path / "cut.jsonl.gz")]
    assert got == list(range(len(got))) and len(got) < 2000
    assert list(read_jsonl_gz(tmp_path / "empty.jsonl.gz")) == []
