"""Self-play data (scripts/gen_selfplay_data.py + rust xq-selfplay), with the CPU random
network so no GPU or Pikafish is needed:

* records follow selfplay_v1 and every move in them is legal;
* game results agree with the Python reference rules;
* a run is reproducible, does not depend on how many games share a batch, and an
  interrupted run resumed later gives exactly the same games;
* --resume refuses a different config / seed.
"""

import gzip
import json
import subprocess
import sys
from pathlib import Path

import pytest

from alphacchess.jsonl_shards import read_jsonl_gz
from alphacchess.notation import iccs_to_action
from alphacchess.selfplay_data import validate_game, validate_position
from alphacchess.uci_match import START_FEN, Referee

ROOT = Path(__file__).resolve().parents[1]
ENGINE = ROOT / "rust" / "target" / "release" / "xq-selfplay"
pytestmark = pytest.mark.skipif(not ENGINE.exists(), reason="xq-selfplay not built (cargo build --release -p xq-selfplay)")

SMALL = ["--evaluator", "random_mlp", "--hidden", "16", "--visits", "48", "--fast-visits", "12", "--full-prob", "0.5",
         "--max-plies", "160", "--temp-plies", "10", "--game-minibatch", "4", "--progress-every", "0"]


def gen(out, *extra):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "gen_selfplay_data.py"), "--out", str(out),
                           *SMALL, *map(str, extra)], capture_output=True, text=True, timeout=600)


def load(out):
    games = {g["game_id"]: g for p in sorted(Path(out).glob("games-*.jsonl.gz")) for g in read_jsonl_gz(p)}
    tokens = {(g["game_id"], g["run_token"]) for g in games.values()}
    pos = [r for p in sorted(Path(out).glob("positions-*.jsonl.gz")) for r in read_jsonl_gz(p)
           if (r["game_id"], r["run_token"]) in tokens]
    return games, pos


def strip(games, pos):
    g = {i: {k: v for k, v in r.items() if k not in ("run_token", "elapsed_s")} for i, r in games.items()}
    p = sorted(({k: v for k, v in r.items() if k != "run_token"} for r in pos), key=lambda r: (r["game_id"], r["ply"]))
    return g, p


def test_records_valid_legal_and_judged_like_python(tmp_path):
    r = gen(tmp_path / "d", "--games", 6, "--parallel", 4, "--seed", 3)
    assert r.returncode == 0, r.stderr
    m = json.loads((tmp_path / "d" / "manifest.json").read_text())
    assert m["status"] == "complete" and m["games"] == 6 and m["selfplay_schema_version"] == "selfplay_v1"
    for k in ("action_encoding_version", "observation_encoding_version", "dataset_schema_version", "rules_version"):
        assert m["metadata"][k]
    with gzip.open(tmp_path / "d" / m["position_shards"][0], "rt") as f:
        assert "_header" in json.loads(f.readline())
    games, pos = load(tmp_path / "d")
    assert len(pos) == m["positions"] > 0
    for g in games.values():
        validate_game(g)
    import xq_core

    for rec in pos:
        validate_position(rec)
        legal = set(xq_core.Position(rec["fen"]).legal_actions())
        assert len(legal) == rec["legal_count"]
        assert {c[0] for c in rec["children"]} <= legal
        assert iccs_to_action(rec["played"]) in legal
        g = games[rec["game_id"]]
        assert g["moves"][rec["ply"]] == rec["played"] and g["full"][rec["ply"]] == "1"
    # replay every game with the Python reference rules
    reasons = set()
    for g in games.values():
        ref = Referee(START_FEN, prefer_rust=False)
        for i, mv in enumerate(g["moves"]):
            assert not ref.is_terminal(), (g["game_id"], i)
            assert mv in ref.legal_iccs()
            ref.play(mv)
        if g["reason"] == "max_plies":
            assert not ref.is_terminal() and g["plies"] == 160 and g["result_red"] == 0
        else:
            assert ref.is_terminal() and ref.reason() == g["reason"]
            assert ref.red_return() == g["result_red"]
        reasons.add(g["reason"])
    assert sum(m["end_reasons"].values()) == 6


def test_reproducible_independent_of_parallel_and_resumable(tmp_path):
    a = gen(tmp_path / "a", "--games", 6, "--parallel", 6, "--seed", 9)
    b = gen(tmp_path / "b", "--games", 6, "--parallel", 1, "--seed", 9)
    assert a.returncode == 0 and b.returncode == 0, a.stderr + b.stderr
    ga, pa = strip(*load(tmp_path / "a"))
    gb, pb = strip(*load(tmp_path / "b"))
    assert ga == gb and pa == pb  # same games whatever shares the network batch
    # interrupted after 3 games, then resumed to 6
    c1 = gen(tmp_path / "c", "--games", 3, "--parallel", 2, "--seed", 9)
    assert c1.returncode == 0, c1.stderr
    c2 = gen(tmp_path / "c", "--games", 6, "--parallel", 2, "--seed", 9, "--resume")
    assert c2.returncode == 0, c2.stderr
    assert "3 games done, playing 3" in c2.stderr
    gc, pc = strip(*load(tmp_path / "c"))
    assert gc == ga and pc == pa
    m = json.loads((tmp_path / "c" / "manifest.json").read_text())
    assert m["status"] == "complete" and m["games"] == 6
    # a different seed gives different games
    d = gen(tmp_path / "d", "--games", 2, "--parallel", 2, "--seed", 10)
    gd, _ = strip(*load(tmp_path / "d"))
    assert gd[0]["moves"] != ga[0]["moves"]


def test_resume_refuses_other_config_and_seed(tmp_path):
    assert gen(tmp_path / "e", "--games", 1, "--seed", 1).returncode == 0
    r = gen(tmp_path / "e", "--games", 2, "--seed", 2, "--resume")
    assert r.returncode != 0 and "same generation config and seed" in r.stderr
    r = gen(tmp_path / "e", "--games", 2, "--seed", 1, "--resume", "--visits", 50)
    assert r.returncode != 0 and "same generation config and seed" in r.stderr
    r = gen(tmp_path / "e", "--games", 2, "--seed", 1)
    assert r.returncode != 0 and "not empty" in r.stderr
