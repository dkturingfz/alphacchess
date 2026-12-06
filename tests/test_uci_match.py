"""UCI match tool: plumbing, referee and loss on illegal moves.

Engine games need the xq-uci binary (cd rust && cargo build --release -p xq-uci); the
Pikafish match runs only when PIKAFISH_PATH is set.
"""

import os
import sys
import textwrap
from pathlib import Path

import pytest

from alphacchess.uci_match import UciEngine, elo_from_score, play_game, random_opening
import random

ROOT = Path(__file__).resolve().parents[1]
XQ_UCI = ROOT / "rust" / "target" / "release" / "xq-uci"
needs_xq_uci = pytest.mark.skipif(not XQ_UCI.exists(), reason="xq-uci not built")


def test_elo_from_score():
    assert elo_from_score(0.5, 100)["elo"] == 0.0
    assert elo_from_score(0.0, 10)["elo"] is None
    e = elo_from_score(0.75, 200)
    assert 180 < e["elo"] < 200 and e["elo_95_low"] < e["elo"] < e["elo_95_high"]


@pytest.fixture
def bad_engine(tmp_path):
    """A UCI engine that always answers an illegal move."""
    p = tmp_path / "bad_engine.py"
    p.write_text(textwrap.dedent("""
        import sys
        for line in sys.stdin:
            c = line.split()
            if not c: continue
            if c[0] == "uci": print("id name bad"); print("uciok", flush=True)
            elif c[0] == "isready": print("readyok", flush=True)
            elif c[0] == "go": print("bestmove a0a5", flush=True)
            elif c[0] == "quit": break
    """))
    return f"{sys.executable} {p}"


@needs_xq_uci
def test_illegal_move_loses(bad_engine):
    good = UciEngine(str(XQ_UCI))
    bad = UciEngine(bad_engine)
    try:
        g = play_game(good, bad, "nodes 20", "nodes 20", [], max_plies=50)
        assert g.result == "1-0" and g.reason.startswith("illegal_move a0a5")
        g = play_game(bad, good, "nodes 20", "nodes 20", [], max_plies=50)
        assert g.result == "0-1" and g.reason.startswith("illegal_move")
    finally:
        good.close()
        bad.close()


@needs_xq_uci
@pytest.mark.parametrize("referee_rust", [True, False])
def test_xq_uci_self_play_game(referee_rust):
    a = UciEngine(str(XQ_UCI), {"Seed": "1"})
    b = UciEngine(str(XQ_UCI), {"Evaluator": "uniform"})
    try:
        opening = random_opening(random.Random(3), 2, referee_rust)
        g = play_game(a, b, "nodes 30", "nodes 30", opening, max_plies=60, prefer_rust=referee_rust)
        assert g.moves[:2] == opening
        assert g.result in ("1-0", "0-1", "1/2-1/2")
        assert g.reason == "max_plies" or len(g.moves) < 60
    finally:
        a.close()
        b.close()


@needs_xq_uci
@pytest.mark.skipif(not os.environ.get("PIKAFISH_PATH"), reason="PIKAFISH_PATH not set")
def test_game_vs_pikafish_ends_with_agreed_verdict():
    from alphacchess.uci_match import START_FEN

    a = UciEngine(str(XQ_UCI))
    pf = UciEngine(os.environ["PIKAFISH_PATH"])
    try:
        g = play_game(a, pf, "nodes 50", "depth 1", [], max_plies=300)
        assert g.result in ("1-0", "0-1", "1/2-1/2")
        if g.reason == "no_legal_moves":  # Pikafish must see no move either
            assert pf.best_move(START_FEN, g.moves, "depth 1")[0] == "(none)"
    finally:
        a.close()
        pf.close()


@pytest.fixture
def hanging_engine(tmp_path):
    """A UCI engine that never answers `go` (like a search thread that died silently)."""
    p = tmp_path / "hanging_engine.py"
    p.write_text(textwrap.dedent("""
        import sys
        for line in sys.stdin:
            c = line.split()
            if not c: continue
            if c[0] == "uci": print("id name hang"); print("uciok", flush=True)
            elif c[0] == "isready": print("readyok", flush=True)
            elif c[0] == "quit": break
    """))
    return f"{sys.executable} {p}"


@needs_xq_uci
def test_hanging_engine_times_out_loses_and_restarts(hanging_engine):
    good = UciEngine(str(XQ_UCI))
    hang = UciEngine(hanging_engine, timeout=1.0)
    try:
        g = play_game(good, hang, "nodes 20", "nodes 20", [], max_plies=50)
        assert g.result == "1-0" and g.reason.startswith("engine_error") and "no output for 1 s" in g.reason
        assert not hang.alive()  # killed, not left hanging
        hang.restart()
        assert hang.alive() and hang.name == "hang"
        g = play_game(hang, good, "nodes 20", "nodes 20", [], max_plies=50)
        assert g.result == "0-1" and g.reason.startswith("engine_error")
    finally:
        good.close()
        hang.close()


@needs_xq_uci
def test_match_concurrency_keeps_schedule_and_report(tmp_path):
    """--concurrency N: same openings/colours in the same order, every game reported once."""
    import json
    import subprocess

    def match(c):
        out = tmp_path / f"c{c}.json"
        r = subprocess.run([sys.executable, str(ROOT / "scripts" / "match_uci.py"), "--engine-a", str(XQ_UCI),
                            "--engine-b", str(XQ_UCI), "--b-option", "Evaluator=uniform", "--a-go", "nodes 30",
                            "--b-go", "nodes 30", "--pairs", "3", "--opening-plies", "3", "--max-plies", "40",
                            "--seed", "5", "--concurrency", str(c), "--out", str(out), "--quiet"],
                           capture_output=True, text=True, timeout=600)
        assert r.returncode == 0, r.stderr
        return json.loads(out.read_text())

    one, three = match(1), match(3)
    assert three["concurrency"] == 3 and one["concurrency"] == 1
    sched = lambda d: [(g["pair"], g["a_is_red"], g["opening"]) for g in d["games"]]
    assert sched(one) == sched(three) and len(sched(one)) == 6
    assert [g["pair"] for g in one["games"]] == [0, 0, 1, 1, 2, 2]
    assert sum(three["a_wdl"].values()) == three["games_played"] == 6
    # node-limited searches are deterministic: the games themselves match
    assert [g["moves"] for g in one["games"]] == [g["moves"] for g in three["games"]]
