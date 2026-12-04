"""Rules v2 (Pikafish-compatible game-ending rules).

Expected outcomes of the hand-made cycles were confirmed against Pikafish
(scripts/crosscheck_rules_vs_pikafish.py); the optional engine test at the bottom re-runs
a small differential check when PIKAFISH_PATH is set.
"""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from alphacchess.notation import iccs_to_action
from alphacchess.rules_v2 import RULES_V1, RULES_V2, insufficient_material_level
from alphacchess.xiangqi_game import XiangqiGame, XiangqiState

ROOT = Path(__file__).resolve().parents[1]

PERPETUAL_CHECK = ("3k5/9/R8/9/9/9/9/9/9/5K3 w", "a7a9 d9d8 a9a8 d8d9 a8a9 d9d8 a9a8 d8d9 a8a9")
PLAIN_REPETITION = ("3k5/9/9/9/R8/8r/9/9/9/5K3 w", "a5b5 i4h4 b5a5 h4i4 a5b5 i4h4 b5a5 h4i4")
PERPETUAL_CHASE = ("4k4/r8/9/9/p7p/9/8C/9/9/3K5 w", "i3a3 a8i8 a3i3 i8a8 i3a3 a8i8 a3i3 i8a8")


def play(fen, moves, rules_version=RULES_V2):
    st = XiangqiState.from_fen(fen, rules_version=rules_version)
    for i, mv in enumerate(moves.split()):
        assert not st.is_terminal(), f"terminal before move {i}: {st.terminal_reason()}"
        st.apply_action(iccs_to_action(mv))
    return st


def test_default_rules_version_is_v2_and_reported_in_metadata():
    st = XiangqiGame().new_initial_state()
    assert st.rules_version == RULES_V2
    assert st.version_metadata()["rules_version"] == RULES_V2
    assert XiangqiGame(rules_version=RULES_V1).new_initial_state().version_metadata()["rules_version"] == RULES_V1
    with pytest.raises(ValueError):
        XiangqiGame(rules_version="bogus")


def test_perpetual_check_loses_for_checking_side():
    st = play(*PERPETUAL_CHECK)
    assert st.is_terminal()
    assert st.terminal_reason() == "perpetual_check"
    assert st.returns() == [-1.0, 1.0]  # red gave every check -> red loses


def test_third_occurrence_needed():
    fen, moves = PERPETUAL_CHECK
    st = play(fen, " ".join(moves.split()[:-1]))
    assert not st.is_terminal()  # second occurrence only


def test_plain_repetition_is_draw():
    st = play(*PLAIN_REPETITION)
    assert st.is_terminal()
    assert st.terminal_reason() == "repetition_draw"
    assert st.returns() == [0.0, 0.0]


def test_perpetual_chase_loses_for_chasing_side():
    st = play(*PERPETUAL_CHASE)
    assert st.is_terminal()
    assert st.terminal_reason() == "perpetual_chase"
    assert st.returns() == [-1.0, 1.0]  # red cannon chased the black rook every move


def test_v1_rules_ignore_repetition():
    st = play(*PERPETUAL_CHECK, rules_version=RULES_V1)
    assert not st.is_terminal()


def test_rule60_draw_after_120_quiet_plies():
    st = XiangqiState.from_fen("3k5/9/9/9/R8/8r/9/9/9/5K3 w - - 118 1")
    assert st.rule60 == 118
    st.apply_action(iccs_to_action("a5a4"))
    assert not st.is_terminal()
    st.apply_action(iccs_to_action("i4i5"))
    assert st.is_terminal()
    assert st.terminal_reason() == "rule60_draw"
    assert st.returns() == [0.0, 0.0]


def test_capture_resets_rule60_and_repetition_window():
    st = XiangqiState.from_fen("3k5/9/9/9/R7r/9/9/9/9/5K3 w - - 100 1")
    st.apply_action(iccs_to_action("a5i5"))  # rook takes rook
    assert st.rule60 == 0
    assert st._rep_window == 0


def test_clone_keeps_history_and_counters():
    fen, moves = PERPETUAL_CHECK
    st = play(fen, " ".join(moves.split()[:-1]))
    cl = st.clone()
    assert cl._history == st._history and cl.rule60 == st.rule60 and cl.rules_version == st.rules_version
    cl.apply_action(iccs_to_action("a8a9"))
    assert cl.is_terminal() and not st.is_terminal()


def test_insufficient_material_levels():
    assert insufficient_material_level(XiangqiState.from_fen("3k5/9/9/9/9/9/9/9/9/5K3 w").board) == "direct"
    # lone cannon vs bare king -> direct draw
    assert insufficient_material_level(XiangqiState.from_fen("3k5/9/9/9/9/9/9/9/4C4/5K3 w").board) == "direct"
    # a rook is never insufficient
    assert insufficient_material_level(XiangqiState.from_fen("3k5/9/9/9/9/9/9/9/4R4/5K3 w").board) == "none"
    # any pawn on board -> not insufficient
    assert insufficient_material_level(XiangqiState.from_fen("3k5/9/9/9/9/4P4/9/9/9/5K3 w").board) == "none"


def test_capturing_last_pawn_ends_game_by_insufficient_material():
    st = XiangqiState.from_fen("3k5/9/9/9/9/9/9/9/5p3/5K3 w")
    st.apply_action(iccs_to_action("f0f1"))  # general takes the checking pawn -> bare generals
    assert st.is_terminal()
    assert st.terminal_reason() == "insufficient_material"
    assert st.returns() == [0.0, 0.0]


@pytest.mark.skipif(not os.environ.get("PIKAFISH_PATH"), reason="PIKAFISH_PATH not set")
def test_crosscheck_against_pikafish_small():
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "crosscheck_rules_vs_pikafish.py"),
         "--positions", "20", "--perft2-every", "10", "--cycles", "10", "--seed", "7"],
        capture_output=True, text=True, timeout=900,
    )
    assert proc.returncode == 0, proc.stdout[-3000:] + proc.stderr[-3000:]
