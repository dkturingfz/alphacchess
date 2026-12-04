"""Rust core (xq_core) agrees with the Python reference rules.

Skipped when the extension is not built (`make rust-python`). The large differential
run lives in scripts/crosscheck_rust_core.py.
"""

import random

import pytest

xq_core = pytest.importorskip("xq_core")

from alphacchess.notation import iccs_to_action
from alphacchess.xiangqi_game import INITIAL_FEN, XiangqiState

CASES = {
    "perpetual_check": ("3k5/9/R8/9/9/9/9/9/9/5K3 w", "a7a9 d9d8 a9a8 d8d9 a8a9 d9d8 a9a8 d8d9 a8a9"),
    "repetition_draw": ("3k5/9/9/9/R8/8r/9/9/9/5K3 w", "a5b5 i4h4 b5a5 h4i4 a5b5 i4h4 b5a5 h4i4"),
    "perpetual_chase": ("4k4/r8/9/9/p7p/9/8C/9/9/3K5 w", "i3a3 a8i8 a3i3 i8a8 i3a3 a8i8 a3i3 i8a8"),
}


def test_start_position_and_perft():
    p = xq_core.Position()
    assert p.to_fen() == INITIAL_FEN
    assert p.rules_version == "v2_pikafish_compat"
    assert p.legal_actions() == XiangqiState.from_fen(INITIAL_FEN).legal_actions()
    assert p.perft(3) == 79_666


@pytest.mark.parametrize("name", sorted(CASES))
def test_rule_cases_match_python(name):
    fen, moves = CASES[name]
    py = XiangqiState.from_fen(fen)
    rs = xq_core.Position(fen)
    for mv in moves.split():
        a = iccs_to_action(mv)
        py.apply_action(a)
        rs.apply_action(a)
    assert rs.is_terminal() and py.is_terminal()
    assert rs.terminal_reason() == py.terminal_reason() == name
    assert rs.returns() == py.returns()


def test_random_playouts_lockstep():
    rng = random.Random(11)
    for _ in range(3):
        py = XiangqiState.from_fen(INITIAL_FEN)
        rs = xq_core.Position(INITIAL_FEN)
        for _ in range(120):
            legal = py.legal_actions()
            assert rs.legal_actions() == legal
            assert rs.is_terminal() == py.is_terminal()
            if py.is_terminal():
                break
            a = rng.choice(legal)
            py.apply_action(a)
            rs.apply_action(a)
            assert rs.to_fen() == py.to_fen()
            assert rs.rule60 == py.rule60


def test_illegal_action_and_bad_rules_version_rejected():
    p = xq_core.Position()
    with pytest.raises(ValueError):
        p.apply_action(0)
    with pytest.raises(ValueError):
        xq_core.Position(rules_version="bogus")


def test_undo_restores_state():
    p = xq_core.Position()
    p.apply_action(iccs_to_action("h2e2"))
    p.undo()
    assert p.to_fen() == INITIAL_FEN and p.game_ply() == 0


def test_observation_tensor_matches_python_reference():
    """v1_15planes encoding (fed to the network by the Rust search) equals the reference."""
    rng = random.Random(5)
    for _ in range(20):
        st = XiangqiState.from_fen(INITIAL_FEN)
        rs = xq_core.Position(INITIAL_FEN)
        for _ in range(rng.randint(0, 60)):
            if st.is_terminal():
                break
            a = rng.choice(st.legal_actions())
            st.apply_action(a)
            rs.apply_action(a)
        assert rs.observation_tensor() == st.observation_tensor()
