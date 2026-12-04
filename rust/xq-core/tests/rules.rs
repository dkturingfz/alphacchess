//! Same hand-made cycles as tests/test_rules_v2.py (outcomes confirmed against Pikafish).
use xq_core::{iccs_to_move, Position, Reason, RulesVersion};

fn play(fen: &str, moves: &str, rules: RulesVersion) -> Position {
    let mut p = Position::from_fen(fen, rules).unwrap();
    for (i, m) in moves.split_whitespace().enumerate() {
        assert!(p.outcome().is_none(), "terminal before move {i}");
        let (f, t) = iccs_to_move(m).unwrap();
        assert!(p.is_legal(f, t), "illegal {m}");
        p.make_move(f, t);
    }
    p
}

const PERPETUAL_CHECK: (&str, &str) = (
    "3k5/9/R8/9/9/9/9/9/9/5K3 w",
    "a7a9 d9d8 a9a8 d8d9 a8a9 d9d8 a9a8 d8d9 a8a9",
);
const PLAIN_REPETITION: (&str, &str) = (
    "3k5/9/9/9/R8/8r/9/9/9/5K3 w",
    "a5b5 i4h4 b5a5 h4i4 a5b5 i4h4 b5a5 h4i4",
);
const PERPETUAL_CHASE: (&str, &str) = (
    "4k4/r8/9/9/p7p/9/8C/9/9/3K5 w",
    "i3a3 a8i8 a3i3 i8a8 i3a3 a8i8 a3i3 i8a8",
);

#[test]
fn perpetual_check_loses() {
    let p = play(PERPETUAL_CHECK.0, PERPETUAL_CHECK.1, RulesVersion::V2);
    let o = p.outcome().unwrap();
    assert_eq!((o.winner, o.reason), (-1, Reason::PerpetualCheck));
}

#[test]
fn plain_repetition_draws() {
    let p = play(PLAIN_REPETITION.0, PLAIN_REPETITION.1, RulesVersion::V2);
    let o = p.outcome().unwrap();
    assert_eq!((o.winner, o.reason), (0, Reason::RepetitionDraw));
}

#[test]
fn perpetual_chase_loses() {
    let p = play(PERPETUAL_CHASE.0, PERPETUAL_CHASE.1, RulesVersion::V2);
    let o = p.outcome().unwrap();
    assert_eq!((o.winner, o.reason), (-1, Reason::PerpetualChase));
}

#[test]
fn v1_ignores_repetition() {
    let p = play(PERPETUAL_CHECK.0, PERPETUAL_CHECK.1, RulesVersion::V1);
    assert!(p.outcome().is_none());
}

#[test]
fn rule60_draw() {
    let p = play(
        "3k5/9/9/9/R8/8r/9/9/9/5K3 w - - 118 1",
        "a5a4 i4i5",
        RulesVersion::V2,
    );
    let o = p.outcome().unwrap();
    assert_eq!((o.winner, o.reason), (0, Reason::Rule60Draw));
}

#[test]
fn insufficient_material_after_last_pawn_taken() {
    let p = play("3k5/9/9/9/9/9/9/9/5p3/5K3 w", "f0f1", RulesVersion::V2);
    let o = p.outcome().unwrap();
    assert_eq!((o.winner, o.reason), (0, Reason::InsufficientMaterial));
}

#[test]
fn unmake_restores_position() {
    let mut p = Position::startpos(RulesVersion::V2);
    let fen = p.to_fen();
    let key = p.key();
    let (f, t) = iccs_to_move("h2e2").unwrap();
    p.make_move(f, t);
    assert_ne!(p.key(), key);
    p.unmake_move();
    assert_eq!((p.to_fen(), p.key()), (fen, key));
}

#[test]
fn fen_roundtrip() {
    let p = Position::startpos(RulesVersion::V2);
    assert_eq!(p.to_fen(), xq_core::START_FEN);
}
