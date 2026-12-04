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

/// In-tree (search) judgement: a 2-fold repetition is judged only when the whole cycle
/// lies below the search root (`ply > i`, Pikafish `rule_judge(result, ply)`), and a
/// non-draw 2-fold result additionally needs a clean cycle.
#[test]
fn two_fold_judged_only_inside_search_tree() {
    let mut p = Position::from_fen("3k5/9/R8/9/9/9/9/9/9/5K3 w", RulesVersion::V2).unwrap();
    for m in "a7a9 d9d8 a9a8 d8d9 a8a9 d9d8".split_whitespace() {
        let (f, t) = iccs_to_move(m).unwrap();
        p.make_move(f, t);
    }
    // Position after ply 6 == position after ply 2 (2-fold), cycle length i = 4.
    assert_eq!(
        p.rule_judgement_at_ply(0),
        None,
        "root: third occurrence needed"
    );
    for ply in 1..=4 {
        assert_eq!(
            p.rule_judgement_at_ply(ply),
            None,
            "ply {ply} <= i: cycle crosses the root"
        );
    }
    for ply in 5..=8 {
        let o = p
            .rule_judgement_at_ply(ply)
            .expect("ply > i: cycle inside the tree");
        assert_eq!(o.reason, Reason::PerpetualCheck);
        assert_eq!(o.winner, -1, "red gives the perpetual check and loses");
        assert_eq!(p.outcome_at_ply(ply), Some(o));
    }
}
