use xq_core::{Position, RulesVersion};

// Start-position perft values, confirmed with Pikafish `go perft N`.
#[test]
fn perft_startpos_shallow() {
    let mut p = Position::startpos(RulesVersion::V2);
    assert_eq!(p.perft(1), 44);
    assert_eq!(p.perft(2), 1_920);
    assert_eq!(p.perft(3), 79_666);
}

#[test]
#[ignore = "slow in debug builds; run with --release -- --ignored"]
fn perft_startpos_deep() {
    let mut p = Position::startpos(RulesVersion::V2);
    assert_eq!(p.perft(4), 3_290_240);
}
