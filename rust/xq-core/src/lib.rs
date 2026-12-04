//! xq-core: Xiangqi rules core.
//!
//! * `board`    - board representation, attacks, pseudo-legal / legal move generation
//! * `rules`    - Pikafish-compatible game-ending rules (rules v2)
//! * `position` - game state with history, FEN, make/unmake, outcome, perft
//!
//! The Python reference implementation (`alphacchess/xiangqi_game.py`, `rules_v2.py`) is
//! the correctness oracle; see `scripts/crosscheck_rust_core.py`.

pub mod board;
pub mod position;
pub mod rules;

#[cfg(feature = "python")]
mod python;

pub use board::{Board, Color, Sq};
pub use position::{
    decode_action, encode_action, iccs_to_move, move_to_iccs, Outcome, Position, RulesVersion,
    START_FEN,
};
pub use rules::Reason;
