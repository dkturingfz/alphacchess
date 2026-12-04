//! Game position with history: FEN I/O, make/unmake, legal moves, rule judgement, perft.

use crate::board::*;
use crate::rules::{self, HistView, Judgement, MaterialDraw, Reason};

pub const OBS_V1_PLANES: usize = 15;
pub const OBS_V1_LEN: usize = OBS_V1_PLANES * NSQ;
pub const OBSERVATION_ENCODING_V1: &str = "v1_15planes";
pub const ACTION_ENCODING_V1: &str = "v1_8100_from_to";
pub const NUM_ACTIONS: usize = 8100;

pub const START_FEN: &str = "rnbakabnr/9/1c5c1/p1p1p1p1p/9/9/P1P1P1P1P/1C5C1/9/RNBAKABNR w";

/// Action id used by the Python side: `from * 90 + to` (`v1_8100_from_to`).
#[inline]
pub fn encode_action(from: Sq, to: Sq) -> u16 {
    from as u16 * 90 + to as u16
}
#[inline]
pub fn decode_action(a: u16) -> (Sq, Sq) {
    ((a / 90) as Sq, (a % 90) as Sq)
}

/// ICCS move string, e.g. "h2e2" (files a-i, ranks 0-9 from Red's side).
pub fn move_to_iccs(from: Sq, to: Sq) -> String {
    let f = |s: Sq| {
        let (r, c) = rc(s);
        format!("{}{}", (b'a' + c as u8) as char, 9 - r)
    };
    format!("{}{}", f(from), f(to))
}

pub fn iccs_to_move(m: &str) -> Option<(Sq, Sq)> {
    let b = m.as_bytes();
    if b.len() != 4 {
        return None;
    }
    let p = |fch: u8, rch: u8| -> Option<Sq> {
        if !(b'a'..=b'i').contains(&fch) || !(b'0'..=b'9').contains(&rch) {
            return None;
        }
        Some(sq(9 - (rch - b'0') as i8, (fch - b'a') as i8))
    };
    Some((p(b[0], b[1])?, p(b[2], b[3])?))
}

// Deterministic Zobrist keys (splitmix64), computed at compile time.
const fn splitmix(mut x: u64) -> (u64, u64) {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = x;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    (x, z ^ (z >> 31))
}
const fn make_zobrist() -> ([[u64; NSQ]; 16], u64) {
    let mut t = [[0u64; NSQ]; 16];
    let mut state = 0x5851_F42D_4C95_7F2Du64;
    let mut p = 0;
    while p < 16 {
        let mut s = 0;
        while s < NSQ {
            let (ns, v) = splitmix(state);
            state = ns;
            t[p][s] = v;
            s += 1;
        }
        p += 1;
    }
    let (_, side) = splitmix(state);
    (t, side)
}
const ZOBRIST: ([[u64; NSQ]; 16], u64) = make_zobrist();

fn compute_key(b: &Board, stm: Color) -> u64 {
    let mut k = 0u64;
    for (s, &p) in b.sq.iter().enumerate() {
        if p != EMPTY {
            k ^= ZOBRIST.0[p as usize][s];
        }
    }
    if stm == Color::Black {
        k ^= ZOBRIST.1;
    }
    k
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum RulesVersion {
    /// Checkmate / stalemate / general capture only.
    V1,
    /// V1 plus Pikafish-compatible repetition, rule 60 and insufficient material.
    V2,
}

impl RulesVersion {
    pub fn as_str(self) -> &'static str {
        match self {
            RulesVersion::V1 => "v1_python_rules",
            RulesVersion::V2 => "v2_pikafish_compat",
        }
    }
    pub fn parse(s: &str) -> Option<RulesVersion> {
        match s {
            "v1_python_rules" => Some(RulesVersion::V1),
            "v2_pikafish_compat" => Some(RulesVersion::V2),
            _ => None,
        }
    }
}

/// Everything needed to undo a move and to judge the position.
#[derive(Clone)]
pub struct StateInfo {
    pub board: Board,
    pub stm: Color,
    pub key: u64,
    pub in_check: bool,
    pub mv: Option<(Sq, Sq)>,
    pub captured: u8,
    pub rule60: u16,
    pub check10: [u16; 2],
    pub rep_window: u16,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Outcome {
    /// +1 Red wins, -1 Black wins, 0 draw.
    pub winner: i8,
    pub reason: Reason,
}

#[derive(Clone)]
pub struct Position {
    board: Board,
    stm: Color,
    rules: RulesVersion,
    states: Vec<StateInfo>,
}

impl Position {
    pub fn startpos(rules: RulesVersion) -> Position {
        Position::from_fen(START_FEN, rules).expect("start FEN")
    }

    /// Parses "<board> <side> [- - <rule60> <fullmove>]" (Pikafish/UCI style).
    pub fn from_fen(fen: &str, rules: RulesVersion) -> Result<Position, String> {
        let fields: Vec<&str> = fen.split_whitespace().collect();
        if fields.len() < 2 {
            return Err("FEN needs board and side".into());
        }
        let ranks: Vec<&str> = fields[0].split('/').collect();
        if ranks.len() != ROWS as usize {
            return Err("Invalid FEN rank count".into());
        }
        let mut board = Board::empty();
        for (r, rank) in ranks.iter().enumerate() {
            let mut c = 0usize;
            for ch in rank.chars() {
                if let Some(d) = ch.to_digit(10) {
                    c += d as usize;
                } else {
                    let p = piece_from_char(ch).ok_or_else(|| format!("bad piece {ch}"))?;
                    if c >= COLS as usize {
                        return Err("Invalid FEN row width".into());
                    }
                    board.sq[r * COLS as usize + c] = p;
                    c += 1;
                }
            }
            if c != COLS as usize {
                return Err("Invalid FEN row width".into());
            }
        }
        let side = fields[1].to_ascii_lowercase();
        let stm = if side == "w" || side == "r" {
            Color::Red
        } else {
            Color::Black
        };
        let rule60 = if fields.len() >= 5 {
            fields[4].parse::<u16>().unwrap_or(0)
        } else {
            0
        };
        if rule60 >= rules::RULE60_LIMIT_PLIES {
            return Err("FEN rule60 counter out of range".into());
        }
        let key = compute_key(&board, stm);
        let in_check = board.king_sq(stm).is_some() && board.in_check(stm);
        let st = StateInfo {
            board: board.clone(),
            stm,
            key,
            in_check,
            mv: None,
            captured: EMPTY,
            rule60,
            check10: [0, 0],
            rep_window: 0,
        };
        Ok(Position {
            board,
            stm,
            rules,
            states: vec![st],
        })
    }

    pub fn to_fen(&self) -> String {
        let mut out = String::new();
        for r in 0..ROWS {
            let mut empties = 0;
            for c in 0..COLS {
                let p = self.board.at(r, c);
                if p == EMPTY {
                    empties += 1;
                } else {
                    if empties > 0 {
                        out.push_str(&empties.to_string());
                        empties = 0;
                    }
                    out.push(piece_char(p));
                }
            }
            if empties > 0 {
                out.push_str(&empties.to_string());
            }
            if r != ROWS - 1 {
                out.push('/');
            }
        }
        out.push(' ');
        out.push(if self.stm == Color::Red { 'w' } else { 'b' });
        out
    }

    pub fn board(&self) -> &Board {
        &self.board
    }
    pub fn side_to_move(&self) -> Color {
        self.stm
    }
    pub fn rules(&self) -> RulesVersion {
        self.rules
    }
    pub fn key(&self) -> u64 {
        self.st().key
    }
    pub fn rule60(&self) -> u16 {
        self.st().rule60
    }
    pub fn in_check(&self) -> bool {
        self.st().in_check
    }
    pub fn game_ply(&self) -> usize {
        self.states.len() - 1
    }
    pub fn history(&self) -> &[StateInfo] {
        &self.states
    }
    fn st(&self) -> &StateInfo {
        self.states.last().expect("state")
    }

    pub fn legal_moves(&self) -> Vec<(Sq, Sq)> {
        let mut b = self.board.clone();
        b.legal_moves(self.stm)
    }

    pub fn legal_actions(&self) -> Vec<u16> {
        self.legal_moves()
            .into_iter()
            .map(|(f, t)| encode_action(f, t))
            .collect()
    }

    /// Plays a move assumed legal (use `is_legal` to check). Mirrors Pikafish `do_move`
    /// bookkeeping for rule60 / check10 / repetition window.
    pub fn make_move(&mut self, from: Sq, to: Sq) {
        let prev = self.st().clone();
        let piece = self.board.sq[from as usize];
        let captured = self.board.sq[to as usize];
        let mover = self.stm;
        self.board.sq[to as usize] = piece;
        self.board.sq[from as usize] = EMPTY;
        self.stm = mover.flip();
        let mut key = prev.key
            ^ ZOBRIST.1
            ^ ZOBRIST.0[piece as usize][from as usize]
            ^ ZOBRIST.0[piece as usize][to as usize];
        if captured != EMPTY {
            key ^= ZOBRIST.0[captured as usize][to as usize];
        }
        let in_check = self.board.king_sq(self.stm).is_some() && self.board.in_check(self.stm);

        let mut rule60 = prev.rule60;
        let mut check10 = prev.check10;
        let (mi, oi) = (mover as usize, mover.flip() as usize);
        let counts = if in_check {
            check10[mi] += 1;
            check10[mi] <= rules::CHECK10_LIMIT
        } else {
            true
        };
        if counts {
            if check10[oi] > rules::CHECK10_LIMIT && prev.in_check {
                check10[oi] += 1;
            } else {
                rule60 += 1;
            }
        }
        let mut rep_window = prev.rep_window + 1;
        if captured != EMPTY {
            check10 = [0, 0];
            rule60 = 0;
            rep_window = 0;
        }
        self.states.push(StateInfo {
            board: self.board.clone(),
            stm: self.stm,
            key,
            in_check,
            mv: Some((from, to)),
            captured,
            rule60,
            check10,
            rep_window,
        });
    }

    pub fn unmake_move(&mut self) {
        if self.states.len() <= 1 {
            return;
        }
        self.states.pop();
        let (board, stm) = {
            let st = self.st();
            (st.board.clone(), st.stm)
        };
        self.board = board;
        self.stm = stm;
    }

    pub fn is_legal(&self, from: Sq, to: Sq) -> bool {
        self.legal_moves().contains(&(from, to))
    }

    fn general_capture_outcome(&self) -> Option<Outcome> {
        let red = self.board.king_sq(Color::Red).is_some();
        let black = self.board.king_sq(Color::Black).is_some();
        match (red, black) {
            (true, true) => None,
            (false, false) => Some(Outcome {
                winner: 0,
                reason: Reason::BothGeneralsMissing,
            }),
            (false, true) => Some(Outcome {
                winner: -1,
                reason: Reason::RedGeneralCaptured,
            }),
            (true, false) => Some(Outcome {
                winner: 1,
                reason: Reason::BlackGeneralCaptured,
            }),
        }
    }

    /// Rule-based judgement (rules v2 only): repetition, rule 60, insufficient material.
    /// The start position (no move played yet) is never judged, as in the Python reference.
    pub fn rule_judgement(&self) -> Option<Outcome> {
        self.rule_judgement_at_ply(0)
    }

    /// Rule judgement as seen from a search `ply` plies below the search root (Pikafish
    /// `rule_judge(result, ply)`); `ply == 0` is the game-level judgement.
    pub fn rule_judgement_at_ply(&self, ply: usize) -> Option<Outcome> {
        if self.rules != RulesVersion::V2 || self.states.len() < 2 {
            return None;
        }
        let stm_sign = self.stm.sign();
        let st = self.st();
        let views: Vec<HistView> = self
            .states
            .iter()
            .map(|s| HistView {
                board: &s.board,
                stm: s.stm,
                key: s.key,
                in_check: s.in_check,
                mv: s.mv,
            })
            .collect();
        if let Some((j, reason)) =
            rules::judge_repetition_at_ply(&views, st.rep_window as usize, ply, st.rule60)
        {
            let winner = match j {
                Judgement::Draw => 0,
                Judgement::Win => stm_sign,
                Judgement::Loss => -stm_sign,
            };
            return Some(Outcome { winner, reason });
        }
        let mut b = self.board.clone();
        if st.rule60 >= rules::RULE60_LIMIT_PLIES {
            return Some(if b.has_legal_move(self.stm) {
                Outcome {
                    winner: 0,
                    reason: Reason::Rule60Draw,
                }
            } else {
                Outcome {
                    winner: -stm_sign,
                    reason: Reason::NoLegalMoves,
                }
            });
        }
        match rules::insufficient_material_level(&b) {
            MaterialDraw::None => None,
            MaterialDraw::Direct => Some(Outcome {
                winner: 0,
                reason: Reason::InsufficientMaterial,
            }),
            MaterialDraw::Mate => {
                let moves = b.legal_moves(self.stm);
                if moves.is_empty() {
                    return Some(Outcome {
                        winner: -stm_sign,
                        reason: Reason::NoLegalMoves,
                    });
                }
                for (f, t) in moves {
                    let p = b.sq[f as usize];
                    let cap = b.sq[t as usize];
                    b.sq[t as usize] = p;
                    b.sq[f as usize] = EMPTY;
                    let mate = !b.has_legal_move(self.stm.flip());
                    b.sq[f as usize] = p;
                    b.sq[t as usize] = cap;
                    if mate {
                        return None;
                    }
                }
                Some(Outcome {
                    winner: 0,
                    reason: Reason::InsufficientMaterial,
                })
            }
        }
    }

    /// Full outcome, in the Python reference order: general capture, rule judgement
    /// (v2), then no legal moves (side to move loses).
    pub fn outcome(&self) -> Option<Outcome> {
        self.outcome_at_ply(0)
    }

    /// Outcome as seen from `ply` plies below a search root (see `rule_judgement_at_ply`).
    pub fn outcome_at_ply(&self, ply: usize) -> Option<Outcome> {
        if let Some(o) = self.general_capture_outcome() {
            return Some(o);
        }
        if let Some(o) = self.rule_judgement_at_ply(ply) {
            return Some(o);
        }
        let mut b = self.board.clone();
        if !b.has_legal_move(self.stm) {
            return Some(Outcome {
                winner: -self.stm.sign(),
                reason: Reason::NoLegalMoves,
            });
        }
        None
    }

    /// Observation encoding `v1_15planes` (same layout as the Python
    /// `XiangqiState.observation_tensor()`): planes 0-6 Red K A B N R C P, planes 7-13 Black,
    /// plane 14 = 1.0 everywhere if Red is to move. `out.len()` must be 15 * 90.
    pub fn encode_v1_15planes(&self, out: &mut [f32]) {
        assert_eq!(out.len(), OBS_V1_LEN);
        out.fill(0.0);
        for (s, &p) in self.board.sq.iter().enumerate() {
            if p != EMPTY {
                let plane =
                    (kind_of(p) - 1) as usize + if color_of(p) == Color::Black { 7 } else { 0 };
                out[plane * NSQ + s] = 1.0;
            }
        }
        if self.stm == Color::Red {
            out[14 * NSQ..].fill(1.0);
        }
    }

    /// Legal-move perft (ignores rule judgements, like Pikafish `go perft`).
    pub fn perft(&mut self, depth: u32) -> u64 {
        fn rec(b: &mut Board, stm: Color, depth: u32) -> u64 {
            let moves = b.legal_moves(stm);
            if depth == 1 {
                return moves.len() as u64;
            }
            let mut n = 0;
            for (f, t) in moves {
                let p = b.sq[f as usize];
                let cap = b.sq[t as usize];
                b.sq[t as usize] = p;
                b.sq[f as usize] = EMPTY;
                n += rec(b, stm.flip(), depth - 1);
                b.sq[f as usize] = p;
                b.sq[t as usize] = cap;
            }
            n
        }
        if depth == 0 {
            return 1;
        }
        let mut b = self.board.clone();
        rec(&mut b, self.stm, depth)
    }
}
