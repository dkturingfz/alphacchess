//! Pikafish-compatible game-ending rules (rules v2): perpetual check / chase, repetition
//! draws, rule 60 and insufficient material. Mirrors `alphacchess/rules_v2.py`, which in
//! turn ports Pikafish `Position::rule_judge` and friends (judgement at `ply == 0`).

use crate::board::*;
use std::collections::{HashMap, HashSet};

pub const RULE60_LIMIT_PLIES: u16 = 120;
pub const CHECK10_LIMIT: u16 = 10;

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Judgement {
    Win,
    Loss,
    Draw,
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum Reason {
    NoLegalMoves,
    RedGeneralCaptured,
    BlackGeneralCaptured,
    BothGeneralsMissing,
    PerpetualCheck,
    PerpetualChase,
    RepetitionDraw,
    Rule60Draw,
    InsufficientMaterial,
}

impl Reason {
    /// Same strings as the Python reference `terminal_reason()`.
    pub fn as_str(self) -> &'static str {
        match self {
            Reason::NoLegalMoves => "no_legal_moves",
            Reason::RedGeneralCaptured => "red_general_captured",
            Reason::BlackGeneralCaptured => "black_general_captured",
            Reason::BothGeneralsMissing => "both_generals_missing",
            Reason::PerpetualCheck => "perpetual_check",
            Reason::PerpetualChase => "perpetual_chase",
            Reason::RepetitionDraw => "repetition_draw",
            Reason::Rule60Draw => "rule60_draw",
            Reason::InsufficientMaterial => "insufficient_material",
        }
    }
}

fn knight_leg(knight: Sq, target: Sq) -> Sq {
    let (kr, kc) = rc(knight);
    let (tr, tc) = rc(target);
    let (dr, dc) = (tr - kr, tc - kc);
    if dr.abs() == 2 {
        sq(kr + dr / 2, kc)
    } else {
        sq(kr, kc + dc / 2)
    }
}

/// Pikafish `update_blockers<color>`: blockers of `color`'s general and the enemy
/// snipers pinning one of `color`'s pieces.
fn blockers_and_pinners(b: &Board, color: Color) -> (HashSet<Sq>, HashSet<Sq>) {
    let mut blockers = HashSet::new();
    let mut pinners = HashSet::new();
    let Some(ksq) = b.king_sq(color) else {
        return (blockers, pinners);
    };
    let (kr, kc) = rc(ksq);
    let mut line = Vec::new();
    let mut knights = Vec::new();
    for s in 0..NSQ as Sq {
        let p = b.sq[s as usize];
        if p == EMPTY || color_of(p) == color {
            continue;
        }
        let (r, c) = rc(s);
        let k = kind_of(p);
        if matches!(k, ROOK | CANNON | KING) && ((r == kr) != (c == kc)) {
            line.push(s);
        } else if k == KNIGHT {
            let (a, d) = ((r - kr).abs(), (c - kc).abs());
            if (a == 1 && d == 2) || (a == 2 && d == 1) {
                knights.push(s);
            }
        }
    }
    let non_cannon: HashSet<Sq> = line
        .iter()
        .chain(knights.iter())
        .copied()
        .filter(|&s| kind_of(b.sq[s as usize]) != CANNON)
        .collect();
    let occupied =
        |s: Sq, cannon: bool| b.sq[s as usize] != EMPTY && (cannon || !non_cannon.contains(&s));

    for &s in &line {
        let is_cannon = kind_of(b.sq[s as usize]) == CANNON;
        let (sr, sc) = rc(s);
        let between: Vec<Sq> = if sr == kr {
            let step = if sc > kc { 1 } else { -1 };
            let mut v = Vec::new();
            let mut c = kc + step;
            while c != sc {
                v.push(sq(kr, c));
                c += step;
            }
            v
        } else {
            let step = if sr > kr { 1 } else { -1 };
            let mut v = Vec::new();
            let mut r = kr + step;
            while r != sr {
                v.push(sq(r, kc));
                r += step;
            }
            v
        };
        let blk: Vec<Sq> = between
            .into_iter()
            .filter(|&x| occupied(x, is_cannon))
            .collect();
        if (!is_cannon && blk.len() == 1) || (is_cannon && blk.len() == 2) {
            let pins = blk.iter().any(|&x| color_of(b.sq[x as usize]) == color);
            blockers.extend(blk);
            if pins {
                pinners.insert(s);
            }
        }
    }
    for &s in &knights {
        let leg = knight_leg(s, ksq);
        if occupied(leg, false) {
            blockers.insert(leg);
            if color_of(b.sq[leg as usize]) == color {
                pinners.insert(s);
            }
        }
    }
    (blockers, pinners)
}

/// After `color` captures on `to` (from `from`), can the victim legally capture back?
fn has_recapture(b: &mut Board, color: Color, from: Sq, to: Sq) -> bool {
    let piece = b.sq[from as usize];
    let victim = b.sq[to as usize];
    b.sq[to as usize] = piece;
    b.sq[from as usize] = EMPTY;
    let mut found = false;
    let mut dests = Vec::with_capacity(17);
    'outer: for s in 0..NSQ as Sq {
        let q = b.sq[s as usize];
        if q == EMPTY || color_of(q) == color {
            continue;
        }
        dests.clear();
        b.pseudo_moves(s, &mut dests);
        if !dests.contains(&to) {
            continue;
        }
        if kind_of(q) == KING {
            let ((r, c), (tr, tc)) = (rc(s), rc(to));
            if (tr - r).abs() + (tc - c).abs() != 1 {
                continue;
            }
        }
        if b.move_is_safe(s, to) {
            found = true;
            break 'outer;
        }
    }
    b.sq[from as usize] = piece;
    b.sq[to as usize] = victim;
    found
}

/// Pikafish `Position::chased(color)`: ids of enemy pieces chased by `color`.
pub fn chased(board: &Board, color: Color, ids: &HashMap<Sq, u32>) -> HashSet<u32> {
    let mut b = board.clone();
    let (blockers, pinners) = blockers_and_pinners(&b, color);
    let mut out = HashSet::new();
    let mut dests = Vec::with_capacity(17);
    for from in 0..NSQ as Sq {
        let p = b.sq[from as usize];
        if p == EMPTY || color_of(p) != color || matches!(kind_of(p), KING | PAWN) {
            continue;
        }
        let atype = kind_of(p);
        dests.clear();
        b.pseudo_moves(from, &mut dests);
        let mut targets = Vec::new();
        for &to in &dests {
            let v = b.sq[to as usize];
            if v == EMPTY || color_of(v) == color {
                continue;
            }
            let vt = kind_of(v);
            if blockers.contains(&from) {
                if pinners.contains(&to) && vt != KING {
                    targets.push(to);
                }
            } else if !matches!(vt, KING | PAWN) || (vt == PAWN && own_half(color, rc(to).0)) {
                targets.push(to);
            }
        }
        for to in targets {
            if !b.move_is_safe(from, to) {
                continue;
            }
            let vt = kind_of(b.sq[to as usize]);
            if matches!(atype, KNIGHT | CANNON) && vt == ROOK {
                out.insert(ids[&to]);
            } else if matches!(atype, ADVISOR | BISHOP) && matches!(vt, ROOK | CANNON | KNIGHT) {
                out.insert(ids[&to]);
            } else if !has_recapture(&mut b, color, from, to) {
                if atype == vt {
                    let leg_blocked =
                        atype == KNIGHT && b.sq[knight_leg(to, from) as usize] != EMPTY;
                    if leg_blocked || !b.move_is_safe(to, from) {
                        out.insert(ids[&to]);
                    }
                } else {
                    out.insert(ids[&to]);
                }
            }
        }
    }
    out
}

/// One history entry needed by the judgement (index 0 = start position).
#[derive(Clone)]
pub struct HistView<'a> {
    pub board: &'a Board,
    pub stm: Color,
    pub key: u64,
    pub in_check: bool,
    pub mv: Option<(Sq, Sq)>,
}

/// Pikafish `detect_chases(d)` over the last `d` moves, relative to the side to move.
pub fn detect_chases(hist: &[HistView], d: usize) -> Judgement {
    let n = hist.len();
    let window = &hist[n - 1 - d..];
    if window[1..].iter().any(|e| e.in_check) {
        return Judgement::Draw;
    }
    let mut ids: HashMap<Sq, u32> = HashMap::new();
    for s in 0..NSQ as Sq {
        if window[0].board.sq[s as usize] != EMPTY {
            let id = ids.len() as u32;
            ids.insert(s, id);
        }
    }
    let mut chase: [Option<HashSet<u32>>; 2] = [None, None];
    for k in 1..=d {
        let before = &window[k - 1];
        let after = &window[k];
        let mover = before.stm;
        let (from, to) = after.mv.expect("history move");
        let mut new_ids = ids.clone();
        let id = new_ids.remove(&from).expect("piece id");
        new_ids.insert(to, id);
        let mi = mover as usize;
        if matches!(&chase[mi], Some(s) if s.is_empty()) {
            ids = new_ids;
            continue;
        }
        let pre = chased(before.board, mover, &ids);
        let post = chased(after.board, mover, &new_ids);
        ids = new_ids;
        let fresh: HashSet<u32> = post.difference(&pre).copied().collect();
        chase[mi] = Some(match chase[mi].take() {
            None => fresh,
            Some(prev) => prev.intersection(&fresh).copied().collect(),
        });
    }
    let us = window[d].stm;
    let cu = chase[us as usize].as_ref().map_or(true, |s| !s.is_empty());
    let ct = chase[us.flip() as usize]
        .as_ref()
        .map_or(true, |s| !s.is_empty());
    if cu != ct {
        if cu {
            Judgement::Loss
        } else {
            Judgement::Win
        }
    } else {
        Judgement::Draw
    }
}

/// Root-level repetition part of Pikafish `rule_judge` (third occurrence).
/// Repetition part of Pikafish `rule_judge`, at search depth `ply` (0 = root).
///
/// * At the root (`ply == 0`) a position is judged on its third occurrence.
/// * Inside a search tree (`ply > 0`) a position that repeats once *after* the root is
///   judged as well. Draws are returned at once; a perpetual-check / perpetual-chase
///   "mate" on a two-fold repetition is only returned when the cycle is clean (Pikafish's
///   "2 fold mates need further investigations" branch), otherwise the position is left
///   unjudged.
///
/// `rule60` is the current rule-60 counter. Pikafish uses a counting Bloom filter for
/// "how often does this key occur in the history before the current position"; exact
/// counts are used here (no false positives).
pub fn judge_repetition_at_ply(
    hist: &[HistView],
    rep_window: usize,
    ply: usize,
    rule60: u16,
) -> Option<(Judgement, Reason)> {
    if rep_window < 4 {
        return None;
    }
    let n = hist.len();
    let prev = |i: usize| &hist[n - 1 - i];
    let same = |a: &HistView, b: &HistView| a.key == b.key && a.stm == b.stm && a.board == b.board;
    let cur = prev(0);
    // Occurrences of each key among all positions before the current one.
    let mut filter: std::collections::HashMap<u64, usize> = std::collections::HashMap::new();
    if ply > 0 {
        for h in &hist[..n - 1] {
            *filter.entry(h.key).or_insert(0) += 1;
        }
    }
    let count = |k: u64| filter.get(&k).copied().unwrap_or(0);

    let mut cnt = 0;
    let mut check_them = cur.in_check && prev(2).in_check;
    let mut check_us = prev(1).in_check && prev(3).in_check;
    let mut i = 4;
    while i <= rep_window {
        let stp = prev(i);
        check_them = check_them && stp.in_check;
        if same(stp, cur) {
            cnt += 1;
            if cnt == 2 || ply > i {
                let (res, reason) = if !check_them && !check_us {
                    let r = detect_chases(hist, i);
                    (
                        r,
                        if r == Judgement::Draw {
                            Reason::RepetitionDraw
                        } else {
                            Reason::PerpetualChase
                        },
                    )
                } else {
                    let r = if !check_us {
                        Judgement::Win
                    } else if !check_them {
                        Judgement::Loss
                    } else {
                        Judgement::Draw
                    };
                    (
                        r,
                        if r == Judgement::Draw {
                            Reason::RepetitionDraw
                        } else {
                            Reason::PerpetualCheck
                        },
                    )
                };
                if res == Judgement::Draw || cnt == 2 {
                    return Some((res, reason));
                }
                // Two-fold "mate": only if the cycle is clean.
                if count(cur.key) <= 1 {
                    let prev1_matches = n > i + 1 && same(prev(1), prev(i + 1));
                    if rule60 < RULE60_LIMIT_PLIES && prev1_matches {
                        let mut j = 2;
                        while j < i && count(prev(j).key) <= 1 {
                            j += 1;
                        }
                        if j == i {
                            return Some((res, reason));
                        }
                    }
                    break;
                }
            }
        }
        if i < rep_window {
            check_us = check_us && prev(i + 1).in_check;
        }
        i += 2;
    }
    None
}

/// Root-level (ply 0) repetition judgement: third occurrence.
pub fn judge_repetition(hist: &[HistView], rep_window: usize) -> Option<(Judgement, Reason)> {
    judge_repetition_at_ply(hist, rep_window, 0, 0)
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum MaterialDraw {
    None,
    Direct,
    Mate,
}

/// Pikafish draw-by-insufficient-material level.
pub fn insufficient_material_level(b: &Board) -> MaterialDraw {
    let n = |k: u8, c: Color| b.count(k, c);
    if n(PAWN, Color::Red) + n(PAWN, Color::Black) > 0 {
        return MaterialDraw::None;
    }
    let majors = |c: Color| (n(ROOK, c), n(CANNON, c), n(KNIGHT, c));
    let total = |c: Color| {
        let (r, cn, k) = majors(c);
        r + cn + k
    };
    let (tr, tb) = (total(Color::Red), total(Color::Black));
    if tr + tb == 0 {
        return MaterialDraw::Direct;
    }
    if tr + tb == 1 {
        let cs = if tr == 1 { Color::Red } else { Color::Black };
        if majors(cs) == (0, 1, 0) && n(ADVISOR, cs) == 0 {
            let opp_adv = n(ADVISOR, cs.flip());
            if opp_adv == 0 {
                return MaterialDraw::Direct;
            }
            if opp_adv == 1 {
                return if n(BISHOP, cs) == 0 {
                    MaterialDraw::Direct
                } else {
                    MaterialDraw::Mate
                };
            }
            if n(BISHOP, cs) == 0 {
                return MaterialDraw::Mate;
            }
        }
    }
    if majors(Color::Red) == (0, 1, 0)
        && majors(Color::Black) == (0, 1, 0)
        && n(ADVISOR, Color::Red) + n(ADVISOR, Color::Black) == 0
    {
        return if n(BISHOP, Color::Red) + n(BISHOP, Color::Black) == 0 {
            MaterialDraw::Direct
        } else {
            MaterialDraw::Mate
        };
    }
    MaterialDraw::None
}
