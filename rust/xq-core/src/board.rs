//! Board representation, attack detection and pseudo-legal move generation.
//!
//! Coordinates follow the Python reference (`alphacchess/xiangqi_game.py`): square
//! `sq = row * 9 + col`, row 0 is Black's back rank (top of the FEN), row 9 is Red's.

pub const NSQ: usize = 90;
pub const ROWS: i8 = 10;
pub const COLS: i8 = 9;

pub type Sq = u8;

#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Color {
    Red = 0,
    Black = 1,
}

impl Color {
    #[inline]
    pub fn flip(self) -> Color {
        match self {
            Color::Red => Color::Black,
            Color::Black => Color::Red,
        }
    }
    /// +1 for Red, -1 for Black (Python reference convention).
    #[inline]
    pub fn sign(self) -> i8 {
        match self {
            Color::Red => 1,
            Color::Black => -1,
        }
    }
}

/// Piece kinds. A piece byte is `kind | (8 if black)`; 0 is an empty square.
pub const KING: u8 = 1;
pub const ADVISOR: u8 = 2;
pub const BISHOP: u8 = 3;
pub const KNIGHT: u8 = 4;
pub const ROOK: u8 = 5;
pub const CANNON: u8 = 6;
pub const PAWN: u8 = 7;
pub const EMPTY: u8 = 0;
const BLACK_BIT: u8 = 8;

#[inline]
pub fn make_piece(kind: u8, c: Color) -> u8 {
    kind | if c == Color::Black { BLACK_BIT } else { 0 }
}
#[inline]
pub fn kind_of(p: u8) -> u8 {
    p & 7
}
#[inline]
pub fn color_of(p: u8) -> Color {
    if p & BLACK_BIT != 0 {
        Color::Black
    } else {
        Color::Red
    }
}
#[inline]
pub fn sq(r: i8, c: i8) -> Sq {
    (r * COLS + c) as Sq
}
#[inline]
pub fn rc(s: Sq) -> (i8, i8) {
    ((s as i8) / COLS, (s as i8) % COLS)
}
#[inline]
fn on_board(r: i8, c: i8) -> bool {
    (0..ROWS).contains(&r) && (0..COLS).contains(&c)
}
#[inline]
pub fn in_palace(c: Color, r: i8, col: i8) -> bool {
    (3..=5).contains(&col)
        && match c {
            Color::Red => (7..=9).contains(&r),
            Color::Black => (0..=2).contains(&r),
        }
}
/// Pawn of colour `c` on row `r` has crossed the river.
#[inline]
pub fn crossed_river(c: Color, r: i8) -> bool {
    match c {
        Color::Red => r <= 4,
        Color::Black => r >= 5,
    }
}
/// Row `r` lies in colour `c`'s own half.
#[inline]
pub fn own_half(c: Color, r: i8) -> bool {
    !crossed_river(c, r)
}

pub fn piece_char(p: u8) -> char {
    let ch = match kind_of(p) {
        KING => 'k',
        ADVISOR => 'a',
        BISHOP => 'b',
        KNIGHT => 'n',
        ROOK => 'r',
        CANNON => 'c',
        PAWN => 'p',
        _ => '.',
    };
    if p != EMPTY && color_of(p) == Color::Red {
        ch.to_ascii_uppercase()
    } else {
        ch
    }
}

pub fn piece_from_char(ch: char) -> Option<u8> {
    let kind = match ch.to_ascii_lowercase() {
        'k' => KING,
        'a' => ADVISOR,
        'b' | 'e' => BISHOP,
        'n' | 'h' => KNIGHT,
        'r' => ROOK,
        'c' => CANNON,
        'p' => PAWN,
        _ => return None,
    };
    Some(make_piece(
        kind,
        if ch.is_ascii_uppercase() {
            Color::Red
        } else {
            Color::Black
        },
    ))
}

const ORTHO: [(i8, i8); 4] = [(-1, 0), (1, 0), (0, -1), (0, 1)];
const DIAG: [(i8, i8); 4] = [(-1, -1), (-1, 1), (1, -1), (1, 1)];
/// (dr, dc, leg_dr, leg_dc) for a knight; the leg is adjacent to the knight.
const KNIGHT_STEPS: [(i8, i8, i8, i8); 8] = [
    (-2, -1, -1, 0),
    (-2, 1, -1, 0),
    (2, -1, 1, 0),
    (2, 1, 1, 0),
    (-1, -2, 0, -1),
    (1, -2, 0, -1),
    (-1, 2, 0, 1),
    (1, 2, 0, 1),
];

#[derive(Clone, PartialEq, Eq, Hash)]
pub struct Board {
    pub sq: [u8; NSQ],
}

impl Board {
    pub fn empty() -> Board {
        Board { sq: [EMPTY; NSQ] }
    }

    #[inline]
    pub fn at(&self, r: i8, c: i8) -> u8 {
        self.sq[sq(r, c) as usize]
    }

    pub fn king_sq(&self, c: Color) -> Option<Sq> {
        let k = make_piece(KING, c);
        // Generals live in the palace; scan it first.
        let rows: [i8; 3] = if c == Color::Red {
            [7, 8, 9]
        } else {
            [0, 1, 2]
        };
        for r in rows {
            for col in 3..=5 {
                if self.at(r, col) == k {
                    return Some(sq(r, col));
                }
            }
        }
        (0..NSQ).find(|&i| self.sq[i] == k).map(|i| i as Sq)
    }

    /// Is square `target` attacked by pieces of colour `by` (generals included only via
    /// the flying-general file rule, which is all that matters for check detection)?
    pub fn attacked_by(&self, target: Sq, by: Color) -> bool {
        let (tr, tc) = rc(target);
        // Rooks, flying general (file only), cannons.
        for (dr, dc) in ORTHO {
            let (mut r, mut c) = (tr + dr, tc + dc);
            let mut screen = false;
            while on_board(r, c) {
                let p = self.at(r, c);
                if p != EMPTY {
                    if !screen {
                        if color_of(p) == by
                            && (kind_of(p) == ROOK || (kind_of(p) == KING && dc == 0))
                        {
                            return true;
                        }
                        screen = true;
                    } else {
                        if color_of(p) == by && kind_of(p) == CANNON {
                            return true;
                        }
                        break;
                    }
                }
                r += dr;
                c += dc;
            }
        }
        // Knights: a knight at (kr, kc) reaches target if its leg is empty.
        for (dr, dc, lr, lc) in KNIGHT_STEPS {
            let (kr, kc) = (tr - dr, tc - dc);
            if !on_board(kr, kc) {
                continue;
            }
            let p = self.at(kr, kc);
            if p != EMPTY
                && color_of(p) == by
                && kind_of(p) == KNIGHT
                && self.at(kr + lr, kc + lc) == EMPTY
            {
                return true;
            }
        }
        // Pawns.
        let pawn = make_piece(PAWN, by);
        let fwd: i8 = if by == Color::Red { -1 } else { 1 };
        let (pr, pc) = (tr - fwd, tc);
        if on_board(pr, pc) && self.at(pr, pc) == pawn {
            return true;
        }
        for dc in [-1i8, 1] {
            let (pr, pc) = (tr, tc + dc);
            if on_board(pr, pc) && self.at(pr, pc) == pawn && crossed_river(by, pr) {
                return true;
            }
        }
        false
    }

    /// Colour `c`'s general is attacked (a missing general counts as in check).
    pub fn in_check(&self, c: Color) -> bool {
        match self.king_sq(c) {
            Some(k) => self.attacked_by(k, c.flip()),
            None => true,
        }
    }

    /// Pseudo-legal destinations of the piece on `from` (empty or enemy squares), in the
    /// same order as the Python reference `_pseudo_piece_moves`.
    pub fn pseudo_moves(&self, from: Sq, out: &mut Vec<Sq>) {
        let p = self.sq[from as usize];
        if p == EMPTY {
            return;
        }
        let me = color_of(p);
        let (r, c) = rc(from);
        let add = |nr: i8, nc: i8, out: &mut Vec<Sq>| {
            if on_board(nr, nc) {
                let t = self.at(nr, nc);
                if t == EMPTY || color_of(t) != me {
                    out.push(sq(nr, nc));
                }
            }
        };
        match kind_of(p) {
            KING => {
                for (dr, dc) in ORTHO {
                    if in_palace(me, r + dr, c + dc) {
                        add(r + dr, c + dc, out);
                    }
                }
                // Flying-general capture along the file.
                let step: i8 = if me == Color::Red { -1 } else { 1 };
                let mut rr = r + step;
                while (0..ROWS).contains(&rr) {
                    let t = self.at(rr, c);
                    if t != EMPTY {
                        if kind_of(t) == KING && color_of(t) != me {
                            out.push(sq(rr, c));
                        }
                        break;
                    }
                    rr += step;
                }
            }
            ADVISOR => {
                for (dr, dc) in DIAG {
                    if in_palace(me, r + dr, c + dc) {
                        add(r + dr, c + dc, out);
                    }
                }
            }
            BISHOP => {
                for (dr, dc) in DIAG {
                    let (nr, nc) = (r + 2 * dr, c + 2 * dc);
                    if !on_board(nr, nc) || self.at(r + dr, c + dc) != EMPTY {
                        continue;
                    }
                    if !own_half(me, nr) {
                        continue;
                    }
                    add(nr, nc, out);
                }
            }
            KNIGHT => {
                for (dr, dc, lr, lc) in KNIGHT_STEPS {
                    if !on_board(r + lr, c + lc) || self.at(r + lr, c + lc) != EMPTY {
                        continue;
                    }
                    add(r + dr, c + dc, out);
                }
            }
            ROOK | CANNON => {
                let cannon = kind_of(p) == CANNON;
                for (dr, dc) in ORTHO {
                    let (mut nr, mut nc) = (r + dr, c + dc);
                    let mut jumped = false;
                    while on_board(nr, nc) {
                        let t = self.at(nr, nc);
                        if !cannon {
                            if t == EMPTY {
                                out.push(sq(nr, nc));
                            } else {
                                if color_of(t) != me {
                                    out.push(sq(nr, nc));
                                }
                                break;
                            }
                        } else if !jumped {
                            if t == EMPTY {
                                out.push(sq(nr, nc));
                            } else {
                                jumped = true;
                            }
                        } else if t != EMPTY {
                            if color_of(t) != me {
                                out.push(sq(nr, nc));
                            }
                            break;
                        }
                        nr += dr;
                        nc += dc;
                    }
                }
            }
            PAWN => {
                let fwd: i8 = if me == Color::Red { -1 } else { 1 };
                add(r + fwd, c, out);
                if crossed_river(me, r) {
                    add(r, c - 1, out);
                    add(r, c + 1, out);
                }
            }
            _ => {}
        }
    }

    /// Move ``from -> to`` by the side owning ``from`` leaves that side's general safe.
    pub fn move_is_safe(&mut self, from: Sq, to: Sq) -> bool {
        let p = self.sq[from as usize];
        let cap = self.sq[to as usize];
        self.sq[to as usize] = p;
        self.sq[from as usize] = EMPTY;
        let ok = !self.in_check(color_of(p));
        self.sq[from as usize] = p;
        self.sq[to as usize] = cap;
        ok
    }

    /// Legal moves of colour `c` as (from, to), ordered like the Python reference
    /// (sorted by action id = from * 90 + to).
    pub fn legal_moves(&mut self, c: Color) -> Vec<(Sq, Sq)> {
        let mut out = Vec::with_capacity(64);
        let mut dests = Vec::with_capacity(17);
        for from in 0..NSQ as Sq {
            let p = self.sq[from as usize];
            if p == EMPTY || color_of(p) != c {
                continue;
            }
            dests.clear();
            self.pseudo_moves(from, &mut dests);
            dests.sort_unstable();
            dests.dedup();
            for &to in &dests {
                if self.move_is_safe(from, to) {
                    out.push((from, to));
                }
            }
        }
        out
    }

    pub fn has_legal_move(&mut self, c: Color) -> bool {
        let mut dests = Vec::with_capacity(17);
        for from in 0..NSQ as Sq {
            let p = self.sq[from as usize];
            if p == EMPTY || color_of(p) != c {
                continue;
            }
            dests.clear();
            self.pseudo_moves(from, &mut dests);
            for &to in &dests {
                if self.move_is_safe(from, to) {
                    return true;
                }
            }
        }
        false
    }

    pub fn count(&self, kind: u8, c: Color) -> u32 {
        let p = make_piece(kind, c);
        self.sq.iter().filter(|&&x| x == p).count() as u32
    }
}
