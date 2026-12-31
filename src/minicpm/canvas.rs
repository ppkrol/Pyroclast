// How MiniCPM-o looks at a picture: once as a whole, and if it is larger than 448 x 448 also in up to 9 tiles, each about as large. Overview and tiles
// lie on one canvas: a token stands at its row and column there, the overview stretched over all of it. In the text they are
//   <image>overview</image><slice>tile</slice><slice>tile</slice> line end <slice>..
// and all of it, marks included, takes one moment of the chat's time. After the authors' processing_minicpmo.py and mrope_canvas.py.
use crate::tok::mini::*;

const SIDE: f64 = 448.0; // pixels of a tile's side, if it is a square
const CELL: usize = 56; // of a token: 4 x 4 patches
const MOST: usize = 9; // tiles

/// Where a picture is cut, in pixels: the overview, tiles across and down (0: none), and the enlarged picture they are cut from.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Cut { pub overview: (usize, usize), pub grid: (usize, usize), pub fine: (usize, usize) }
fn near(x: f64, step: usize) -> usize { ((x / step as f64).round_ties_even() as usize * step).max(step) }
/// The same shape with the pixels of a tile, in whole tokens.
fn like(w: f64, h: f64) -> (usize, usize) {
    let r = w / h;
    let high = (SIDE / r.sqrt()).trunc();
    (near((high * r).trunc(), CELL), near(high, CELL))
}
pub fn cut(w: usize, h: usize) -> Cut {
    let (fw, fh) = (w as f64, h as f64);
    let n = ((fw * fh / (SIDE * SIDE)).ceil() as usize).min(MOST);
    let overview = like(fw, fh);
    if n <= 1 { return Cut { overview, grid: (0, 0), fine: (0, 0) }; }
    let shape = (fw / fh).ln();
    let (mut grid, mut off) = ((1, 1), f64::INFINITY);
    for n in [n - 1, n, n + 1] {
        if n == 1 || n > MOST { continue; }
        for c in (1..=n).filter(|c| n % c == 0) {
            let e = (shape - (c as f64 / (n / c) as f64).ln()).abs();
            if e < off { (grid, off) = ((c, n / c), e); }
        }
    }
    let (tw, th) = like(near(fw, grid.0) as f64 / grid.0 as f64, near(fh, grid.1) as f64 / grid.1 as f64);
    Cut { overview, grid, fine: (tw * grid.0, th * grid.1) }
}

/// A token of a picture: its row and column on the canvas, and which mark it is, or 0 if it was seen.
#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Cell { pub row: i32, pub col: i32, pub mark: u32 }
/// Tokens across and down of the overview and then of every tile, and the tokens of all.
pub struct Canvas { pub tiles: Vec<(usize, usize)>, pub cells: Vec<Cell> }
/// `n` places spread evenly from 0 to `last`, as torch.linspace(..).round() has them.
fn spread(n: usize, last: usize) -> impl Fn(usize) -> i32 {
    let step = last as f32 / (n.max(2) - 1) as f32;
    move |i| if n < 2 { 0 } else { (if i < n / 2 { step * i as f32 } else { last as f32 - step * (n - i - 1) as f32 }).round_ties_even() as i32 }
}
impl Canvas {
    pub fn new(c: &Cut) -> Result<Canvas, String> {
        let tokens = |(w, h): (usize, usize)| (w / CELL, h / CELL);
        let (over, (gc, gr)) = (tokens(c.overview), c.grid);
        let tile = if gc > 0 { tokens((c.fine.0 / gc, c.fine.1 / gr)) } else { (0, 0) };
        let (wide, high) = if gc > 0 { (gc * tile.0, gr * tile.1) } else { over };
        if wide.max(high) >= FAR { return Err("a picture this narrow is not supported".into()); }
        let mut cells = vec![Cell { row: -1, col: -1, mark: IMAGE }];
        let mut put = |row: usize, col: usize, mark: u32| cells.push(Cell { row: row as i32, col: col as i32, mark });
        let (down, across) = (spread(over.1, high - 1), spread(over.0, wide - 1));
        for r in 0..over.1 { for q in 0..over.0 { put(down(r) as usize, across(q) as usize, 0); } }
        put(high, wide, IMAGE_END);
        for i in 0..gc * gr {
            let (r0, c0) = (i / gc * tile.1, i % gc * tile.0);
            if i > 0 && i % gc == 0 { put(r0 - 1, wide, LINE); } // behind the row of tiles that has ended
            put(r0, c0, SLICE);
            for r in 0..tile.1 { for q in 0..tile.0 { put(r0 + r, c0 + q, 0); } }
            put(r0 + tile.1 - 1, c0 + tile.0 - 1, SLICE_END);
        }
        Ok(Canvas { tiles: std::iter::once(over).chain((0..gc * gr).map(|_| tile)).collect(), cells })
    }
    /// The stretches of tokens that were seen: where each begins among the tokens and among those seen, and how long it is.
    pub fn seen(&self) -> impl Iterator<Item = (usize, usize, usize)> + '_ {
        let (mut at, mut had) = (1, 0);
        self.tiles.iter().map(move |t| {
            while self.cells[at].mark != 0 { at += 1; }
            let r = (at, had, t.0 * t.1);
            (at, had) = (at + r.2, had + r.2);
            r
        })
    }
}
/// Rows and columns are below this.
const FAR: usize = 510;
/// The stand-in for a token in the text: where it is on the canvas, and 13 bits of `hash`, which tell pictures apart.
pub fn stand_in(c: &Cell, hash: u64) -> u32 { 1 << 31 | ((c.row + 1) as u32) << 22 | ((c.col + 1) as u32) << 13 | (hash >> 51) as u32 }

/// The same for a token of a recording. It stands in the text like a word, one behind the other; no row is that far down.
pub fn heard(hash: u64) -> u32 { 1 << 31 | 511 << 22 | (hash >> 42) as u32 }

/// Positions, token by token. Text counts on by one, and so do recordings. All tokens of a picture stand at the same time, and beside it at their row and column;
/// the text after it goes on behind its longer side.
#[derive(Clone, Copy, Default)]
pub struct Cursor { next: u32, within: bool, wide: u32 }
impl Cursor {
    /// Time, and how far row and column are from it: 16 bits each, with a sign.
    pub fn step(&mut self, id: u32) -> [u32; 2] {
        let word = id >> 31 == 0 || id >> 22 & 511 == 511;
        let (row, col) = ((id >> 22 & 511) as i32 - 1, (id >> 13 & 511) as i32 - 1);
        if word || row < 0 { *self = Cursor { next: self.next(), within: false, wide: 0 }; }
        if word { self.next += 1; return [self.next - 1, 0]; }
        self.within = true;
        self.wide = self.wide.max(row.max(col).max(0) as u32);
        let low = |x: i32| (if self.next == 0 { x.max(0) } else { x }) as u16 as u32; // there is nothing before 0
        [self.next, low(row) << 16 | low(col)]
    }
    /// Whether the last token was a picture's.
    pub fn within(&self) -> bool { self.within }
    /// The position of a text token that comes next.
    pub fn next(&self) -> u32 { if self.within { self.next + self.wide + 1 } else { self.next } }
}

#[cfg(test)]
mod tests {
    use super::*;
    /// Picture, overview, grid, enlarged picture, tokens, position after it, and a sum over time, row and column of all tokens (with three of text before and
    /// two behind): what the authors' own code gives.
    type Known = ((usize, usize), (usize, usize), (usize, usize), (usize, usize), usize, u32, u64);
    const KNOWN: [Known; 15] = [
        ((100, 60), (560, 336), (0, 0), (0, 0), 62, 14, 0x81c73ac5da4a5299),
        ((448, 448), (448, 448), (0, 0), (0, 0), 66, 12, 0x6c1f28dfd5b313eb),
        ((449, 448), (448, 448), (2, 1), (672, 616), 202, 16, 0x0cd5e810d3af15ea),
        ((640, 480), (504, 392), (2, 1), (784, 560), 209, 18, 0x0325ba3a97460602),
        ((1280, 720), (616, 336), (3, 2), (1512, 784), 459, 31, 0x72f03cf92575fc04),
        ((1920, 1080), (616, 336), (4, 2), (1792, 896), 597, 36, 0x1a0dc73357e9384a),
        ((1080, 1920), (336, 616), (2, 4), (896, 1792), 599, 36, 0xfd4c0faf732c7b5a),
        ((2560, 1440), (616, 336), (4, 2), (1792, 896), 597, 36, 0x1a0dc73357e9384a),
        ((3840, 2160), (616, 336), (4, 2), (1792, 896), 597, 36, 0x1a0dc73357e9384a),
        ((1000, 250), (896, 224), (3, 1), (1512, 392), 261, 31, 0x6346b7312b006440),
        ((300, 2400), (168, 1288), (1, 5), (336, 2800), 385, 54, 0x238070da9cc8caa4),
        ((5000, 400), (1568, 112), (9, 1), (4536, 392), 643, 85, 0x1a7b8a5093a958c7),
        ((64, 64), (448, 448), (0, 0), (0, 0), 66, 12, 0x6c1f28dfd5b313eb),
        ((4000, 3000), (504, 392), (3, 3), (1512, 1176), 652, 31, 0x6368034792af355e),
        ((777, 1333), (336, 560), (2, 3), (784, 1512), 454, 31, 0xbebcbf9bcf4c51a8),
    ];
    #[test] fn pictures_are_cut_and_placed_as_the_authors_do() {
        for ((w, h), overview, grid, fine, tokens, next, sum) in KNOWN {
            let c = cut(w, h);
            assert_eq!(c, Cut { overview, grid, fine }, "{w} x {h}");
            let v = Canvas::new(&c).unwrap();
            assert_eq!(v.cells.len(), tokens, "{w} x {h}");
            let (mut p, mut s) = (Cursor::default(), 0xcbf2_9ce4_8422_2325u64);
            for id in [1, 2, 3].into_iter().chain(v.cells.iter().map(|c| stand_in(c, u64::MAX))).chain([7, 8]) {
                let [t, o] = p.step(id);
                if id == 7 { assert_eq!(t, next, "{w} x {h}"); }
                for x in [t, (t as i32 + (o as i32 >> 16)) as u32, (t as i32 + (o << 16) as i32 / 65536) as u32] { s = (s ^ x as u64).wrapping_mul(0x100_0000_01b3); }
            }
            assert_eq!(s, sum, "{w} x {h}");
            let seen: Vec<_> = v.seen().collect();
            assert_eq!(seen.iter().map(|x| x.2).sum::<usize>(), v.cells.iter().filter(|c| c.mark == 0).count());
            assert!(seen.iter().all(|&(at, _, n)| v.cells[at..at + n].iter().all(|c| c.mark == 0) && v.cells[at - 1].mark != 0 && v.cells[at + n].mark != 0));
        }
        assert!(Canvas::new(&cut(100_000, 10)).is_err());
    }
    /// A recording's tokens count on like words, also right behind a picture.
    #[test]
    fn recordings_stand_like_words() {
        let mut c = Cursor::default();
        assert_eq!([5, heard(u64::MAX), heard(0), 6].map(|t| c.step(t)), [[0, 0], [1, 0], [2, 0], [3, 0]]);
        for cell in [Cell { row: -1, col: -1, mark: IMAGE }, Cell { row: 0, col: 0, mark: 0 }, Cell { row: 1, col: 2, mark: IMAGE_END }] { assert_eq!(c.step(stand_in(&cell, 7))[0], 4); }
        assert_eq!(c.step(heard(1)), [7, 0]);
        assert_eq!(c.next(), 8);
    }
}
