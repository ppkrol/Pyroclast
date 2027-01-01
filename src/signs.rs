// An output matrix as signs, for a draft model's look at all of its rows: see kernels/signs.h.
use crate::hip::{Ptr, Stream};
use crate::mem::Vram;

/// SignsArgs in kernels/signs.h.
#[repr(C)] #[derive(Clone, Copy)] pub struct Signs { pub signs: Ptr, pub big: Ptr, pub by: Ptr, pub rest: Ptr, pub which: Ptr, pub unit: Ptr }

/// Of the first `few` rows of an output matrix with `h` columns, of which `most_of` keep 8 bits: those that differ most between the rows, times what the
/// last norm, at `norm`, makes of the state there. What all rows have in common changes no choice, so it is taken off first. `row(r, to)`: the numbers of row r.
pub fn of_rows(s: &Stream, [few, h, most_of]: [usize; 3], norm: Ptr, threads: usize, vram: &mut usize, row: &(dyn Fn(usize, &mut [f32]) + Sync)) -> Signs {
    let mut by_col = vec![0f32; h];
    s.copy_d2h(by_col.as_mut_ptr() as _, norm, h * 4);
    s.sync();
    let rows = few.div_ceil(threads.max(1));
    let (mut sum, mut sq) = (vec![0f64; h], vec![0f64; h]);
    std::thread::scope(|t| {
        let parts: Vec<_> = (0..few).step_by(rows).map(|a| t.spawn(move || {
            let (mut sum, mut sq, mut v) = (vec![0f64; h], vec![0f64; h], vec![0f32; h]);
            for r in a..(a + rows).min(few) { row(r, &mut v); for i in 0..h { sum[i] += v[i] as f64; sq[i] += (v[i] * v[i]) as f64; } }
            (sum, sq)
        })).collect();
        for p in parts { let (a, b) = p.join().unwrap(); for i in 0..h { sum[i] += a[i]; sq[i] += b[i]; } }
    });
    let mean: Vec<f32> = sum.iter().map(|x| (x / few as f64) as f32).collect();
    let weight: Vec<f64> = (0..h).map(|i| (sq[i] / few as f64 - (sum[i] / few as f64).powi(2)) * (by_col[i] as f64).powi(2)).collect();
    let mut which: Vec<u32> = (0..h as u32).collect();
    which.sort_by(|&a, &b| weight[b as usize].total_cmp(&weight[a as usize]));
    which.truncate(most_of);
    let mut rest = vec![!0u32; h / 32];
    for &i in &which { rest[i as usize / 32] &= !(1 << (i % 32)); }
    let (mut bits, mut big, mut by, mut most) = (vec![0u32; few * h / 32], vec![0f32; few * most_of], vec![[0f32; 2]; few], vec![0f32; most_of]);
    std::thread::scope(|t| for (i, ((bits, big), by)) in bits.chunks_mut(rows * h / 32).zip(big.chunks_mut(rows * most_of)).zip(by.chunks_mut(rows)).enumerate() {
        let (mean, rest, which) = (&mean, &rest, &which);
        t.spawn(move || {
            let mut v = vec![0f32; h];
            for (j, ((bits, big), by)) in bits.chunks_exact_mut(h / 32).zip(big.chunks_exact_mut(most_of)).zip(by).enumerate() {
                row(i * rows + j, &mut v);
                for (v, m) in v.iter_mut().zip(mean) { *v -= m; }
                for (b, &c) in big.iter_mut().zip(which) { *b = v[c as usize]; v[c as usize] = 0.0; }
                let (mut size, mut square, mut ones) = (0f32, 0f32, 0);
                for ((b, v), rest) in bits.iter_mut().zip(v.chunks_exact(32)).zip(rest) {
                    for (i, &v) in v.iter().enumerate() { *b |= ((v >= 0.0) as u32) << i; size += v.abs(); square += v * v; }
                    *b &= rest;
                    ones += b.count_ones();
                }
                let f = if size > 0.0 { square / size } else { 0.0 };
                *by = [f, f * (3.5 * (h - most_of) as f32 - 7.0 * ones as f32)];
            }
        });
    });
    for r in big.chunks_exact(most_of) { for (m, v) in most.iter_mut().zip(r) { *m = m.max(v.abs()); } }
    let unit: Vec<f32> = most.iter().map(|m| m.max(1e-30) / 127.0).collect();
    let big: Vec<i8> = big.chunks_exact(most_of).flat_map(|r| r.iter().zip(&unit).map(|(v, u)| (v / u).round() as i8)).collect();
    let mut v = Vram::new();
    // one piece: small ones would take a block of 64 MiB, which has room for 20 experts
    let mut at = v.get(few * (h / 8 + most_of + 8) + 4096);
    let mut up = |p: *const u8, n: usize| { let to = at; at += n.next_multiple_of(256) as Ptr; s.copy_h2d(to, p, n); to };
    let out = Signs { signs: up(bits.as_ptr() as _, bits.len() * 4), big: up(big.as_ptr() as _, big.len()), by: up(by.as_ptr() as _, by.len() * 8), rest: up(rest.as_ptr() as _, rest.len() * 4), which: up(which.as_ptr() as _, most_of * 4), unit: up(unit.as_ptr() as _, most_of * 4) };
    s.sync();
    *vram += v.total;
    out
}
