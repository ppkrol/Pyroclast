// `pyroclast voice-test DIR`: the voice's networks alone, on inputs that lie in files, against what a reference made of the same. How these files are
// made: docs/bench-results/2026-12-31-minicpm-o-speech.
use super::*;

fn read<T: Copy + Default>(p: PathBuf) -> Result<Vec<T>, String> {
    let b = std::fs::read(&p).map_err(|e| format!("{}: {e}", p.display()))?;
    let mut v = vec![T::default(); b.len() / std::mem::size_of::<T>()];
    unsafe { std::ptr::copy_nonoverlapping(b.as_ptr(), v.as_mut_ptr() as *mut u8, std::mem::size_of_val(&v[..])); }
    Ok(v)
}
fn off(a: &[f32], b: &[f32]) -> f64 { let (d, s) = a.iter().zip(b).fold((0f64, 0f64), |x, (a, b)| (x.0 + (*a as f64 - *b as f64).powi(2), x.1 + (*b as f64).powi(2))); (d / s.max(1e-300)).sqrt() }
fn on_card(s: &Stream, p: Ptr, n: usize) -> Vec<f32> { let mut v = vec![0f32; n]; s.sync(); s.copy_d2h(v.as_mut_ptr() as _, p, n * 4); s.sync(); v }
pub fn db(e: f64) -> f64 { -20.0 * e.max(1e-12).log10() }
/// Whole, and the worst row of `per` numbers.
fn tell(what: &str, a: &[f32], b: &[f32], per: usize) -> (f64, f64) {
    assert_eq!(a.len(), b.len(), "{what}");
    // a row that is nearly silent says little about itself: its error counts against the usual size of a row
    let usual = (b.iter().map(|x| (*x as f64).powi(2)).sum::<f64>() / (b.len() / per) as f64).sqrt();
    let worst = a.chunks(per).zip(b.chunks(per)).map(|(a, b)| a.iter().zip(b).map(|(a, b)| (*a as f64 - *b as f64).powi(2)).sum::<f64>().sqrt() / usual).fold(0.0, f64::max);
    let e = off(a, b);
    println!("  {what}: relative error {e:.1e} ({:.1} dB), worst row {worst:.1e}", db(e));
    (e, worst)
}

/// A folder's windows (tokens.i32: how many, whether they are the last, the tokens) against t-mu, t-mel, t-f0 and t-pcm of the reference.
pub fn windows(v: &mut Voice, dir: &Path, repeat: usize) -> Result<(), String> {
    let (tokens, noise, source) = (read::<i32>(dir.join("tokens.i32"))?, read::<f32>(dir.join("noise.f32"))?, read::<f32>(dir.join("source.f32"))?);
    let want = |n: &str| read::<f32>(dir.join(n));
    let (mut mu, mut mel, mut pcm, mut times) = (vec![], vec![], vec![], vec![]);
    for round in 0..=repeat {
        v.flow.begin();
        v.wave.begin();
        v.wave.pitches = Some(vec![]);
        let (mut at, mut z, mut sung) = (0, 0, 0);
        while at < tokens.len() {
            let (n, last) = (tokens[at] as usize, tokens[at + 1] != 0);
            let ids: Vec<u16> = tokens[at + 2..at + 2 + n].iter().map(|x| *x as u16).collect();
            at += 2 + n;
            let t = 2 * (n - if last { 0 } else { AHEAD });
            // the files have the noise channel by channel
            let own: Vec<f32> = (0..t * 80).map(|i| noise[z * 80 + i % 80 * t + i / 80]).collect();
            v.card.s.sync();
            let t0 = std::time::Instant::now();
            v.flow.window(&ids, last, Some(&own))?;
            v.card.s.sync();
            let t1 = std::time::Instant::now();
            if round == 0 { mu.extend(on_card(&v.card.s, v.flow.mu, t * 80)); mel.extend(on_card(&v.card.s, v.flow.mel, t * 80)); }
            z += t;
            let to = sung.max(z.saturating_sub(if last { 0 } else { 3 }));
            let t2 = std::time::Instant::now();
            let p = v.wave.go_on(v.flow.mel, t, last, Some(&source[sung * HOP * 9..to * HOP * 9]));
            let t3 = std::time::Instant::now();
            sung = to;
            if round == 0 { pcm.extend(p); } else if n == WINDOW { times.push([t1 - t0, t3 - t2].map(|x| x.as_secs_f64() * 1000.0)); }
        }
        if round == 0 {
            println!("{}: {z} frames, {} samples", dir.display(), pcm.len());
            tell("conformer", &mu, &want("t-mu.f32")?, 80);
            tell("frames", &mel, &want("t-mel.f32")?, 80);
            let f = v.wave.pitches.take().unwrap();
            let p = want("t-f0.f32")?;
            println!("  pitch: {:.1e} Hz off at most, of up to {:.0}", f.iter().zip(&p).map(|(a, b)| (a - b).abs()).fold(0.0, f32::max), p.iter().fold(0f32, |a, b| a.max(*b)));
            tell("sound", &pcm, &want("t-pcm.f32")?, HOP);
        }
        v.wave.pitches = None;
    }
    if !times.is_empty() {
        let mut m = |i: usize| { times.sort_by(|a, b| a[i].total_cmp(&b[i])); (times[times.len() / 2][i], times[times.len() * 95 / 100][i]) };
        let (a, b) = (m(0), m(1));
        println!("  a whole window (a second): frames {:.1} ms, sound {:.1} ms; 95 of 100 within {:.1} and {:.1}", a.0, b.0, a.1, b.1);
    }
    Ok(())
}
/// The vocoder on the reference's own frames.
pub fn vocoder(v: &mut Voice, dir: &Path) -> Result<(), String> {
    let (mel, source, want) = (read::<f32>(dir.join("t-mel.f32"))?, read::<f32>(dir.join("source.f32"))?, read::<f32>(dir.join("t-pcm.f32"))?);
    for parts in [&[50usize][..], &[7, 1, 13, 56, 2, 22]] {
        v.wave.begin();
        let (mut at, mut sung, mut i, mut pcm) = (0, 0, 0, vec![]);
        let all = mel.len() / 80;
        while at < all {
            let n = parts[i % parts.len()].min(all - at);
            i += 1;
            v.card.s.copy_h2d(v.flow.mel, mel[at * 80..].as_ptr() as _, n * 80 * 4);
            v.card.s.sync();
            at += n;
            let to = sung.max(at.saturating_sub(if at == all { 0 } else { 3 }));
            pcm.extend(v.wave.go_on(v.flow.mel, n, at == all, Some(&source[sung * HOP * 9..to * HOP * 9])));
            sung = to;
        }
        tell(&format!("vocoder alone, {parts:?} frames at a time"), &pcm, &want, HOP);
    }
    Ok(())
}
/// The head of a WAV file with `n` bytes of samples, 16 bits each.
pub fn wav_head(n: usize) -> Vec<u8> {
    let n = n as u32;
    let mut o = b"RIFF".to_vec();
    o.extend((36 + n).to_le_bytes());
    o.extend(b"WAVEfmt \x10\0\0\0\x01\0\x01\0");
    o.extend((RATE as u32).to_le_bytes());
    o.extend((RATE as u32 * 2).to_le_bytes());
    o.extend(b"\x02\0\x10\0data");
    o.extend(n.to_le_bytes());
    o
}
pub fn wav(pcm: &[f32]) -> Vec<u8> { [wav_head(pcm.len() * 2), pcm16(pcm)].concat() }
pub fn pcm16(pcm: &[f32]) -> Vec<u8> { pcm.iter().flat_map(|x| ((x * 32767.0).round().clamp(-32768.0, 32767.0) as i16).to_le_bytes()).collect() }
/// The small Llama on words and thoughts from files, made to say what the reference said: how far its scores are from the reference's.
/// words.i32: how many, whether they are the last, the words, how many sounds, the sounds; thoughts.f32; t-scores.f32, one row per sound and one for the end.
pub fn speaker(v: &mut Voice, dir: &Path) -> Result<(), String> {
    let (words, thoughts, want) = (read::<i32>(dir.join("words.i32"))?, read::<f32>(dir.join("thoughts.f32"))?, read::<f32>(dir.join("t-scores.f32"))?);
    let at = hip::malloc(thoughts.len() * 4);
    v.card.s.copy_h2d(at, thoughts.as_ptr() as _, thoughts.len() * 4);
    v.card.s.sync();
    v.speaker.begin(1);
    let (mut i, mut w, mut rows) = (0, 0, 0);
    let (mut kl, mut worst, mut same, mut first) = (0f64, 0f64, 0, vec![]);
    let mut times = vec![];
    while i < words.len() {
        let (n, last) = (words[i] as usize, words[i + 1] != 0);
        let ids: Vec<u32> = words[i + 2..i + 2 + n].iter().map(|x| *x as u32).collect();
        i += 2 + n;
        let m = words[i] as usize;
        let sounds: Vec<u16> = words[i + 1..i + 1 + m].iter().map(|x| *x as u16).collect();
        i += 1 + m;
        let from: Vec<Ptr> = (0..n).map(|j| f(at, (w + j) * 2048)).collect();
        w += n;
        for j in 0..=m {
            let t = std::time::Instant::now();
            let got = if j == 0 { v.speaker.hear(&ids, &from, last)?.to_vec() } else { v.speaker.after(sounds[j - 1]).to_vec() };
            if j == 0 { first.push(t.elapsed().as_secs_f64() * 1000.0); } else { times.push(t.elapsed().as_secs_f64() * 1000.0); }
            let r = &want[rows * speak::SOUNDS..][..speak::SOUNDS];
            rows += 1;
            let log = |x: &[f32]| { let m = x.iter().copied().fold(f32::MIN, f32::max) as f64; let z = x.iter().map(|x| (*x as f64 - m).exp()).sum::<f64>().ln() + m; x.iter().map(|x| *x as f64 - z).collect::<Vec<f64>>() };
            let (p, q) = (log(r), log(&got));
            let k: f64 = p.iter().zip(&q).map(|(p, q)| p.exp() * (p - q)).sum();
            let best = |x: &[f32]| x.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
            same += (best(r) == best(&got)) as usize;
            kl += k;
            worst = worst.max(k);
        }
    }
    hip::free(at);
    times.sort_by(f64::total_cmp);
    first.sort_by(f64::total_cmp);
    println!("{}: {w} words, {rows} rows of scores: mean KL {:.1e}, worst {worst:.1e}, same best sound {same} of {rows}", dir.display(), kl / rows as f64);
    println!("  a sound token {:.2} ms, 95 of 100 within {:.2}: {:.0} ms a second; hearing ten words {:.1} ms", times[times.len() / 2], times[times.len() * 95 / 100], times[times.len() / 2] * 25.0, first[first.len() / 2]);
    Ok(())
}
