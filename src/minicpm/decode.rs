// Recordings that are no WAV file. On Windows its own Media Foundation opens them, elsewhere or if that fails ffmpeg, where it is installed. Both work in a process of
// their own that gets the file and hands back a WAV file, both through pipes: a damaged file can keep Media Foundation busy for ever (two of 360 did), and nothing
// but the end of its process stops it. For that this program starts itself as `pyroclast decode-sound`.
use super::sound::{wav, LONGEST_S};
use std::io::{Read, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

/// What a file is, by its first bytes. Whatever is not one of these never reaches a decoder: some formats are lists of other files or addresses.
fn kind(d: &[u8]) -> Option<&'static str> {
    Some(match d {
        [b'I', b'D', b'3', ..] => "audio/mpeg",
        [0xFF, b, ..] if b & 0xF6 == 0xF0 => "audio/vnd.dlna.adts",
        [0xFF, b, c, ..] if b & 0xE0 == 0xE0 && b & 6 != 0 && c >> 4 != 15 && c & 12 != 12 => "audio/mpeg",
        [b'f', b'L', b'a', b'C', ..] => "audio/x-flac",
        [b'O', b'g', b'g', b'S', ..] => "audio/ogg",
        [_, _, _, _, b'f', b't', b'y', b'p', ..] => "audio/mp4",
        [0x1A, 0x45, 0xDF, 0xA3, ..] => "video/webm",
        _ => return None,
    })
}
/// The samples of a recording, its channels made one, and how many there are in a second. Windows cannot open Ogg, so that needs ffmpeg everywhere.
pub fn open(d: &[u8]) -> Result<(Vec<f32>, usize), String> {
    kind(d).ok_or("this recording has no format that is known here: WAV, MP3, M4A, AAC, FLAC, WebM or Ogg")?;
    let some = |r: Result<(Vec<f32>, usize), String>| r.and_then(|x| if x.0.is_empty() { Err("there is no sound in this recording".into()) } else { Ok(x) });
    #[cfg(windows)] {
        let first = some(std::env::current_exe().map_err(|e| e.to_string()).and_then(|exe| ask(Command::new(exe).arg(ITSELF), d)));
        first.or_else(|e| some(ffmpeg(d)).map_err(|_| e))
    }
    #[cfg(not(windows))] { some(ffmpeg(d)) }
}
/// What this program is started with to open one recording.
pub const ITSELF: &str = "decode-sound";
fn ffmpeg(d: &[u8]) -> Result<(Vec<f32>, usize), String> {
    // it may open nothing but the pipe; `cache`, because the list of an M4A file's parts often stands at its end; without `rematrix_maxval` two channels made one are louder
    ask(Command::new("ffmpeg").args(["-v", "error", "-protocol_whitelist", "cache,pipe", "-i", "cache:pipe:0", "-map", "0:a:0", "-t", &LONGEST_S.to_string(), "-ac", "1", "-af", "aresample=rematrix_maxval=1", "-c:a", "pcm_f32le", "-f", "wav", "pipe:1"]), d)
}
/// Hands `d` to a program and takes a WAV file from it, or ends it when it takes too long.
fn ask(c: &mut Command, d: &[u8]) -> Result<(Vec<f32>, usize), String> {
    #[cfg(windows)] std::os::windows::process::CommandExt::creation_flags(c, 0x0800_0000); // no window
    let mut child = c.stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::piped()).spawn().map_err(|e| format!("such recordings need ffmpeg, and it is not available ({e}): install it or send WAV"))?;
    let (mut to, mut from, mut says) = (child.stdin.take().unwrap(), child.stdout.take().unwrap(), child.stderr.take().unwrap());
    let until = Instant::now() + Duration::from_secs(10 + (d.len() >> 20) as u64);
    let (code, out, err) = std::thread::scope(|s| {
        s.spawn(move || { let _ = to.write_all(d); }); // it may answer while it still reads; if it stops early, it says why
        let out = s.spawn(move || { let mut v = vec![]; let _ = from.read_to_end(&mut v); v });
        let err = s.spawn(move || { let mut v = vec![]; let _ = says.read_to_end(&mut v); v });
        let code = loop {
            match child.try_wait() { Ok(Some(c)) => break Some(c.success()), Ok(None) if Instant::now() < until => std::thread::sleep(Duration::from_millis(3)), _ => { let _ = child.kill(); let _ = child.wait(); break None; } }
        };
        (code, out.join().unwrap_or_default(), err.join().unwrap_or_default())
    });
    match code {
        Some(true) => wav(&out),
        Some(false) => Err(String::from_utf8_lossy(&err).trim().lines().last().filter(|x| !x.is_empty()).unwrap_or("the recording cannot be opened: it is damaged").into()),
        None => Err("the recording cannot be opened: it is damaged, or takes too long to open".into()),
    }
}
/// `pyroclast decode-sound`: a recording from standard input, a WAV file with one channel of floats to standard output.
pub fn itself() -> Result<(), String> {
    #[cfg(windows)] {
        let mut d = vec![];
        std::io::stdin().lock().read_to_end(&mut d).map_err(|e| e.to_string())?;
        let (v, rate) = opening::open(&d, kind(&d).ok_or("an unknown format")?)?;
        let n = v.len() as u32 * 4;
        let mut out = [&b"RIFF"[..], &(n + 36).to_le_bytes(), b"WAVEfmt ", &16u32.to_le_bytes(), &3u16.to_le_bytes(), &1u16.to_le_bytes(), &(rate as u32).to_le_bytes(), &(rate as u32 * 4).to_le_bytes(), &4u16.to_le_bytes(), &32u16.to_le_bytes(), b"data", &n.to_le_bytes()].concat();
        out.extend(v.iter().flat_map(|x| x.to_le_bytes()));
        std::io::stdout().lock().write_all(&out).map_err(|e| e.to_string())
    }
    #[cfg(not(windows))] { Err("only Windows needs this".into()) }
}

/// Media Foundation. Its libraries are loaded when they are needed: some editions of Windows are without them.
#[cfg(windows)]
mod opening {
    use crate::minicpm::sound::{mono, LONGEST_S};
    use crate::picture::opening::{call, CoInitializeEx, Com, Guid, Obj};
    use std::ffi::{c_char, c_void};
    use std::ptr::null_mut;
    use std::sync::OnceLock;
    type H = *mut c_void;
    #[link(name = "kernel32")]
    extern "system" {
        fn LoadLibraryExW(name: *const u16, file: H, flags: u32) -> H;
        fn GetProcAddress(m: H, name: *const c_char) -> H;
    }
    #[link(name = "shlwapi")]
    extern "system" { fn SHCreateMemStream(p: *const u8, n: u32) -> Com; }
    const fn media(n: u32) -> Guid { Guid(n, 0, 0x10, [0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71]) }
    const MAJOR: Guid = Guid(0x48eba18e, 0xf8c9, 0x4687, [0xbf, 0x11, 0x0a, 0x74, 0xc9, 0xf9, 0x6a, 0x8f]);
    const MINOR: Guid = Guid(0xf7e34c9a, 0x42e8, 0x4714, [0xb7, 0x4b, 0xcb, 0x29, 0xd7, 0x2c, 0x35, 0xe5]);
    const AUDIO: Guid = media(0x73647561);
    const CHANNELS: Guid = Guid(0x37e48bf5, 0x645e, 0x4c5b, [0x89, 0xde, 0xad, 0xa9, 0xe2, 0x9b, 0x69, 0x6a]);
    const RATE: Guid = Guid(0x5faeeae7, 0x0290, 0x4c31, [0x9e, 0x8a, 0xc5, 0x34, 0xf6, 0x8d, 0x9d, 0xba]);
    const BITS: Guid = Guid(0xf2deb57f, 0x40fa, 0x4764, [0xaa, 0x33, 0xed, 0x4f, 0x2d, 0x1f, 0xf6, 0x69]);
    const CONTENT: Guid = Guid(0xfc358289, 0x3cb6, 0x460c, [0xa4, 0x24, 0xb6, 0x68, 0x12, 0x60, 0x37, 0x5a]);
    const I_ATTRIBUTES: Guid = Guid(0x2cd2d921, 0xc447, 0x44a7, [0xa1, 0x3c, 0x4a, 0xda, 0xbf, 0xc2, 0x47, 0xe3]);
    const SOUND: u32 = 0xFFFF_FFFD; // the first stream of sound
    const ALL: u32 = 0xFFFF_FFFE;
    /// What is used of Media Foundation, or why there is none.
    struct Lib { stream: unsafe extern "system" fn(Com, *mut Com) -> i32, form: unsafe extern "system" fn(*mut Com) -> i32, reader: unsafe extern "system" fn(Com, Com, *mut Com) -> i32 }
    fn lib() -> Result<&'static Lib, String> {
        static L: OnceLock<Option<Lib>> = OnceLock::new();
        L.get_or_init(|| unsafe {
            let load = |n: &str| LoadLibraryExW(n.encode_utf16().chain([0]).collect::<Vec<_>>().as_ptr(), null_mut(), 0x800); // from System32 only
            let (plat, rw) = (load("mfplat.dll"), load("mfreadwrite.dll"));
            if plat.is_null() || rw.is_null() { return None; }
            let of = |m: H, n: &std::ffi::CStr| Some(GetProcAddress(m, n.as_ptr())).filter(|p| !p.is_null());
            let start: unsafe extern "system" fn(u32, u32) -> i32 = std::mem::transmute(of(plat, c"MFStartup")?);
            if start(0x20070, 1) < 0 { return None; }
            Some(Lib { stream: std::mem::transmute::<H, unsafe extern "system" fn(Com, *mut Com) -> i32>(of(plat, c"MFCreateMFByteStreamOnStream")?), form: std::mem::transmute::<H, unsafe extern "system" fn(*mut Com) -> i32>(of(plat, c"MFCreateMediaType")?),
                reader: std::mem::transmute::<H, unsafe extern "system" fn(Com, Com, *mut Com) -> i32>(of(rw, c"MFCreateSourceReaderFromByteStream")?) })
        }).as_ref().ok_or_else(|| "this Windows cannot open such recordings (its Media Feature Pack is missing): please send WAV".into())
    }
    pub fn open(d: &[u8], kind: &str) -> Result<(Vec<f32>, usize), String> {
        let ck = |r: i32, what: &str| if r < 0 { Err(format!("the recording cannot be opened: {what} (Windows error {r:#x})")) } else { Ok(()) };
        if d.len() > u32::MAX as usize { return Err("the recording is too large".into()); }
        if kind == "audio/ogg" { return Err("Windows cannot open Ogg recordings: please install ffmpeg, or send MP3, M4A, AAC, FLAC, WebM or WAV".into()); }
        unsafe { CoInitializeEx(null_mut(), 0) };
        let l = lib()?;
        let new = || Obj(null_mut());
        let (memory, mut bytes, mut about, mut reader) = (Obj(unsafe { SHCreateMemStream(d.as_ptr(), d.len() as u32) }), new(), new(), new());
        if memory.0.is_null() { return Err("no memory for the recording".into()); }
        ck(unsafe { (l.stream)(memory.0, &mut bytes.0) }, "no stream")?;
        ck(call!(bytes.0, 0, &I_ATTRIBUTES => *const Guid, &mut about.0 => *mut Com), "no stream")?;
        let name: Vec<u16> = kind.encode_utf16().chain([0]).collect();
        ck(call!(about.0, 25, &CONTENT => *const Guid, name.as_ptr() => *const u16), "no stream")?;
        ck(unsafe { (l.reader)(bytes.0, null_mut(), &mut reader.0) }, "its format is unknown or damaged")?;
        ck(call!(reader.0, 4, ALL => u32, 0 => i32), "its streams cannot be chosen")?;
        ck(call!(reader.0, 4, SOUND => u32, 1 => i32), "there is no sound in it")?;
        // floats if its decoder can, else whole numbers
        let mut done = -1;
        for n in [3, 1] {
            let mut want = new();
            ck(unsafe { (l.form)(&mut want.0) }, "no format")?;
            for (k, v) in [(&MAJOR, AUDIO), (&MINOR, media(n))] { ck(call!(want.0, 24, k => *const Guid, &v => *const Guid), "no format")?; }
            done = call!(reader.0, 7, SOUND => u32, null_mut() => *mut u32, want.0 => Com);
            if done >= 0 { break; }
        }
        ck(done, "Windows has no decoder for it")?;
        // (floats or not, bits, channels, rate)
        let form = || -> Result<(usize, usize, usize, usize), String> {
            let mut t = new();
            ck(call!(reader.0, 6, SOUND => u32, &mut t.0 => *mut Com), "its format is unknown")?;
            let int = |k: &Guid| { let mut v = 0u32; if call!(t.0, 7, k => *const Guid, &mut v => *mut u32) < 0 { 0 } else { v as usize } };
            let mut sub = media(0);
            ck(call!(t.0, 10, &MINOR => *const Guid, &mut sub => *mut Guid), "its format is unknown")?;
            Ok((sub.0 as usize, int(&BITS), int(&CHANNELS), int(&RATE)))
        };
        let (mut f, mut out) = (form()?, vec![]);
        loop {
            let (mut flags, mut part) = (0u32, new());
            ck(call!(reader.0, 9, SOUND => u32, 0 => u32, null_mut() => *mut u32, &mut flags => *mut u32, null_mut() => *mut i64, &mut part.0 => *mut Com), "it is damaged")?;
            if flags & 1 != 0 { return Err("the recording cannot be opened: it is damaged".into()); }
            if flags & 0x20 != 0 {
                let g = form()?;
                if g.3 != f.3 && !out.is_empty() { return Err("a recording whose rate changes on the way is not supported".into()); }
                f = g;
            }
            if !part.0.is_null() {
                let (mut b, mut at, mut n) = (new(), null_mut::<u8>(), 0u32);
                ck(call!(part.0, 41, &mut b.0 => *mut Com), "it is damaged")?;
                ck(call!(b.0, 3, &mut at => *mut *mut u8, null_mut() => *mut u32, &mut n => *mut u32), "it is damaged")?;
                let v = if n == 0 { Ok(vec![]) } else { mono(unsafe { std::slice::from_raw_parts(at, n as usize) }, f.0, f.1, f.2) };
                call!(b.0, 4);
                out.extend(v?);
            }
            if flags & 2 != 0 { break; }
            if f.3 == 0 || out.len() / f.3 >= LONGEST_S { break; } // whoever called says that it is too long
        }
        Ok((out, f.3))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
    fn built(d: &[u8]) -> Result<(Vec<f32>, usize), String> { ask(Command::new(std::env::var("PYROCLAST_EXE").expect("PYROCLAST_EXE")).arg(ITSELF), d) }
    #[test]
    fn only_known_formats() {
        for (d, want) in [(&b"ID3\x04"[..], "audio/mpeg"), (b"\xFF\xFB\x90", "audio/mpeg"), (b"\xFF\xF3\x40", "audio/mpeg"), (b"\xFF\xF1\x4C", "audio/vnd.dlna.adts"), (b"fLaC", "audio/x-flac"), (b"OggS", "audio/ogg"), (b"\0\0\0\x20ftypM4A ", "audio/mp4")] { assert_eq!(kind(d), Some(want)); }
        for d in [&b""[..], b"#EXTM3U\nhttp://example.com/a.mp3", b"ffconcat version 1.0\nfile a.mp3", b"[playlist]", b"\xFF\xFF\xFF\xFF", b"\x89PNG", b"<asx>"] { assert_eq!(kind(d), None, "{d:?}"); }
    }
    #[test]
    fn a_program_that_hangs_is_ended() {
        let t = Instant::now();
        #[cfg(windows)] let mut c = Command::new("ping");
        #[cfg(windows)] c.args(["-n", "60", "127.0.0.1"]);
        #[cfg(not(windows))] let mut c = Command::new("sleep");
        #[cfg(not(windows))] c.arg("60");
        assert!(ask(&mut c, b"").unwrap_err().contains("too long"));
        assert!((9..20).contains(&t.elapsed().as_secs()));
        assert!(ask(&mut Command::new("there is no such program"), b"").unwrap_err().contains("ffmpeg"));
    }
    /// The same files with damage in them: an error or some sound, but no crash and no endless wait. PYROCLAST_EXE: the program, for it opens them in a process of its own.
    #[test]
    #[ignore]
    fn survives_damage() {
        let (good, bad) = (AtomicUsize::new(0), AtomicUsize::new(0));
        std::thread::scope(|s| for (i, f) in std::fs::read_dir(std::env::var("PYROCLAST_SOUNDS").expect("PYROCLAST_SOUNDS")).unwrap().flatten().enumerate() {
            let (good, bad) = (&good, &bad);
            s.spawn(move || {
                let mut x = 7 + i as u64;
                let mut next = |n: usize| { x ^= x << 13; x ^= x >> 7; x ^= x << 17; (x % n as u64) as usize };
                let d = std::fs::read(f.path()).unwrap();
                for round in 0..40 {
                    let mut e = d.clone();
                    if round % 4 == 0 { e.truncate(next(d.len())); } else { for _ in 0..1 << (round % 8) { let at = next(if round % 2 == 0 { 600.min(d.len()) } else { d.len() }); e[at] = next(256) as u8; } }
                    let t = Instant::now();
                    let r = built(&e);
                    if t.elapsed().as_secs() >= 5 { println!("{:?}, round {round}: {:.1} s, {:?}", f.file_name(), t.elapsed().as_secs_f64(), r.as_ref().map(|x| x.0.len())); }
                    if r.is_ok() { good } else { bad }.fetch_add(1, Relaxed);
                }
            });
        });
        let (good, bad) = (good.into_inner(), bad.into_inner());
        println!("{good} opened all the same, {bad} refused");
    }
    /// Files of a folder, each beside what ffmpeg makes of it: PYROCLAST_SOUNDS=FOLDER PYROCLAST_EXE=.. cargo test --release opens_like_ffmpeg -- --ignored --nocapture
    #[test]
    #[ignore]
    fn opens_like_ffmpeg() {
        for f in std::fs::read_dir(std::env::var("PYROCLAST_SOUNDS").expect("PYROCLAST_SOUNDS")).unwrap().flatten().map(|e| e.path()) {
            let d = std::fs::read(&f).unwrap();
            let (name, Ok((b, rate))) = (f.file_name().unwrap().to_string_lossy().into_owned(), ffmpeg(&d)) else { println!("{f:?}: ffmpeg cannot"); continue };
            if b.len() < rate * 2 { println!("{name}: ffmpeg has only {} samples", b.len()); continue; }
            let a = match built(&d) { Ok((a, r)) => { assert_eq!(r, rate, "{name}"); a } Err(e) => { println!("{name}: {e}"); continue } };
            // decoders differ in how much of the silence before the sound they hand out
            let mid = b.len() / 2..b.len() / 2 + rate;
            let loud: f64 = b[mid.clone()].iter().map(|x| (*x as f64).powi(2)).sum();
            let (off, err) = (-4000i64..4000).map(|o| (o, mid.clone().map(|i| (*a.get((i as i64 + o) as usize).unwrap_or(&9.0) - b[i]) as f64).map(|x| x * x).sum::<f64>())).min_by(|x, y| x.1.total_cmp(&y.1)).unwrap();
            println!("{name}: {rate} Hz, {} samples, ffmpeg {}, moved by {off}, difference {:.1} dB", a.len(), b.len(), 10.0 * (err / loud).log10());
        }
    }
}
