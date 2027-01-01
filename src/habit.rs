// Which experts the chats on this PC use (--learn).
//
// If experts have to stay on the SSD, the first answers after a start wait for many that were in RAM when the program ended: the list that is
// built in knows the average of many texts, not what is asked here. So the server counts which experts are used, and how often, and notes
// that in the folder expert-use beside the program (or in PYROCLAST_NOTES), one small file per model. It holds these counts and no words. The next start looks at them
// when it decides what lies where. Nothing is calculated in another way, and with all experts in memory nothing is counted.
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering::*};
use std::sync::Mutex;

const MAGIC: &[u8; 16] = b"PYROCLAST USE 1\n";
const FOLDER: &str = "expert-use";
/// Older counts fade once there are this many tokens.
const MEMORY: f32 = 20_000.0;
/// The counts weigh at most as much as this many tokens, or a new topic would suffer from the old ones.
const MOST: f32 = 2_400.0;
/// What is built in weighs as much as this many tokens where graphics memory is given out, and where RAM is: a wrong choice there costs less
/// than an expert that nobody expected. Measured with Flash-Next and `--ram 50`: the first answer is 3 to 12% faster, whatever the topics were.
const NEAR: f32 = 8_000.0;
const FAR: f32 = 500.0;
/// It is noted again after so many tokens.
const EVERY: f32 = 200.0;

/// Only the server learns: what tests and measurements do must not depend on earlier runs.
pub static ON: AtomicBool = AtomicBool::new(false);

/// How many tokens were counted, and how often each expert was used by them.
#[derive(Clone, PartialEq, Debug)]
pub struct Habit { pub tokens: f32, pub uses: Vec<f32> }
impl Habit {
    pub fn new(experts: usize) -> Habit { Habit { tokens: 0.0, uses: vec![0.0; experts] } }
    /// The shares in `usual`, which weigh as much as `k` tokens, together with what was counted. Those below 0 are no experts.
    fn onto(&self, usual: &[f32], k: f32) -> Vec<f32> {
        let m = (MOST / self.tokens.max(1.0)).min(1.0);
        usual.iter().zip(&self.uses).map(|(&p, u)| if p < 0.0 { p } else { (p * k + u * m) / (k + self.tokens * m) }).collect()
    }
    /// The order for graphics memory, and the one for RAM.
    pub fn orders(&self, usual: &[f32]) -> [Vec<f32>; 2] { [self.onto(usual, NEAR), self.onto(usual, FAR)] }
    fn with(&self, more: &Habit) -> Habit {
        let tokens = self.tokens + more.tokens;
        let m = (MEMORY / tokens.max(1.0)).min(1.0);
        Habit { tokens: tokens * m, uses: self.uses.iter().zip(&more.uses).map(|(a, b)| (a + b) * m).collect() }
    }
    fn bytes(&self) -> Vec<u8> {
        let mut b = MAGIC.to_vec();
        for x in std::iter::once(&self.tokens).chain(&self.uses) { b.extend(x.to_le_bytes()); }
        let s = sum(&b);
        b.extend(s.to_le_bytes());
        b
    }
    /// None if this is something else, or damaged, or belongs to a model with another number of experts.
    fn parse(b: &[u8], experts: usize) -> Option<Habit> {
        if b.len() != 16 + (experts + 1) * 4 + 8 || &b[..16] != MAGIC { return None; }
        let (body, s) = b.split_at(b.len() - 8);
        if sum(body).to_le_bytes() != s { return None; }
        let mut v: Vec<f32> = body[16..].chunks_exact(4).map(|x| f32::from_le_bytes(x.try_into().unwrap())).collect();
        if v.iter().any(|x| !x.is_finite() || *x < 0.0) { return None; }
        let uses = v.split_off(1);
        Some(Habit { tokens: v[0], uses })
    }
}
fn sum(b: &[u8]) -> u64 { b.iter().fold(0xCBF2_9CE4_8422_2325, |h, &x| (h ^ x as u64).wrapping_mul(0x100_0000_01B3)) }

/// What the page shows of it, as JSON; empty if nothing is learnt.
pub static SHOWN: Mutex<String> = Mutex::new(String::new());
/// For every layer how many of its experts did half of the work, 80% of it, 95%, and all of it.
fn fire(h: &Habit, layers: usize, experts: usize) -> Vec<[usize; 4]> {
    h.uses[..layers * experts].chunks(experts).map(|l| {
        let mut l: Vec<f32> = l.iter().copied().filter(|&u| u > 0.0).collect();
        l.sort_by(|a, b| b.total_cmp(a));
        let all: f32 = l.iter().sum();
        let mut sum = 0.0;
        let sums: Vec<f32> = l.iter().map(|u| { sum += u; sum }).collect();
        // counts that have faded to less than half a use are as good as none
        [0.5, 0.8, 0.95].map(|p| (sums.partition_point(|&s| s < p * all) + 1).min(l.len())).into_iter().chain([l.partition_point(|&u| u >= 0.5)]).collect::<Vec<_>>().try_into().unwrap()
    }).map(|[a, b, c, d]: [usize; 4]| [a, b, c, d.max(c)]).collect()
}

/// What was known at the start, and where it is noted. `size`: layers, and experts in each. `there`: which part of what earlier chats needed
/// was in memory right after the start, and which part it would have been without them.
pub struct Notes { file: PathBuf, pub before: Habit, noted: Mutex<f32>, size: (usize, usize), there: Option<[f32; 2]> }
impl Notes {
    /// None if the server is not running or does not want it. A file that cannot be read counts as empty: it only costs a little time.
    pub fn open(experts: usize, size: (usize, usize)) -> Option<Notes> {
        if !ON.load(Relaxed) { return None; }
        let model = crate::keep::model_of(&crate::keep::FILES.lock().unwrap()).ok()?;
        Some(Self::at(crate::pins::notes(FOLDER)?.join(format!("{model}.bin")), experts, size))
    }
    fn at(file: PathBuf, experts: usize, size: (usize, usize)) -> Notes {
        let before = std::fs::read(&file).ok().and_then(|b| Habit::parse(&b, experts)).unwrap_or_else(|| Habit::new(experts));
        Notes { file, before, noted: Mutex::new(0.0), size, there: None }
    }
    /// `skips`: which experts stay on the SSD, and which would without what was learnt.
    pub fn begin(&mut self, skips: Option<[&[bool]; 2]>) {
        let n = self.size.0 * self.size.1;
        let all: f32 = self.before.uses[..n].iter().sum();
        self.there = skips.filter(|_| all > 0.0).map(|s| s.map(|s| self.before.uses[..n].iter().zip(s).filter(|x| !x.1).map(|x| x.0).sum::<f32>() / all));
        self.show(&self.before);
    }
    fn show(&self, h: &Habit) { *SHOWN.lock().unwrap() = json(h, self.size, self.there); }
    /// After an answer: `now` is what was counted since the start. The drive is left to another thread.
    pub fn tell(&self, now: &Habit) {
        let mut noted = self.noted.lock().unwrap();
        if now.tokens - *noted < EVERY { return; }
        *noted = now.tokens;
        let (all, file) = (self.before.with(now), self.file.clone());
        self.show(&all);
        std::thread::spawn(move || { let _ = write(&file, &all); });
    }
}
fn json(h: &Habit, size: (usize, usize), there: Option<[f32; 2]>) -> String {
    let fire: Vec<String> = fire(h, size.0, size.1).iter().map(|f| format!("[{},{},{},{}]", f[0], f[1], f[2], f[3])).collect();
    format!("{{\"tokens\":{:.0},\"experts\":{},\"there\":{},\"fire\":[{}]}}", h.tokens, size.1, there.map_or("null".into(), |t| format!("[{:.3},{:.3}]", t[0], t[1])), fire.join(","))
}
/// First under another name, so that nobody ever finds half a file. Without a place to write there is no help, but no harm either.
fn write(file: &Path, h: &Habit) -> std::io::Result<()> {
    static ONE: Mutex<()> = Mutex::new(());
    let _one = ONE.lock().unwrap();
    std::fs::create_dir_all(file.parent().unwrap())?;
    let new = file.with_extension(format!("{}.new", std::process::id()));
    std::fs::File::create(&new).and_then(|mut f| f.write_all(&h.bytes())).and_then(|_| std::fs::rename(&new, file)).inspect_err(|_| { let _ = std::fs::remove_file(&new); })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn some() -> Habit { Habit { tokens: 1000.0, uses: vec![900.0, 0.0, 100.0, 0.0] } }
    #[test] fn counts_change_the_order_but_not_too_much() {
        let usual = [0.1, 0.5, 0.2, -1.0];
        let [near, far] = some().orders(&usual);
        assert!(near[1] > near[0] && near[0] > usual[0], "graphics memory still follows what is built in: {near:?}");
        assert!(far[0] > far[1] && far[0] < 0.9, "RAM follows the counts: {far:?}");
        assert!(near[3] == -1.0 && far[3] == -1.0);
        // a hundred times as many tokens weigh no more than MOST
        let many = Habit { tokens: 100_000.0, uses: some().uses.iter().map(|u| u * 100.0).collect() };
        let few = Habit { tokens: MOST, uses: some().uses.iter().map(|u| u * MOST / 1000.0).collect() };
        for (a, b) in many.orders(&usual).iter().flatten().zip(few.orders(&usual).iter().flatten()) { assert!((a - b).abs() < 1e-4, "{a} {b}"); }
        // nothing counted yet: as built in
        for o in Habit::new(4).orders(&usual) { for (a, b) in o.iter().zip(&usual) { assert!((a - b).abs() < 1e-6); } }
    }
    #[test] fn the_fire_grows_with_what_is_used() {
        // two layers of 256 experts; the last expert belongs to a draft head and is not shown
        let mut h = Habit { tokens: 100.0, uses: vec![0.0; 513] };
        for (i, u) in [(1, 50.0), (7, 30.0), (9, 15.0), (12, 4.0), (13, 0.9), (14, 0.1), (511, 8.0), (512, 100.0)] { h.uses[i] = u; }
        assert_eq!(fire(&h, 2, 256), [[1, 2, 3, 5], [1, 1, 1, 1]]);
        assert_eq!(fire(&Habit::new(512), 2, 256), [[0; 4]; 2]);
        let mut n = Notes { file: PathBuf::new(), before: h, noted: Mutex::new(0.0), size: (2, 256), there: None };
        let (mut a, mut b) = (vec![false; 513], vec![false; 513]);
        (a[511], b[1]) = (true, true);
        n.begin(Some([&a, &b]));
        let [with, without] = n.there.unwrap();
        assert!((with - 100.0 / 108.0).abs() < 1e-5 && (without - 58.0 / 108.0).abs() < 1e-5);
        let j = crate::json::J::parse(&json(&n.before, n.size, n.there)).unwrap();
        assert!(j.get("experts").and_then(crate::json::J::num) == Some(256.0) && j.get("fire").map(|f| f.arr().len()) == Some(2));
    }
    #[test] fn older_counts_fade() {
        let mut h = Habit::new(4);
        for _ in 0..100 { h = h.with(&some()); }
        assert!((h.tokens - MEMORY).abs() < 1.0 && (h.uses[0] / h.tokens - 0.9).abs() < 1e-3);
        for _ in 0..100 { h = h.with(&Habit { tokens: 1000.0, uses: vec![0.0, 1000.0, 0.0, 0.0] }); }
        assert!(h.uses[0] / h.tokens < 0.02 && h.uses[1] / h.tokens > 0.98, "{h:?}");
    }
    #[test] fn damaged_files_count_as_empty() {
        let b = some().bytes();
        assert_eq!(Habit::parse(&b, 4), Some(some()));
        assert_eq!(Habit::parse(&b, 5), None);
        for i in 0..b.len() { let mut x = b.clone(); x[i] ^= 16; assert_eq!(Habit::parse(&x, 4), None, "byte {i}"); assert_eq!(Habit::parse(&b[..i], 4), None); }
        assert_eq!(Habit::parse(&Habit { tokens: f32::NAN, uses: vec![0.0; 4] }.bytes(), 4), None);
        assert_eq!(Habit::parse(&Habit { tokens: 1.0, uses: vec![-1.0; 4] }.bytes(), 4), None);
    }
    #[test] fn a_start_knows_what_was_noted() {
        let d = std::env::temp_dir().join(format!("pyroclast-habit-{}", std::process::id()));
        let file = d.join("model.bin");
        let n = Notes::at(file.clone(), 4, (1, 4));
        assert_eq!(n.before, Habit::new(4));
        n.tell(&Habit { tokens: EVERY - 1.0, uses: vec![1.0; 4] }); // too few
        assert!(*n.noted.lock().unwrap() == 0.0 && !file.exists());
        write(&file, &n.before.with(&some())).unwrap();
        assert_eq!(Notes::at(file.clone(), 4, (1, 4)).before, some());
        write(&file, &some().with(&some())).unwrap(); // over the old one
        assert_eq!(Notes::at(file.clone(), 4, (1, 4)).before.tokens, 2000.0);
        assert_eq!(std::fs::read_dir(&d).unwrap().count(), 1, "nothing is left behind");
        std::fs::remove_dir_all(&d).unwrap();
    }
}
