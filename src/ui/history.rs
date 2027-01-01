// What a model has done on this PC so far, over all its runs: where the time went and how much of the hardware it used. One entry for every
// model in logs/history.json. From it the page says what limits the speed: on average, not in this very moment.
use super::sensors::Now;
use crate::json::J;

/// What /stats says of the engine's work since its start, see `Shared::work` in server.rs, and the GB/s it has measured: from RAM to the
/// processor and from RAM to the card, 0 if not known.
#[derive(Clone, Copy, Default, PartialEq, Debug)]
pub struct Counted { read: [f64; 2], work: [f64; 15], paths: [f64; 2] }
impl Counted {
    /// None from engines that do not count it yet.
    pub fn of(stats: &J) -> Option<Counted> {
        let list = |k: &str| stats.get(k).map(|a| a.arr().iter().filter_map(J::num).collect::<Vec<f64>>());
        Some(Counted { read: list("read")?.try_into().ok()?, work: list("work")?.try_into().ok()?, paths: list("paths")?.try_into().ok()? })
    }
}
/// How busy the card and its memory are, in percent, and its clock in MHz: sums, and the seconds in which the sensor said something.
const SENSORS: [&str; 3] = ["card", "memory", "clock"];
type Mean = [f64; 2];

/// `read` and `write`: tokens and seconds. `parts`: seconds of writing in which the card worked alone, in which the processor calculated
/// experts from RAM, in which both waited for the SSD, and between two passes. `steps`: passes, experts looked up, those not on the card, guesses.
/// `bytes`: that the processor read from RAM while writing, that went to the card while writing and while reading, and that came from there. `busy`: while it read
/// and while it wrote. `clock`: the highest one seen.
#[derive(Clone, Default, PartialEq, Debug)]
pub struct History { since: f64, read: [f64; 2], write: [f64; 2], parts: [f64; 4], steps: [f64; 4], bytes: [f64; 5], paths: [f64; 2], busy: [[Mean; 3]; 2], clock: f64, last: Option<Counted> }
impl History {
    pub fn from(j: &J) -> History {
        fn list<const N: usize>(j: Option<&J>) -> [f64; N] { j.and_then(|a| a.arr().iter().map(|x| x.num().filter(|n| n.is_finite() && *n >= 0.0)).collect::<Option<Vec<_>>>()?.try_into().ok()).unwrap_or([0.0; N]) }
        let one = |k: &str| j.get(k).and_then(J::num).filter(|n| n.is_finite() && *n >= 0.0).unwrap_or(0.0);
        let busy = |k: &str| { let b = j.get(k); SENSORS.map(|s| list(b.and_then(|b| b.get(s)))) };
        History { since: one("since"), read: list(j.get("read")), write: list(j.get("write")), parts: list(j.get("parts")), steps: list(j.get("steps")), bytes: list(j.get("bytes")), paths: list(j.get("paths")), busy: [busy("reading"), busy("writing")], clock: one("clock"), last: None }
    }
    pub fn json(&self) -> String {
        let list = |l: &[f64]| format!("[{}]", l.iter().map(|x| format!("{x:.3}")).collect::<Vec<_>>().join(","));
        let busy = |b: &[Mean; 3]| format!("{{{}}}", SENSORS.iter().zip(b).map(|(s, m)| format!("\"{s}\":{}", list(m))).collect::<Vec<_>>().join(","));
        let lists = [("read", &self.read[..]), ("write", &self.write), ("parts", &self.parts), ("steps", &self.steps), ("bytes", &self.bytes), ("paths", &self.paths)].map(|(k, l)| format!("\"{k}\":{}", list(l))).join(",");
        format!("{{\"since\":{:.0},{lists},\"reading\":{},\"writing\":{},\"clock\":{:.0}}}", self.since, busy(&self.busy[0]), busy(&self.busy[1]), self.clock)
    }
    /// Adds what was done since the last look. The first look at an engine only says where it stands: what it did before may be in here already.
    pub fn count(&mut self, c: Counted, now: f64) -> bool {
        self.paths = c.paths;
        let Some(b) = self.last.replace(c) else { return false };
        // smaller than before: an engine that has just begun
        let b = if c.read[0] < b.read[0] || c.work[0] < b.work[0] { Counted::default() } else { b };
        if (b.read, b.work) == (c.read, c.work) { return false; }
        if self.since == 0.0 { self.since = now; }
        let work: [f64; 15] = std::array::from_fn(|i| (c.work[i] - b.work[i]).max(0.0));
        let add = |to: &mut [f64], new: &[f64], by: f64| for (t, n) in to.iter_mut().zip(new) { *t += n * by; };
        self.read[0] += (c.read[0] - b.read[0]).max(0.0);
        self.read[1] += (c.read[1] - b.read[1]).max(0.0) / 1e3;
        self.write[0] += work[0];
        self.write[1] += work[1] / 1e3;
        add(&mut self.parts, &work[2..6], 1e-3);
        add(&mut self.steps, &[work[6], work[7], work[8], work[14]], 1.0);
        add(&mut self.bytes, &work[9..14], 1.0);
        true
    }
    /// What the sensors said during `seconds` in which it was reading or writing.
    pub fn sense(&mut self, n: &Now, writing: bool, seconds: f64) {
        for (m, x) in self.busy[writing as usize].iter_mut().zip([n.load, n.memory, n.clock]) { if let Some(x) = x { m[0] += x as f64 * seconds; m[1] += seconds; } }
        self.clock = self.clock.max(n.clock.unwrap_or(0) as f64);
    }
    /// Another run of the engine begins to count at 0.
    pub fn pause(&mut self) { self.last = None; }

    /// GB/s from RAM: to the processor while writing, to the card while writing and while reading, and from there. Over all of that time, because the
    /// processor reads ahead while the card still works.
    fn flows(&self) -> [Option<f64>; 5] {
        let per = |bytes: f64, seconds: f64| (bytes > 0.0 && seconds > 0.0).then(|| bytes / seconds / 1e9);
        [per(self.bytes[0], self.write[1]), per(self.bytes[1], self.write[1]), per(self.bytes[2], self.read[1]), per(self.bytes[3], self.write[1]), per(self.bytes[4], self.read[1])]
    }
    /// For the page: averages, those of the sensors and of the way to the card while writing and while reading. null is what is not known.
    pub fn page(&self) -> String {
        let one = |x: Option<f64>| x.filter(|x| x.is_finite()).map_or("null".into(), |x| format!("{x:.4}"));
        let some = |x: f64| one(Some(x).filter(|x| *x > 0.0));
        let ratio = |a: f64, b: f64| (b > 0.0).then(|| a / b);
        let busy = SENSORS.iter().enumerate().map(|(i, s)| { let [r, w] = [0, 1].map(|k| one(ratio(self.busy[k][i][0], self.busy[k][i][1]))); format!("\"{s}\":[{w},{r}]") }).collect::<Vec<_>>().join(",");
        let [ram, writing, reading, wrote, read] = self.flows().map(one);
        format!("{{\"since\":{:.0},\"read\":{:.0},\"write\":{:.0},\"parts\":[{}],\"step\":{},\"hit\":{},{busy},\"ram\":{ram},\"bus\":[{writing},{reading}],\"back\":[{wrote},{read}],\"guesses\":{},\"most\":{{\"clock\":{},\"ram\":{},\"bus\":{}}}}}", self.since, self.read[0], self.write[0],
            self.parts.map(|p| format!("{:.4}", ratio(1e3 * p, self.write[0]).unwrap_or(0.0))).join(","), one(ratio(self.write[0], self.steps[0])), one(ratio(self.steps[2], self.steps[1]).map(|c| 1.0 - c)), some(ratio(self.steps[3], self.write[1]).unwrap_or(0.0)), some(self.clock), some(self.paths[0]), some(self.paths[1]))
    }
    /// Seconds of writing by what they went into, see `parts`. None before the first answer.
    pub fn parts(&self) -> Option<[f64; 4]> { (self.write[0] >= 20.0).then_some(self.parts) }
}

/// Which component holds up the writing: the one that most of the time goes into (its place in `History::parts`), in words, and what would help.
pub fn limit(parts: [f64; 4]) -> (usize, &'static str, String) {
    const NAMES: [&str; 4] = ["Your graphics card", "Your processor and RAM", "Your SSD", "Choosing the words"];
    const HELP: [&str; 4] = ["What helps: a faster card.",
        "They work on the parts of the model that do not fit on the card. What helps: a smaller file of the model, a card with more memory, or faster RAM.",
        "Parts of the model fit neither on the card nor into RAM and have to be fetched. What helps: more RAM, or a smaller file of the model.",
        "No part of your PC: Pyroclast picks the words and guesses the next ones between two steps. This is normal for models that fit on the card."];
    // a model without experts: its parts are not measured, and nothing but the card works on it
    if parts.iter().sum::<f64>() <= 0.0 { return (0, NAMES[0], "The whole model lies on the card, and its memory is read for every step. What helps: a card with faster memory.".into()); }
    let mut order = [0, 1, 2, 3];
    order.sort_by(|&a, &b| parts[b].total_cmp(&parts[a]));
    let [first, second, ..] = order;
    // two that take about the same: then it is not one of them alone
    let close = if parts[second] >= 0.75 * parts[first] { format!(" Close behind: {}.", ["the graphics card", "the processor and RAM", "the SSD", "choosing the words"][second]) } else { String::new() };
    (first, NAMES[first], format!("{}{close}", HELP[first]))
}

#[cfg(test)]
mod tests {
    use super::*;
    fn at(read: [f64; 2], work: [f64; 15]) -> Counted { Counted { read, work, paths: [80.0, 26.0] } }
    fn list(j: &J, k: &str) -> Vec<Option<f64>> { j.get(k).unwrap().arr().iter().map(J::num).collect() }
    #[test] fn adds_up_over_several_runs() {
        let mut h = History::default();
        // an engine that has worked before this page was opened: that is not counted, it may be in the file
        let old = at([5000.0, 1000.0], [100.0, 500.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
        assert!(!h.count(old, 7.0) && !h.count(old, 8.0) && h.parts().is_none());
        assert!(h.count(at([7000.0, 1500.0], [300.0, 1500.0, 600.0, 300.0, 0.0, 100.0, 80.0, 1000.0, 100.0, 21e9, 4e9, 10e9, 2e9, 1e9, 160.0]), 9.0));
        assert_eq!((h.since, h.read, h.write, h.steps), (9.0, [2000.0, 0.5], [200.0, 1.0], [80.0, 1000.0, 100.0, 160.0]));
        assert_eq!(h.flows().map(|x| x.unwrap().round()), [21.0, 4.0, 20.0, 2.0, 2.0]);
        // a new one: it counts from 0 again
        assert!(h.count(at([10.0, 10.0], [100.0, 250.0, 200.0, 50.0, 0.0, 0.0, 20.0, 100.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), 10.0));
        assert_eq!((h.since, h.read[0], h.write), (9.0, 2010.0, [300.0, 1.25]));
        h.pause();
        assert!(!h.count(at([500.0, 10.0], [500.0; 15]), 11.0) && h.write[0] == 300.0);
        // and it is the same after the file
        h.sense(&Now { load: Some(80), clock: Some(3000), ..Now::default() }, true, 2.0);
        h.sense(&Now { load: Some(90), clock: Some(3100), ..Now::default() }, true, 2.0);
        let mut again = History::from(&J::parse(&h.json()).unwrap());
        for (a, b) in again.parts.iter().zip(h.parts) { assert!((a - b).abs() < 1e-3); }
        again.parts = h.parts;
        assert_eq!(again, History { last: None, ..h.clone() });
        let p = J::parse(&again.page()).unwrap();
        assert_eq!((list(&p, "card"), list(&p, "memory"), list(&p, "clock")), (vec![Some(85.0), None], vec![None, None], vec![Some(3050.0), None]));
        let most = p.get("most").unwrap();
        assert_eq!(["clock", "ram", "bus"].map(|k| most.get(k).and_then(J::num)), [Some(3100.0), Some(80.0), Some(26.0)]);
        assert_eq!((p.get("step").and_then(J::num), p.get("write").and_then(J::num)), (Some(3.0), Some(300.0)));
    }
    #[test] fn a_damaged_file_is_an_empty_history() {
        for t in ["null", "[]", "{}", r#"{"read":[1],"write":"x","parts":[1,2,3,-4],"since":"y","clock":-1,"writing":{"card":[1]}}"#] { assert_eq!(History::from(&J::parse(t).unwrap()), History::default(), "{t}"); }
        J::parse(&History::default().page()).unwrap();
    }
    #[test] fn says_what_limits_it() {
        let at = |parts: [f64; 4]| limit(parts).0;
        assert_eq!([at([4.0, 0.3, 0.0, 0.6]), at([2.1, 2.2, 0.0, 1.6]), at([1.0, 1.0, 1.9, 0.1]), at([1.0, 0.1, 0.0, 1.9]), at([0.0; 4])], [0, 1, 2, 3, 0]);
        assert!(limit([2.0, 1.9, 0.0, 0.4]).2.ends_with("Close behind: the processor and RAM.") && !limit([4.0, 1.0, 0.0, 0.4]).2.contains("Close"));
        assert!(History::default().parts().is_none());
    }
}
