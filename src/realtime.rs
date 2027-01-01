// Live conversations over a WebSocket, GET /v1/realtime: the messages of the authors' own server (llama.cpp-omni, tools/server/protocol.cpp), and one more
// to interrupt an answer. One conversation at a time. A connection has three threads: this one reads, one writes, and the engine's own thread calculates.
//
//   client: session.init {payload: {mode, system_prompt, use_tts, voice: {ref_audio}, config}}, then again and again input.append {input: {audio, video_frames,
//           force_listen, input_id}}, response.cancel, session.close. Sound is base64 of 32 bit floats, 16,000 a second, in pieces of any length.
//   server: session.created, response.output.delta {kind: "listen" | "text" | "audio"} and response.done for every second of an answer, session.closed.
//           Sound is the same with 24,000 a second.
//   with tools (payload.tools, or fc_duplex): the client also sends input.tool_result (or .delta and .done) and input.standalone_event; the server also
//           response.think.begin, .delta, .end, response.tool_call.begin, .delta, .done, and response.non_spoken.end as the last event of every second;
//           response.warning if something is wrong with a result. The client runs the tools, this program never does.
use crate::json::{q, J};
use crate::minicpm::duplex::{prologue, prologue_tools, Dialogue, Manner, Second, SYSTEM};
use crate::minicpm::tools::{self, Close, Deed, Silent, Tools};
use crate::minicpm::voice::talk::Talker;
use crate::picture::{base64, open, to_base64, Picture};
use crate::run::Engine;
use crate::socket::{self, Message, Reader};
use crate::tok::Tokenizer;
use std::io::Read;
use std::net::{Shutdown, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::mpsc::{channel, Receiver, RecvTimeoutError, Sender};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Bytes of a message at most: a second of sound takes 85 KB, a frame of a film as much again or ten times that.
const LONGEST: usize = 16 << 20;
/// A client that says nothing for so long has gone.
const IDLE: Duration = Duration::from_secs(30);
/// So long a client may take to say what it wants.
const FIRST: Duration = Duration::from_secs(10);
/// So long a client has to take leave.
const LAST: Duration = Duration::from_millis(500);
const CLOSED: &str = "{\"type\":\"session.closed\"";
/// Seconds of sound that may wait. The engine is several times as fast as time, so that it catches up; more than this is no conversation.
const BEHIND: usize = 10;
/// Tokens of context of a conversation: eight minutes of uninterrupted speech, or three with a picture every second. Then the oldest are forgotten.
const CONTEXT: usize = 16384;
/// With tools: how long a second may take before the silent slot is put off to the next one, and the same when seconds are waiting already.
const ENOUGH: Duration = Duration::from_millis(850);
const HURRY: Duration = Duration::from_millis(500);

/// What a client asks for at the beginning.
pub struct Init { manner: Manner, system: String, sample: Option<Vec<f32>>, aloud: bool, context: usize, tools: Option<Silent>, /// with tools: what stands behind the recording of a voice
    behind: String }
/// What it sends then, and how to reach it.
pub enum Input { Sound(Vec<f32>, String), Frame(Picture), Quiet, Cancel, /// what a tool has found out: its call, and the text
    Found(String, String), /// something the model ought to know
    News(String) }
pub struct Call { init: Init, input: Receiver<Input>, out: Sender<String>, stop: Arc<AtomicBool>, id: String }

fn floats(s: &str) -> Result<Vec<f32>, String> {
    let b = base64(s.rsplit_once(',').map_or(s, |x| x.1)).map_err(|_| "the sound's base64 text is damaged".to_string())?;
    if b.len() % 4 != 0 { return Err("sound comes as 32 bit floats".into()); }
    let v: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
    if v.iter().any(|x| !x.is_finite()) { return Err("the sound holds something that is no number".into()); }
    Ok(v.into_iter().map(|x| x.clamp(-1.0, 1.0)).collect())
}
/// A string, or one in an object under one of the names that clients use.
fn within<'a>(j: Option<&'a J>, names: &[&str]) -> Option<&'a str> { let j = j?; j.str().or_else(|| names.iter().find_map(|n| j.get(n)?.str())).filter(|s| !s.is_empty()) }
fn init(j: &J) -> Result<Init, String> {
    if j.get("type").and_then(J::str) != Some("session.init") { return Err("the first message has to be session.init".into()); }
    let none = J::Obj(vec![]);
    let p = j.get("payload").unwrap_or(&none);
    if let Some(m) = p.get("mode").and_then(J::str).filter(|m| *m != "full_duplex") { return Err(format!("mode '{m}': only full_duplex; for turns there is /v1/chat/completions")); }
    let c = p.get("config").unwrap_or(&none);
    // tools: a list of functions, here or in `system` beside its parts, as at the authors' server; `fc_duplex` alone: without any, but with thoughts and events
    let parts = p.get("system").filter(|s| matches!(s, J::Obj(_)));
    let list = parts.and_then(|s| s.get("tools")).or(p.get("tools")).filter(|t| !matches!(t, J::Null));
    let with = parts.is_some() || p.get("fc_duplex").is_some_and(|x| x.is_true()) || list.is_some_and(|l| !matches!(l, J::Arr(a) if a.is_empty()));
    let mut d = Manner::default();
    if with { d.steps = 25; }
    let num = |k: &str, d: f64, min: f64, max: f64| match c.get(k) { None | Some(J::Null) => Ok(d), Some(v) => v.num().filter(|x| (min..=max).contains(x)).ok_or(format!("config.{k} must be a number from {min} to {max}")) };
    let manner = Manner {
        temp: num("temperature", d.temp as f64, 0.0, 2.0)? as f32, top_k: num("top_k", d.top_k as f64, 1.0, 1000.0)? as usize, top_p: num("top_p", d.top_p as f64, 0.0, 1.0)? as f32,
        again: num("text_repetition_penalty", d.again as f64, 0.5, 2.0)? as f32, window: num("text_repetition_window_size", d.window as f64, 0.0, 4096.0)? as usize,
        bar: num("speak_threshold", d.bar as f64, 0.0, 1.0)? as f32, steps: num("max_new_speak_tokens_per_chunk", d.steps as f64, 2.0, d.steps as f64)? as usize, seed: num("seed", rand(), 0.0, 9e15)? as u64,
    };
    let manner = if with && c.get("decode_mode").and_then(J::str) == Some("greedy") { Manner { temp: 0.0, ..manner } } else { manner };
    let tools = if with {
        let mut q = Silent::new(Tools::new(list.unwrap_or(&J::Arr(vec![])))?);
        q.steps = [num("non_spoken_budget_while_listening", tools::STEPS[0] as f64, 1.0, 100.0)? as usize, num("non_spoken_budget_while_speaking", tools::STEPS[1] as f64, 1.0, 100.0)? as usize];
        Some(q)
    } else { None };
    let mut system = p.get("system_prompt").or(p.get("instructions")).and_then(J::str).unwrap_or(if with { "" } else { SYSTEM }).to_string();
    let mut sample = within(p.get("voice"), &["ref_audio", "ref_audio_base64"]).or(p.get("ref_audio_base64").and_then(J::str)).map(floats).transpose()?;
    let mut behind = String::new();
    for s in parts.and_then(|s| s.get("segments")).map_or(&[][..], J::arr) {
        match s.get("kind").and_then(J::str) {
            Some("text") => { let t = s.get("text").and_then(J::str).ok_or("a part of the system prompt without its text")?; if sample.is_some() { &mut behind } else { &mut system }.push_str(t); }
            Some("audio") if sample.is_none() => {
                let b = within(s.get("audio"), &["data", "base64", "audio_base64", "wav_base64"]).ok_or("a part of the system prompt without its sound")?;
                let b = base64(b.rsplit_once(',').map_or(b, |x| x.1)).map_err(|_| "the sound's base64 text is damaged")?;
                sample = Some(crate::minicpm::sound::open(&b)?);
            }
            Some("audio") => return Err("one recording in the system prompt is enough".into()),
            _ => return Err("the parts of the system prompt are of the kind text or audio".into()),
        }
    }
    let most = if with { 65536 } else { 16384 };
    if system.len() + behind.len() > most { return Err(format!("the system prompt is longer than {} KB", most / 1024)); }
    if sample.as_ref().is_some_and(|s| s.len() > 30 * 16000) { return Err("voice.ref_audio: 30 seconds are enough".into()); }
    Ok(Init { manner, system, sample, aloud: p.get("use_tts").is_none_or(|x| x.is_true()), context: num("context_max_tokens", CONTEXT as f64, 1024.0, 262144.0)? as usize, tools, behind })
}
fn rand() -> f64 { std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| (d.as_nanos() % (1 << 50)) as f64) }

fn now() -> f64 { std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map_or(0.0, |d| d.as_secs_f64()) }
fn event(kind: &str, id: &str, more: &str) -> String { format!("{{\"type\":{},\"session_id\":{},{more}\"server_send_ts\":{:.4}}}", q(kind), q(id), now()) }
fn closed(id: &str, why: &str, what: &str) -> String { event("session.closed", id, &format!("\"reason\":{},{}", q(why), if what.is_empty() { String::new() } else { format!("\"diagnostic\":{{\"message\":{}}},", q(what)) })) }

/// Speaks with one client from the handshake to the end. `start` hands the conversation to the engine; false: it cannot. `may`: whether this client may still
/// use the server; the user can take that back at any time.
pub fn serve(s: &TcpStream, r: impl Read, key: &str, more: &str, id: String, may: impl Fn() -> bool, start: impl FnOnce(Call) -> bool) -> std::io::Result<()> {
    let mut w = s.try_clone()?;
    std::io::Write::write_all(&mut w, format!("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {}\r\n{more}\r\n", socket::accept(key)).as_bytes())?;
    let mut r = Reader::new(r, LONGEST);
    // what the client has sent meanwhile is read before the connection goes, or Windows would throw away what it has not read yet
    let end = |w: &mut TcpStream, r: &mut Reader<_>, last: Option<String>, why: u16| {
        if let Some(l) = last { let _ = socket::text(w, &l); }
        let _ = socket::close(w, why);
        let _ = s.shutdown(Shutdown::Write);
        let (t, _) = (Instant::now(), s.set_read_timeout(Some(LAST)));
        while t.elapsed() < LAST && matches!(r.next(), Ok(Ok(_))) {}
    };
    // the first message. Until it comes, nobody else can use the engine: that is no time to wait long
    s.set_read_timeout(Some(FIRST))?;
    let first = loop {
        match r.next()? {
            Ok(Message::Text(t)) => break J::parse(&t).and_then(|j| init(&j)),
            Ok(Message::Ping(b)) => socket::pong(&mut w, &b)?,
            Ok(Message::Pong) => {}
            Ok(Message::Close(_)) => { end(&mut w, &mut r, None, socket::DONE); return Ok(()); }
            Ok(Message::Binary(_)) => break Err("messages are JSON".into()),
            Err(f) => { end(&mut w, &mut r, None, f.0); return Ok(()); }
        }
    };
    let init = match first { Ok(i) => i, Err(e) => { end(&mut w, &mut r, Some(closed(&id, "invalid_init", &e)), socket::DONE); return Ok(()); } };
    s.set_read_timeout(Some(IDLE * 2))?;
    let (out, letters) = channel::<String>();
    let (to, input) = channel();
    let stop = Arc::new(AtomicBool::new(false));
    let pings = Arc::new(std::sync::Mutex::new(Vec::<Vec<u8>>::new()));
    std::thread::scope(|scope| {
        let mine = pings.clone();
        // it ends with the first `session.closed`, whoever says it, and closes the connection: the reader wakes up from that
        let writer = std::thread::Builder::new().name("live out".into()).spawn_scoped(scope, move || {
            let mut fine = true;
            for l in letters {
                for b in std::mem::take(&mut *mine.lock().unwrap()) { fine &= socket::pong(&mut w, &b).is_ok(); }
                if fine && !l.is_empty() { fine = socket::text(&mut w, &l).is_ok(); }
                if !fine || l.starts_with(CLOSED) { break; }
            }
            let _ = socket::close(&mut w, socket::DONE);
            let _ = w.shutdown(Shutdown::Write);
            std::thread::sleep(LAST);
            let _ = w.shutdown(Shutdown::Both);
        });
        if writer.is_err() || !start(Call { init, input, out: out.clone(), stop: stop.clone(), id: id.clone() }) { let _ = out.send(closed(&id, "engine_error", "the engine has stopped")); return; }
        let (mut out, mut pieces) = (Some(out), vec![]);
        let why = loop {
            let m = match r.next() { Ok(Ok(m)) => m, Ok(Err(f)) => break Some(("bad_message", format!("WebSocket error {}", f.0))), Err(_) => break None };
            if !may() { break Some(("forbidden", "LAN access is off".into())); }
            let t = match m { Message::Text(t) => t, Message::Ping(b) => { pings.lock().unwrap().push(b); let _ = out.as_ref().unwrap().send(String::new()); continue; } Message::Pong => continue, Message::Close(_) => break None, Message::Binary(_) => break Some(("bad_message", "messages are JSON".into())) };
            match hear(&t, &stop, &mut pieces) {
                Ok(Heard::Input(v)) => if v.into_iter().any(|i| to.send(i).is_err()) { break None; }, // the engine has ended it
                Ok(Heard::Close) => break None,
                Err(e) => break Some(("bad_message", e)),
            }
        };
        stop.store(true, SeqCst); // whatever is being said just now is for nobody
        if let Some((why, what)) = why { let _ = out.as_ref().unwrap().send(closed(&id, why, &what)); }
        drop(to);
        out.take();
    });
    Ok(())
}
enum Heard { Input(Vec<Input>), Close }
/// `pieces`: results that come bit by bit, and their calls.
fn hear(t: &str, stop: &AtomicBool, pieces: &mut Vec<(String, String)>) -> Result<Heard, String> {
    let j = J::parse(t)?;
    let text = |k: &str| match j.get(k) { Some(J::Str(s)) => Ok(s.clone()), Some(v) => Ok(v.python()), None => Err(format!("no '{k}'")) };
    let call = || j.get("tool_call_id").and_then(J::str).map(String::from).ok_or("a result without its tool_call_id");
    match j.get("type").and_then(J::str) {
        Some("input.tool_result" | "tool_result") => Ok(Heard::Input(vec![Input::Found(call()?, text("content")?)])),
        Some("input.tool_result.delta" | "tool_result.delta") => {
            let (id, more) = (call()?, text("delta")?);
            if pieces.iter().map(|p| p.1.len()).sum::<usize>() + more.len() > 1 << 20 { return Err("results of more than 1 MB".into()); }
            match pieces.iter_mut().find(|p| p.0 == id) { Some(p) => p.1 += &more, None => pieces.push((id, more)) }
            Ok(Heard::Input(vec![]))
        }
        Some("input.tool_result.done" | "tool_result.done") => {
            let id = call()?;
            let i = pieces.iter().position(|p| p.0 == id).ok_or_else(|| format!("nothing of the result of '{id}' has come"))?;
            Ok(Heard::Input(vec![Input::Found(id, pieces.swap_remove(i).1)]))
        }
        Some("input.standalone_event" | "standalone_event") => Ok(Heard::Input(vec![Input::News(text("content")?)])),
        Some("input.append") => {
            let i = j.get("input").ok_or("input.append without an input")?;
            if let Some(n) = i.get("sample_rate").and_then(J::num).filter(|n| *n != 16000.0) { return Err(format!("sample_rate {n}: this model hears 16000 samples a second")); }
            let mut v = vec![];
            for f in ["video_frames", "frame_base64_list", "frames"].iter().filter_map(|k| i.get(k)).flat_map(|f| f.arr()).take(1) {
                let f = within(Some(f), &["data", "base64", "image_base64"]).ok_or("a frame without a picture")?;
                let b = base64(f.rsplit_once(',').map_or(f, |x| x.1)).map_err(|_| "the frame's base64 text is damaged")?;
                v.push(Input::Frame(Picture::frame(0, &open(&b)?)?));
            }
            if i.get("force_listen").or(i.get("hints").and_then(|h| h.get("force_listen"))).is_some_and(|x| x.is_true()) { v.push(Input::Quiet); }
            let sound = within(i.get("audio"), &["data", "base64", "audio_base64", "audio_data"]).or_else(|| i.get("audio_base64").or(i.get("audio_data")).and_then(J::str));
            if let Some(s) = sound { v.push(Input::Sound(floats(s)?, i.get("input_id").and_then(J::str).unwrap_or("").into())); }
            if v.is_empty() { return Err("input.append without sound".into()); }
            Ok(Heard::Input(v))
        }
        Some("response.cancel") => { stop.store(true, SeqCst); Ok(Heard::Input(vec![Input::Cancel])) }
        Some("session.close") => Ok(Heard::Close),
        x => Err(format!("unknown message type '{}'", x.unwrap_or(""))),
    }
}

/// The engine's side of it, on the engine's own thread. Returns seconds heard and why it ended.
pub fn converse(e: &mut dyn Engine, mut v: Option<&mut Talker>, eyes: Option<&Path>, sees: bool, tk: &Tokenizer, c: Call) -> (usize, String) {
    let Call { init, input, out, stop, id } = c;
    if !init.aloud { v = None; }
    let mut n = 0;
    let r = live(e, &mut v, eyes, sees, tk, init, &input, &out, stop, &id, &mut n);
    if let Some(l) = e.live() { l.live_end(); }
    e.overhear(0);
    if let Some(v) = v { v.hush(); }
    match r {
        Ok(()) => { let _ = out.send(closed(&id, "client_closed", "")); (n, "the client left".into()) }
        Err((why, what)) => { let _ = out.send(closed(&id, why, &what)); (n, what) }
    }
}
#[allow(clippy::too_many_arguments)]
fn live(e: &mut dyn Engine, v: &mut Option<&mut Talker>, eyes: Option<&Path>, sees: bool, tk: &Tokenizer, init: Init, input: &Receiver<Input>, out: &Sender<String>, stop: Arc<AtomicBool>, id: &str, n: &mut usize) -> Result<(), (&'static str, String)> {
    let t = Instant::now();
    let failed = |x: String| ("engine_error", x);
    if let Some(v) = v { e.overhear(v.ring()); }
    let sample = init.sample.map(|s| Picture::sound(hash(&s), &s)).transpose().map_err(|x| ("invalid_init", x))?.map(Arc::new);
    let mut d = Dialogue::new(init.manner);
    d.stop = stop.clone();
    // the memory for a frame is held for the whole conversation
    let frame = if sees { Some(Picture::largest_frame().map_err(failed)?) } else { None };
    let start = match &init.tools {
        None => prologue(tk, &init.system, sample.as_deref()),
        Some(q) => prologue_tools(tk, if init.system.is_empty() && init.behind.is_empty() { tools::system(sees, sample.is_some()) } else { init.system }.as_str(), sample.as_deref(), &init.behind, &q.tools),
    };
    d.silent = init.tools;
    let held = d.begin(e, eyes, start, sample, init.context, frame.as_ref()).map_err(failed)?;
    println!("  it holds {:.2} GiB of VRAM", held as f64 / (1u64 << 30) as f64);
    let _ = out.send(event("session.created", id, &format!("\"mode\":\"full_duplex\",\"input_sample_rate\":16000,\"output_sample_rate\":24000,\"vision\":{sees},\"speech\":{},\"tools\":{},\"metrics\":{{\"prefill_ms\":{:.1}}},", v.is_some(), d.silent.is_some(), t.elapsed().as_secs_f64() * 1000.0)));
    let (mut picture, mut name, mut answers, mut last) = (None, String::new(), 0usize, false);
    let most = frame.as_ref().map_or(0, |f| f.tokens());
    loop {
        let mut next = match input.recv_timeout(IDLE) { Ok(i) => Some(i), Err(RecvTimeoutError::Disconnected) => return Ok(()), Err(_) => return Err(("idle", format!("nothing was heard for {} seconds", IDLE.as_secs()))) };
        loop {
            while let Some(i) = next {
                match i {
                    Input::Sound(s, i) => { d.hear(&s); name = i; }
                    Input::Quiet => stop.store(true, SeqCst),
                    // `stop` was set at once; said here, it comes behind the last of what was said before
                    Input::Cancel => { last = false; let _ = out.send(event("response.done", id, "\"reason\":\"cancelled\",\"text\":\"\",\"audio\":null,\"end_of_turn\":true,")); }
                    Input::Frame(_) if !sees => return Err(("no_vision", "there is no picture reader: start the server with the model's vision file".into())),
                    Input::Frame(p) if p.tokens() > most => return Err(("bad_message", "this frame has an unusual shape: send one that is at most four times as wide as high".into())),
                    Input::Frame(p) => picture = Some(p),
                    // a mistake with a tool is no reason to stop talking
                    Input::Found(..) | Input::News(_) => {
                        let most = e.live().map_or(0, |l| d.longest(l));
                        let r = match (&mut d.silent, &i) { (Some(q), Input::Found(id, t)) => q.result(id, t, tk, most), (Some(q), Input::News(t)) => q.event(t, tk, most), _ => Err("this conversation has no tools".into()) };
                        if let Err(x) = r { let _ = out.send(event("response.warning", id, &format!("\"code\":\"tool_result_error\",\"message\":{},", q(&x)))); }
                    }
                }
                next = input.try_recv().ok();
            }
            if d.waiting() > BEHIND { return Err(("too_fast", format!("more than {BEHIND} seconds of sound are waiting: send it as fast as it is spoken"))); }
            let began = Instant::now();
            let Some(s) = d.second(e, v.as_deref_mut(), picture.take_if(|_| d.waiting() > 0).as_ref(), tk).map_err(failed)? else { break };
            // an answer that has just begun, or goes on
            if s.speaks && !last { answers += 1; }
            tell(out, id, answers, *n, &name, &s);
            last = s.speaks && !s.over;
            // what it does without a word comes behind what it says, and has only the time that is left
            let until = began + if d.waiting() > 0 { HURRY } else { ENOUGH };
            let silent = d.quiet(e, tk, Some(until), &mut |x| { let _ = out.send(deed(id, *n, x)); }).map_err(failed)?;
            if let Some(x) = silent {
                let why = match x.close { Close::Nothing => "no_action", Close::Done => "eos", Close::Later => "budget_reached" };
                let _ = out.send(event("response.non_spoken.end", id, &format!("\"unit_index\":{},\"reason\":\"{why}\",\"metrics\":{{\"n_tokens\":{},\"generate_ms\":{:.1},\"wall_clock_ms\":{:.1}}},", *n, x.steps.len(), x.ms, began.elapsed().as_secs_f64() * 1000.0)));
            }
            *n += 1;
            next = match input.try_recv() { Ok(i) => Some(i), Err(std::sync::mpsc::TryRecvError::Disconnected) => return Ok(()), Err(_) => None };
        }
    }
}
fn hash(s: &[f32]) -> u64 { use std::hash::{Hash, Hasher}; let mut h = std::collections::hash_map::DefaultHasher::new(); for x in s { x.to_bits().hash(&mut h); } h.finish() }
/// Something that happened in the silent slot, as an event of the authors' server.
fn deed(id: &str, unit: usize, d: Deed) -> String {
    let steps = |t: &str| format!("\"steps\":[{{\"kind\":\"text\",\"text\":{}}}],", q(t));
    let (kind, more) = match d {
        Deed::Thinks => ("response.think.begin", String::new()),
        Deed::Thought(t) => ("response.think.delta", steps(&t)),
        Deed::ThoughtOver(t) => ("response.think.end", format!("\"full_text\":{},", q(&t))),
        Deed::Calls(c) => ("response.tool_call.begin", format!("\"tool_call_id\":{},", q(&c))),
        Deed::Calling(c, t) => ("response.tool_call.delta", format!("\"tool_call_id\":{},{}", q(&c), steps(&t))),
        Deed::Called(c, t, r) => ("response.tool_call.done", format!("\"tool_call_id\":{},\"full_text\":{},{},", q(&c), q(&t), match r { Ok((n, a)) => format!("\"call\":{{\"name\":{},\"arguments\":{}}}", q(&n), a.python()), Err(e) => format!("\"error\":{}", q(&e)) })),
    };
    event(kind, id, &format!("\"unit_index\":{unit},{more}"))
}
/// What came of a second, as events.
fn tell(out: &Sender<String>, id: &str, answer: usize, unit: usize, name: &str, s: &Second) {
    let m = &s.ms;
    let of = format!("{}\"unit_index\":{unit},\"metrics\":{{\"backend\":\"pyroclast\",\"kv_cache_length\":{},\"prefill_ms\":{:.1},\"generate_ms\":{:.1},\"wall_clock_ms\":{:.1},\"cost_llm_ms\":{:.1},\"cost_tts_ms\":{:.1},\"cost_audio_ms\":{:.1},\"cost_vision_ms\":{:.1},\"n_tokens\":{},\"n_tts_tokens\":{},\"p_speak\":{:.4},\"forgotten_tokens\":{}}},",
        if name.is_empty() { String::new() } else { format!("\"input_id\":{},", q(name)) }, s.tokens, m.read, m.write, m.all, m.read + m.write, m.say, m.hear, m.see, s.words.len(), s.sounds, s.chance, s.forgot);
    let delta = |kind: &str, more: String| { let _ = out.send(event("response.output.delta", id, &format!("\"kind\":\"{kind}\",{}{more}{of}", if kind == "listen" { String::new() } else { format!("\"response_id\":\"{id}-{answer}\",") }))); };
    if !s.speaks { return delta("listen", String::new()); }
    if !s.text.is_empty() { delta("text", format!("\"text\":{},", q(&s.text))); }
    if !s.sound.is_empty() { delta("audio", format!("\"audio\":\"{}\",", to_base64(&s.sound.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()))); }
    let _ = out.send(event("response.done", id, &format!("\"response_id\":\"{id}-{answer}\",\"reason\":\"turn_end\",\"end_of_turn\":{},\"text\":{},\"audio\":null,{of}", s.over, q(&s.text))));
}

#[cfg(test)]
mod tests {
    use super::*;
    fn j(s: &str) -> J { J::parse(s).unwrap() }
    fn sound(v: &[f32]) -> String { to_base64(&v.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>()) }
    #[test] fn beginnings() {
        let i = init(&j(r#"{"type":"session.init"}"#)).unwrap_or_else(|e| panic!("{e}"));
        assert!(i.aloud && i.sample.is_none() && i.system == SYSTEM && i.manner.bar == 0.3 && i.context == CONTEXT);
        let i = init(&j(&format!(r#"{{"type":"session.init","payload":{{"mode":"full_duplex","instructions":"Be brief.","use_tts":false,"voice":{{"ref_audio":"{}"}},"config":{{"temperature":0,"speak_threshold":0.5,"seed":7,"unknown":1}}}}}}"#, sound(&[0.5, -2.0])))).unwrap_or_else(|e| panic!("{e}"));
        assert!(!i.aloud && i.sample == Some(vec![0.5, -1.0]) && i.system == "Be brief." && (i.manner.temp, i.manner.bar, i.manner.seed) == (0.0, 0.5, 7));
        let i = init(&j(r#"{"type":"session.init","payload":{"tools":[{"type":"function","function":{"name":"clock"}}],"system_prompt":"Hi","config":{"decode_mode":"greedy","non_spoken_budget_while_speaking":9}}}"#)).unwrap_or_else(|e| panic!("{e}"));
        assert!(i.system == "Hi" && (i.manner.temp, i.manner.steps) == (0.0, 25) && i.tools.as_ref().unwrap().steps == [45, 9]);
        let i = init(&j(r#"{"type":"session.init","payload":{"fc_duplex":true,"system":{"segments":[{"kind":"text","text":"a"},{"kind":"text","text":"b"}],"tools":[]}}}"#)).unwrap_or_else(|e| panic!("{e}"));
        assert!(i.system == "ab" && i.tools.is_some());
        assert!(init(&j(r#"{"type":"session.init","payload":{"tools":[]}}"#)).unwrap_or_else(|e| panic!("{e}")).tools.is_none());
        for (s, what) in [(r#"{"type":"input.append"}"#, "session.init"), (r#"{"type":"session.init","payload":{"mode":"turn_based"}}"#, "turn_based"), (r#"{"type":"session.init","payload":{"tools":[{}]}}"#, "tool"), (r#"{"type":"session.init","payload":{"system":{"segments":[{"kind":"smell"}]}}}"#, "text or audio"), (r#"{"type":"session.init","payload":{"config":{"top_p":3}}}"#, "top_p"), (r#"{"type":"session.init","payload":{"config":{"temperature":"hot"}}}"#, "temperature"), (r#"{"type":"session.init","payload":{"voice":{"ref_audio":"AAA="}}}"#, "floats")] {
            let e = init(&j(s)).err().unwrap_or_default();
            assert!(e.contains(what), "{s}: {e}");
        }
    }
    #[test] fn inputs() {
        let stop = AtomicBool::new(false);
        let bits = std::cell::RefCell::new(vec![]);
        let n = |s: &str| match hear(s, &stop, &mut bits.borrow_mut()) { Ok(Heard::Input(v)) => Ok(v.iter().map(|i| match i { Input::Sound(s, id) => format!("{} {id}", s.len()), Input::Frame(_) => "frame".into(), Input::Quiet => "quiet".into(), Input::Cancel => "cancel".into(), Input::Found(c, t) => format!("{c}: {t}"), Input::News(t) => t.clone() }).collect::<Vec<_>>().join(", ")), Ok(_) => Ok("other".into()), Err(e) => Err(e) };
        let a = sound(&[0.0; 3]);
        assert_eq!(n(&format!(r#"{{"type":"input.append","input":{{"audio":"{a}","input_id":"x1"}}}}"#)), Ok("3 x1".into()));
        assert_eq!(n(&format!(r#"{{"type":"input.append","input":{{"audio":{{"data":"data:audio/pcm;base64,{a}"}},"force_listen":true}}}}"#)), Ok("quiet, 3 ".into()));
        assert_eq!(n(&format!(r#"{{"type":"input.append","input":{{"audio_base64":"{a}"}}}}"#)), Ok("3 ".into()));
        assert_eq!(n(r#"{"type":"input.tool_result","tool_call_id":"c1","content":{"a":[1,null]}}"#), Ok("c1: {\"a\": [1, null]}".into()));
        for (t, o) in [("delta\",\"delta\":\"ab", ""), ("delta\",\"delta\":\"c", ""), ("done", "c2: abc")] { assert_eq!(n(&format!(r#"{{"tool_call_id":"c2","type":"input.tool_result.{t}"}}"#)), Ok(o.into())); }
        assert!(n(r#"{"type":"input.tool_result.done","tool_call_id":"c2"}"#).is_err() && n(r#"{"type":"input.tool_result","content":"x"}"#).is_err());
        assert_eq!(n(r#"{"type":"input.standalone_event","content":"rain"}"#), Ok("rain".into()));
        assert!(!stop.load(SeqCst));
        assert_eq!(n(r#"{"type":"response.cancel"}"#), Ok("cancel".into()));
        assert!(stop.load(SeqCst));
        for s in [r#"{"type":"input.append","input":{}}"#, r#"{"type":"input.append"}"#, r#"{"type":"what"}"#, "{", r#"{"type":"input.append","input":{"audio":"AAA="}}"#, r#"{"type":"input.append","input":{"audio":"AADAfw=="}}"#, r#"{"type":"input.append","input":{"video_frames":["AAAA"]}}"#, &format!(r#"{{"type":"input.append","input":{{"audio":"{a}","sample_rate":48000}}}}"#)] { assert!(n(s).is_err(), "{s}"); }
    }
    #[test] fn events_are_json() {
        let (out, got) = channel();
        let s = Second { speaks: true, text: "a \"b\"".into(), sound: vec![0.5; 2], over: true, ..Second::default() };
        tell(&out, "live-1", 3, 7, "in", &s);
        tell(&out, "live-1", 3, 8, "", &Second::default());
        drop(out);
        let v: Vec<J> = got.iter().map(|l| j(&l)).collect();
        let kinds: Vec<_> = v.iter().map(|e| (e.get("type").and_then(J::str).unwrap().to_string(), e.get("kind").and_then(J::str).unwrap_or("").to_string())).collect();
        assert_eq!(kinds, [("response.output.delta", "text"), ("response.output.delta", "audio"), ("response.done", ""), ("response.output.delta", "listen")].map(|x| (x.0.to_string(), x.1.to_string())));
        assert_eq!(v[0].get("text").and_then(J::str), Some("a \"b\""));
        assert_eq!(floats(v[1].get("audio").and_then(J::str).unwrap()), Ok(vec![0.5; 2]));
        assert_eq!((v[2].get("response_id").and_then(J::str), v[2].get("input_id").and_then(J::str)), (Some("live-1-3"), Some("in")));
        for d in [Deed::Thinks, Deed::Thought("\"".into()), Deed::ThoughtOver("\n".into()), Deed::Calls("c".into()), Deed::Calling("c".into(), "<".into()), Deed::Called("c".into(), "x".into(), Err("\"".into()))] { assert!(J::parse(&deed("live-1", 3, d)).is_ok()); }
        let e = j(&deed("live-1", 3, Deed::Called("c".into(), "x".into(), Ok(("f".into(), j(r#"{"a":"\"","b":2}"#))))));
        assert_eq!((e.get("type").and_then(J::str), e.get("call").and_then(|c| c.get("arguments")).and_then(|a| a.get("a")).and_then(J::str)), (Some("response.tool_call.done"), Some("\"")));
        assert!(closed("a", "b", "").starts_with(CLOSED) && J::parse(&closed("a", "b", "c \"d\"")).is_ok() && J::parse(&closed("a", "b", "")).is_ok());
    }
}
