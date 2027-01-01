// `pyroclast ui`: a page in the browser to start and stop models, change their settings, check the PC and chat. This program only serves
// the page and looks after the engine, which runs as a process of its own (keeper.rs): it loads no model and never touches the card.
//
// The page can start programs and read file names, so nobody else may use it: it listens on 127.0.0.1 only, `allowed` refuses other
// web pages, and models are named by an id from our own scan, never by a path.
mod chats;
mod connect;
mod fetch;
mod hub;
mod insight;
mod jobs;
mod keeper;
mod models;
mod pc;
pub use pc::room;
mod remove;
mod sensors;
mod settings;
mod watch;
mod web;
pub use pc::lan_ips;

use crate::json::{q, J};
use crate::server::{gone, read_request, reason, Request};
use keeper::{Do, Own, Phase, Start};
use std::io::{BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Where the engine listens if nothing else is said, as in `serve`.
const PORTS: [u16; 2] = [8083, 8082];
const PORT: u16 = 8090;

/// What the page remembers: a folder with models that the user named, and the model that ran last (id and name). In ui.json.
#[derive(Default, Clone, PartialEq)]
struct Kept { folder: String, last: (String, String) }
/// The models that were found, and where was looked.
#[derive(Default)]
struct Scan { busy: bool, folders: Vec<PathBuf>, list: Vec<models::Found> }

pub struct Ui {
    port: u16,
    engine: Vec<u16>,
    /// The folder of pyroclast.ps1 and pyroclast.sh, with settings.json and logs.
    root: PathBuf,
    /// --models
    extra: Option<PathBuf>,
    card: Option<pc::Card>,
    keeper: Mutex<Sender<Do>>,
    own: Mutex<Own>, // before `seen`, if both are needed
    seen: Mutex<watch::Seen>,
    scan: Mutex<Scan>,
    kept: Mutex<Kept>,
    asked: Mutex<Option<Instant>>,
    connections: AtomicUsize,
    hub: hub::Hub,
    jobs: jobs::Jobs,
    /// Taken before `scan`, if both are needed.
    link: Mutex<connect::Link>,
}

pub fn run(a: &crate::Args) -> Result<(), String> {
    let port: u16 = a.num("port", PORT)?;
    let engine = match a.str("engine-port") { None => PORTS.to_vec(), Some(p) => p.split(',').map(|p| p.trim().parse().map_err(|_| format!("--engine-port: '{p}' is not a port"))).collect::<Result<_, _>>()? };
    let browser = match a.str("browser").unwrap_or("on") { "on" => true, "off" => false, x => return Err(format!("--browser {x}: it is on or off")) };
    // a script started an engine and wants it to be seen: no second page beside an open one, no window, and this program ends when it is not needed
    let aside = match a.str("aside").unwrap_or("off") { "on" => true, "off" => false, x => return Err(format!("--aside {x}: it is on or off")) };
    let extra = a.str("models").map(|d| std::path::absolute(d).ok().filter(|d| d.is_dir()).ok_or_else(|| format!("--models {d}: there is no such folder"))).transpose()?;
    let url = format!("http://127.0.0.1:{port}");
    let listen = match TcpListener::bind(("127.0.0.1", port)) {
        Ok(l) => l,
        // started a second time: show the page that is there
        Err(_) if there(port).is_some() => {
            let open = aside && there(port).is_some_and(|s| s.contains("\"open\":true"));
            println!("The page is there already: {url}");
            if browser && !open { pc::open(&url); }
            return Ok(());
        }
        Err(e) => return Err(format!("port {port}: {e}\nAnother program uses it. Choose another one with --port N")),
    };
    PAGE.store(port, SeqCst);
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let root = exe.ancestors().find(|d| d.join("pyroclast.ps1").is_file() || d.join("pyroclast.sh").is_file()).or(exe.parent()).unwrap_or(&exe).to_path_buf();
    let (kept, link) = (Kept::load(&root), connect::Link::load(&root));
    let (tx, rx) = channel();
    let ui = Arc::new(Ui { port, engine, root, extra, card: pc::card(), keeper: Mutex::new(tx), own: Mutex::default(), seen: Mutex::default(), scan: Mutex::default(), kept: Mutex::new(kept), asked: Mutex::default(), connections: AtomicUsize::new(0), hub: Default::default(), jobs: Default::default(), link: Mutex::new(link) });
    ui.jobs.load(&ui.root);
    let go = |name: &str, f: Box<dyn FnOnce() + Send>| std::thread::Builder::new().name(name.into()).spawn(f).map(|_| ()).map_err(|e| e.to_string());
    let u = ui.clone(); go("keeper", Box::new(move || keeper::run(&u, rx)))?;
    let u = ui.clone(); go("watch", Box::new(move || watch::run(&u)))?;
    let u = ui.clone(); go("downloads", Box::new(move || jobs::Jobs::run(&u)))?;
    rescan(&ui);
    if aside { let u = ui.clone(); go("aside", Box::new(move || leave(&u)))?; }
    println!("Pyroclast {}: {url}", crate::VERSION);
    if !aside { println!("This window belongs to the page. Closing it (or Ctrl+C) also stops the model that was started there."); }
    if browser && !pc::open(&url) { println!("No browser could be opened. Open the address above yourself."); }
    for s in listen.incoming() {
        let Ok(s) = s else { std::thread::sleep(Duration::from_millis(50)); continue };
        if ui.connections.load(SeqCst) >= 64 { continue; } // dropping it closes it
        ui.connections.fetch_add(1, SeqCst);
        let u = ui.clone();
        if go("http", Box::new(move || { let _ = serve(s, &u); u.connections.fetch_sub(1, SeqCst); })).is_err() { ui.connections.fetch_sub(1, SeqCst); }
    }
    Ok(())
}

/// What our page on a port says, also one from before it knew /api/open.
fn there(port: u16) -> Option<String> { ["/api/open", "/api/state"].iter().find_map(|p| watch::ask(port, p).filter(|s| s.starts_with("{\"ui\":\"pyroclast\""))) }

/// Ends this program when nobody has had the page open for ten minutes, no engine runs and nothing is being downloaded.
fn leave(ui: &Ui) {
    let mut last = Instant::now();
    loop {
        std::thread::sleep(Duration::from_secs(5));
        let needed = watch::open(ui) || ui.jobs.busy() || matches!(ui.own.lock().unwrap().phase, Phase::Loading | Phase::Ready) || ui.seen.lock().unwrap().up;
        if needed { last = Instant::now(); } else if last.elapsed() > Duration::from_secs(600) { std::process::exit(0); }
    }
}

impl Kept {
    fn load(root: &std::path::Path) -> Kept {
        let j = std::fs::read_to_string(root.join("ui.json")).ok().and_then(|t| J::parse(&t).ok()).unwrap_or(J::Null);
        let s = |k: &str| j.get(k).and_then(J::str).unwrap_or("").to_string();
        Kept { folder: s("folder"), last: (s("last_id"), s("last_name")) }
    }
    fn json(&self) -> String { format!("{{\n  \"folder\": {},\n  \"last_id\": {},\n  \"last_name\": {}\n}}", q(&self.folder), q(&self.last.0), q(&self.last.1)) }
}
impl Ui {
    fn remember(&self, change: impl FnOnce(&mut Kept)) {
        let mut k = self.kept.lock().unwrap();
        let before = k.clone();
        change(&mut k);
        if *k != before { let _ = settings::replace(&self.root.join("ui.json"), &k.json()); }
    }
    fn folders(&self) -> Vec<PathBuf> {
        let picked = self.kept.lock().unwrap().folder.clone();
        let mut all = models::usual();
        for f in self.extra.iter().cloned().chain((!picked.is_empty()).then(|| picked.into())) { if !all.contains(&f) { all.push(f); } }
        all
    }
    /// Where downloads go: the folder the user named, else the first of the usual ones, else a new one: beside Pyroclast's folder, as in the
    /// docs, or in it if it holds nothing but the program.
    fn store(&self) -> PathBuf {
        let picked = PathBuf::from(self.kept.lock().unwrap().folder.clone());
        if picked.is_dir() { return picked; }
        if let Some(f) = self.extra.iter().cloned().chain(models::usual()).next() { return f; }
        let beside = if self.root.join("pyroclast.ps1").is_file() || self.root.join("pyroclast.sh").is_file() { self.root.parent() } else { None };
        beside.unwrap_or(&self.root).join("models")
    }
    /// The card's memory and the PC's in GiB, 0 if not known.
    fn sizes(&self) -> (f64, f64) {
        let gib = (1u64 << 30) as f64;
        (self.card.as_ref().map_or(0.0, |c| (c.memory as f64 / gib).round()), pc::total_ram().map_or(0.0, |r| r as f64 / gib))
    }
    fn limits(&self) -> settings::Limits {
        let gib = (1u64 << 30) as f64;
        settings::Limits { cores: match crate::cpu::cores().len() { 0 => 16, n => n }, card: self.card.as_ref().filter(|c| c.memory > 0).map_or(999.0, |c| (c.memory as f64 / gib).round()), ram: pc::total_ram().map_or(999.0, |r| r as f64 / gib) }
    }
    /// Only what the scan found has an id, so nothing else can be started.
    fn found(&self, body: &J) -> Result<models::Found, String> {
        let id = body.get("id").and_then(J::str).unwrap_or("");
        self.scan.lock().unwrap().list.iter().find(|f| f.id == id).cloned().ok_or_else(|| "This model is no longer there. Look for models again.".into())
    }
    /// Whether this model is loaded or being loaded, by this program or by a script.
    fn runs(&self, f: &models::Found) -> bool {
        let mine = { let o = self.own.lock().unwrap(); matches!(o.phase, Phase::Loading | Phase::Ready) && o.what.id == f.id };
        mine || { let s = self.seen.lock().unwrap(); s.theirs().is_some() && s.name == f.name }
    }
    fn look(&self, f: &models::Found) -> remove::Look { let s = self.scan.lock().unwrap(); remove::look(f, &s.list, &s.folders) }
    /// Deletes the files that the page has shown, after ending the engine if it uses them.
    fn delete(&self, b: &J) -> Result<(), String> {
        if self.scan.lock().unwrap().busy { return Err("Pyroclast is still looking for models. Try again in a moment.".into()); }
        let f = self.found(b)?;
        let l = self.look(&f);
        if b.get("ticket").and_then(J::str) != Some(&l.ticket) { return Err("Its files have changed meanwhile, so nothing was deleted. Look at the list again.".into()); }
        if self.jobs.uses(&l.files) { return Err("A part of it is still being downloaded. Pause that download and delete it there.".into()); }
        if self.runs(&f) { self.tell(Do::Stop)?; }
        else if { let s = self.seen.lock().unwrap(); s.up && s.name == f.name } && self.own.lock().unwrap().phase == Phase::None { return Err("It is running, started in another way. Stop it there first.".into()); }
        let folders = self.scan.lock().unwrap().folders.clone();
        let r = l.delete(&folders);
        if r.is_ok() { self.jobs.deleted(&l.files); self.scan.lock().unwrap().list.retain(|x| x.id != f.id); }
        r
    }
    fn tell(&self, what: impl FnOnce(Sender<Result<(), String>>) -> Do) -> Result<(), String> {
        let (tx, rx) = channel();
        let dead = |_| "The engine's keeper has ended. Start this program again.".to_string();
        self.keeper.lock().unwrap().send(what(tx)).map_err(|_| dead(()))?;
        rx.recv().map_err(|_| dead(()))?
    }
    fn start(&self, f: &models::Found, undo: Option<settings::Chosen>) -> Result<(), String> {
        if !f.verdict.ok { return Err(f.verdict.why.clone()); }
        let s = Start { id: f.id.clone(), name: f.name.clone(), model: f.model(), key: f.key().into(), undo };
        self.tell(|t| Do::Start(Box::new(s), t))
    }
}

/// Looks for models in the background. A second one while the first is busy does nothing.
fn rescan(ui: &Arc<Ui>) {
    { let mut s = ui.scan.lock().unwrap(); if s.busy { return; } s.busy = true; }
    let u = ui.clone();
    let work = move || loop {
        let folders = u.folders();
        let list = models::scan(&folders);
        let again = u.folders() != folders; // another folder was named meanwhile
        let mut s = u.scan.lock().unwrap();
        (s.list, s.folders) = (list, folders);
        if !again { s.busy = false; drop(s); connect::sync(&u); return; }
    };
    if std::thread::Builder::new().name("scan".into()).spawn(work).is_err() { ui.scan.lock().unwrap().busy = false; }
}

// ---------------------------------------------------------------- the page and its questions
/// Only this page may ask. A web page elsewhere sends its own Origin with every request that changes something; a name that was pointed at
/// 127.0.0.1 (DNS rebinding) shows in Host. So Host must be this server's address, Origin the same if there is one, and without one
/// nothing can be changed.
fn allowed(q: &Request, port: u16) -> Result<(), &'static str> {
    let host = q.host.to_ascii_lowercase();
    if host != format!("127.0.0.1:{port}") && host != format!("localhost:{port}") { return Err("this address does not belong to Pyroclast's page"); }
    match &q.origin {
        Some(o) if o.to_ascii_lowercase() == format!("http://{host}") => Ok(()),
        None if q.method == "GET" => Ok(()),
        _ => Err("only Pyroclast's own page may do this"),
    }
}

/// A live conversation is a WebSocket to this very server. Not every browser takes `'self'` for that, so its address stands there, too.
static PAGE: std::sync::atomic::AtomicU16 = std::sync::atomic::AtomicU16::new(0);
fn nobody_else() -> String { let p = PAGE.load(SeqCst); NOBODY_ELSE.replace("{LIVE}", &format!(" ws://127.0.0.1:{p} ws://localhost:{p}")) }
const NOBODY_ELSE: &str = "Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'{LIVE}; base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nReferrer-Policy: same-origin\r\nCross-Origin-Resource-Policy: same-origin\r\nCache-Control: no-store\r\n";
fn reply(s: &mut TcpStream, code: u16, kind: &str, body: &str, keep: bool) -> std::io::Result<()> {
    s.write_all(format!("HTTP/1.1 {code} {}\r\nContent-Type: {kind}; charset=utf-8\r\nContent-Length: {}\r\n{}Connection: {}\r\n\r\n{body}", reason(code), body.len(), nobody_else(), if keep { "keep-alive" } else { "close" }).as_bytes())
}
/// The engine inherits the connections that are open when it starts (on Windows), so closing ours would not end them: the page would wait
/// for the end of an answer for ever. Hence the shutdown.
fn serve(s: TcpStream, ui: &Arc<Ui>) -> std::io::Result<()> {
    let end = s.try_clone()?;
    let r = requests(s, ui);
    let _ = end.shutdown(std::net::Shutdown::Write);
    r
}
fn requests(mut s: TcpStream, ui: &Arc<Ui>) -> std::io::Result<()> {
    s.set_nodelay(true)?;
    s.set_read_timeout(Some(Duration::from_secs(60)))?;
    s.set_write_timeout(Some(Duration::from_secs(60)))?;
    let mut r = BufReader::new(s.try_clone()?);
    loop {
        let rq = match read_request(&mut r)? { Ok(q) => q, Err((code, why)) => return reply(&mut s, code, "text/plain", why, false) };
        if let Err(why) = allowed(&rq, ui.port) { return reply(&mut s, 403, "text/plain", why, false); }
        let file = match rq.path.as_str() {
            "/" => Some(("text/html", include_str!("page/index.html"))),
            "/ui.css" => Some(("text/css", include_str!("page/ui.css"))),
            "/ui.js" => Some(("text/javascript", include_str!("page/ui.js"))),
            "/get.js" => Some(("text/javascript", include_str!("page/get.js"))),
            "/live.js" => Some(("text/javascript", include_str!("page/live.js"))),
            "/mic.js" => Some(("text/javascript", include_str!("page/mic.js"))),
            "/chat.js" => Some(("text/javascript", include_str!("page/chat.js"))),
            "/icon.svg" => Some(("image/svg+xml", include_str!("page/icon.svg"))),
            "/makers/deepseek.svg" => Some(("image/svg+xml", include_str!("../../docs/img/makers/deepseek.svg"))),
            "/makers/gemma.svg" => Some(("image/svg+xml", include_str!("../../docs/img/makers/gemma.svg"))),
            "/makers/meta.svg" => Some(("image/svg+xml", include_str!("../../docs/img/makers/meta.svg"))),
            "/makers/mistral.svg" => Some(("image/svg+xml", include_str!("../../docs/img/makers/mistral.svg"))),
            "/makers/qwen.svg" => Some(("image/svg+xml", include_str!("../../docs/img/makers/qwen.svg"))),
            _ => None,
        };
        match (rq.method.as_str(), file) {
            ("GET", Some((kind, text))) => reply(&mut s, 200, kind, text, rq.keep)?,
            ("POST", _) if rq.path == "/api/chat" => return relay(&mut s, &rq.body, ui.engine[0]),
            ("GET", _) if rq.path == "/api/live" => return match may_talk(&rq) {
                Ok(key) => converse(&mut s, &mut r, key, ui.engine[0]),
                Err(why) => reply(&mut s, 403, "text/plain", why, false),
            },
            (m, _) => {
                let (code, body) = match answer(ui, m, &rq.path, &rq.body) { None => (404, "{\"error\":\"not found\"}".to_string()), Some(Ok(b)) => (200, b), Some(Err(e)) => (400, format!("{{\"error\":{}}}", q(&e))) };
                reply(&mut s, code, "application/json", &body, rq.keep)?
            }
        }
        if !rq.keep { return Ok(()); }
    }
}

/// The answers in JSON. None: there is no such question.
fn answer(ui: &Arc<Ui>, method: &str, path: &str, body: &[u8]) -> Option<Result<String, String>> {
    let sent = || std::str::from_utf8(body).map_err(|e| e.to_string()).and_then(J::parse);
    let done = |r: Result<(), String>| r.map(|_| "{}".to_string());
    Some(match (method, path) {
        ("GET", "/api/state") => Ok(watch::state(ui)),
        ("POST", "/api/closed") => { *ui.asked.lock().unwrap() = None; Ok("{}".into()) }
        ("GET", "/api/open") => Ok(format!("{{\"ui\":\"pyroclast\",\"open\":{}}}", watch::open(ui))),
        ("GET", "/api/models") => {
            let speeds = watch::speeds(ui);
            let (picked, sizes) = (ui.kept.lock().unwrap().folder.clone(), ui.sizes());
            let s = ui.scan.lock().unwrap();
            let folders: Vec<String> = s.folders.iter().map(|f| format!("{{\"path\":{},\"picked\":{},\"there\":{}}}", q(&f.to_string_lossy()), !picked.is_empty() && *f == PathBuf::from(&picked), f.is_dir())).collect();
            let list: Vec<String> = s.list.iter().map(|f| f.json(&settings::load(&ui.root, f.key()), speeds.get(&f.name).and_then(|s| s.write).map(|w| w.1), sizes)).collect();
            Ok(format!("{{\"busy\":{},\"folders\":[{}],\"models\":[{}]}}", s.busy, folders.join(","), list.join(",")))
        }
        ("GET", "/api/get") => {
            let ((card, ram), store) = (ui.sizes(), ui.store());
            Ok(format!("{{\"offers\":{},\"jobs\":{},\"folder\":{},\"room\":{},\"curl\":{},\"card\":{card}}}", hub::Hub::offers(card, ram), ui.jobs.json(), q(&store.to_string_lossy()), hub::room(&store).map_or("null".into(), |r| r.to_string()), fetch::there()))
        }
        ("GET", "/api/get/jobs") => Ok(ui.jobs.json()),
        ("POST", "/api/get/search") => sent().and_then(|b| { let (card, ram) = ui.sizes(); ui.hub.search(&b, card, ram) }),
        ("POST", "/api/get/project") => sent().and_then(|b| { let (card, ram) = ui.sizes(); ui.hub.project(&b, card, ram) }),
        ("POST", "/api/get/plan") => sent().and_then(|b| { let (card, ram) = ui.sizes(); ui.hub.plan(&b, &ui.store(), card, ram) }),
        ("POST", "/api/get/start") => done(sent().and_then(|b| ui.hub.planned(&b)).and_then(|p| ui.jobs.add(&ui.root, p))),
        ("POST", "/api/get/change") => done(sent().and_then(|b| ui.jobs.change(&ui.root, &b))),
        ("GET", "/api/options") => Ok(settings::options(&ui.limits())),
        ("GET", "/api/checks") => Ok(format!("[{}]", pc::checks(&ui.folders(), &ui.store()).iter().map(|c| c.json()).collect::<Vec<_>>().join(","))),
        ("GET", "/api/opencode") => Ok(connect::state(ui)),
        ("POST", "/api/opencode") => done(sent().and_then(|b| connect::switch(ui, b.get("on").is_some_and(J::is_true)))),
        ("GET", "/api/network") => Ok(format!("{{\"ips\":[{}]}}", pc::lan_ips().iter().map(|ip| q(&ip.to_string())).collect::<Vec<_>>().join(","))),
        ("GET", "/api/log") => { let l = |n: &str| keeper::tail(&ui.root, n, 200).iter().map(|x| q(x)).collect::<Vec<_>>().join(","); Ok(format!("{{\"engine\":[{}],\"server\":[{}]}}", l("engine.log"), l("server.log"))) }
        ("POST", "/api/web/search") => sent().and_then(|b| web::search(&b)),
        ("POST", "/api/web/open") => sent().and_then(|b| web::open(&b)),
        ("GET", "/api/chats") => Ok(chats::list(&ui.root)),
        ("POST", "/api/chats/open") => sent().and_then(|b| chats::open(&ui.root, &b)),
        ("POST", "/api/chats/save") => done(sent().and_then(|b| chats::save(&ui.root, &b))),
        ("POST", "/api/chats/delete") => done(sent().and_then(|b| chats::delete(&ui.root, &b))),
        ("POST", "/api/start") => done(sent().and_then(|b| ui.found(&b)).and_then(|f| ui.start(&f, None))),
        ("POST", "/api/stop") => done(ui.tell(Do::Stop)),
        ("POST", "/api/models/look") => sent().and_then(|b| ui.found(&b)).map(|f| ui.look(&f).json(ui.runs(&f))),
        ("POST", "/api/models/delete") => done(sent().and_then(|b| { let r = ui.delete(&b); rescan(ui); r })),
        ("POST", "/api/scan") => { rescan(ui); Ok("{}".into()) }
        ("POST", "/api/folder") => done(sent().and_then(|b| {
            let path = b.get("path").and_then(J::str).unwrap_or("").trim().trim_matches('"').to_string();
            if !path.is_empty() && !(PathBuf::from(&path).is_absolute() && PathBuf::from(&path).is_dir()) { return Err("There is no such folder. Write the whole path, as the address bar of the file manager shows it.".into()); }
            ui.remember(|k| k.folder = path);
            rescan(ui);
            Ok(())
        })),
        ("POST", "/api/settings") => done(sent().and_then(|b| {
            let f = ui.found(&b)?;
            let old = settings::load(&ui.root, f.key());
            let new = settings::check(b.get("values").unwrap_or(&J::Null), f.verdict.kind.who(), &old, &ui.limits())?;
            settings::save(&ui.root, f.key(), &new)?;
            if b.get("restart").is_some_and(J::is_true) && ui.runs(&f) { ui.start(&f, Some(old)) } else { Ok(()) }
        })),
        ("POST", "/api/lan") => done(sent().and_then(|b| {
            let f = ui.found(&b)?;
            let on = b.get("on").is_some_and(J::is_true);
            let s = J::parse(&watch::state(ui)).unwrap_or(J::Null);
            // a running model is switched at once; what is saved counts for the next start. It is always asked, whatever this page
            // last heard from it: a port must never stay open behind a page that says "Off".
            match s.get("engine").and_then(J::str) {
                Some("loading") => return Err("Wait for the model to finish loading.".into()),
                Some("ready") if !s.get("own").is_some_and(J::is_true) => return Err("This model was started by another program.".into()),
                Some("ready") => watch::set_lan(ui, on)?,
                _ => {}
            }
            settings::set_lan(&ui.root, f.key(), on)
        })),
        _ => return None,
    })
}

/// Hands a chat request to the engine and its answer back as it comes. If the page goes away, so does the request.
fn relay(s: &mut TcpStream, body: &[u8], port: u16) -> std::io::Result<()> {
    let Some(mut e) = watch::connect(port) else { return reply(s, 503, "application/json", "{\"error\":\"No model is running.\"}", false) };
    e.write_all(format!("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).as_bytes())?;
    e.write_all(body)?;
    e.set_read_timeout(Some(Duration::from_millis(250)))?;
    let mut b = [0u8; 16 << 10];
    loop {
        match e.read(&mut b) {
            Ok(0) => return Ok(()),
            Ok(n) => s.write_all(&b[..n])?,
            Err(x) if matches!(x.kind(), std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut) => if gone(s) { return Ok(()); },
            Err(x) => return Err(x),
        }
    }
}

/// A WebSocket begins with a GET, but it starts something: so here the page has to say who it is, which a browser always does. `allowed` has
/// seen before that the answer is right.
fn may_talk(q: &Request) -> Result<&str, &'static str> {
    if q.origin.is_none() { return Err("only Pyroclast's own page may do this"); }
    q.upgrade.as_deref().filter(|k| k.len() == 24 && k.bytes().all(|b| b.is_ascii_alphanumeric() || b"+/=".contains(&b))).ok_or("this is a WebSocket")
}
/// Hands a live conversation to the engine's /v1/realtime and back, as it comes. If one side ends, so does the other. A browser does not tell
/// its page why a WebSocket was refused, so a refusal goes there as the conversation's first and last message.
fn converse(s: &mut TcpStream, r: &mut BufReader<TcpStream>, key: &str, port: u16) -> std::io::Result<()> {
    use crate::socket;
    let refuse = |s: &mut TcpStream, why: &str| {
        s.write_all(format!("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {}\r\n\r\n", socket::accept(key)).as_bytes())?;
        socket::text(s, &format!("{{\"type\":\"session.closed\",\"reason\":\"refused\",\"diagnostic\":{{\"message\":{}}}}}", q(why)))?;
        socket::close(s, 1000)
    };
    let Some(mut e) = watch::connect(port) else { return refuse(s, "No model is running.") };
    e.set_nodelay(true)?;
    for t in [&*s, &e] { t.set_read_timeout(Some(SILENT))?; t.set_write_timeout(Some(SILENT))?; }
    e.write_all(format!("GET /v1/realtime HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: {key}\r\n\r\n").as_bytes())?;
    let mut from = BufReader::new(e.try_clone()?);
    let mut head = String::new();
    while !head.ends_with("\r\n\r\n") { if head.len() > 16 << 10 || std::io::BufRead::read_line(&mut from.by_ref().take(4 << 10), &mut head)? == 0 { return refuse(s, "The model did not answer."); } }
    if !head.starts_with("HTTP/1.1 101 ") {
        let mut b = String::new();
        let _ = from.take(64 << 10).read_to_string(&mut b);
        let why = J::parse(&b).ok().and_then(|j| j.get("error").and_then(|e| e.get("message").or(Some(e))).and_then(J::str).map(str::to_string));
        return refuse(s, &why.unwrap_or("The model refused.".into()));
    }
    s.write_all(head.as_bytes())?;
    let mut back = s.try_clone()?;
    std::thread::scope(|t| {
        t.spawn(|| { let _ = std::io::copy(&mut from, &mut back); let _ = back.shutdown(std::net::Shutdown::Write); });
        let _ = std::io::copy(r, &mut e);
        let _ = e.shutdown(std::net::Shutdown::Write);
        // what the page has sent meanwhile is read, or Windows would throw away the engine's last words on their way there
        let (since, _) = (Instant::now(), r.get_ref().set_read_timeout(Some(Duration::from_millis(500))));
        while since.elapsed() < Duration::from_secs(2) && matches!(r.read(&mut [0; 16 << 10]), Ok(1..)) {}
    });
    Ok(())
}
/// In a live conversation both sides say something all the time. Who is silent for so long has gone.
const SILENT: Duration = Duration::from_secs(40);

#[cfg(test)]
mod tests {
    use super::*;
    fn ask(method: &str, host: &str, origin: Option<&str>) -> bool { allowed(&Request { method: method.into(), path: "/".into(), query: String::new(), origin: origin.map(|o| o.into()), host: host.into(), upgrade: None, keep: true, body: vec![] }, 8090).is_ok() }

    #[test] fn only_the_own_page() {
        for h in ["127.0.0.1:8090", "localhost:8090", "LOCALHOST:8090"] { assert!(ask("GET", h, None), "{h}"); }
        for h in ["", "127.0.0.1", "127.0.0.1:8091", "evil.example:8090", "127.0.0.1.evil.example:8090", "localhost.evil.example:8090", "192.168.1.5:8090", "[::1]:8090"] { assert!(!ask("GET", h, None), "{h}"); }
        for (h, o) in [("127.0.0.1:8090", "http://127.0.0.1:8090"), ("localhost:8090", "http://localhost:8090")] { assert!(ask("POST", h, Some(o)) && ask("GET", h, Some(o)), "{o}"); }
        assert!(!ask("POST", "127.0.0.1:8090", None)); // a browser always says where a POST comes from
        for o in ["null", "https://evil.example", "http://127.0.0.1", "http://127.0.0.1:3000", "https://127.0.0.1:8090", "http://localhost:8090", "http://127.0.0.1:8090.evil.example", ""] {
            assert!(!ask("POST", "127.0.0.1:8090", Some(o)) && !ask("GET", "127.0.0.1:8090", Some(o)), "{o}");
        }
        assert!(!ask("OPTIONS", "127.0.0.1:8090", None));
    }
    /// The page over there and the engine here, both made by hand.
    #[test] fn hands_a_live_conversation_on() {
        use crate::socket::{self, Message, Reader};
        const KEY: &str = "dGhlIHNhbXBsZSBub25jZQ==";
        let pair = || { let l = TcpListener::bind("127.0.0.1:0").unwrap(); let c = TcpStream::connect(l.local_addr().unwrap()).unwrap(); c.set_read_timeout(Some(Duration::from_secs(10))).unwrap(); (c, l.accept().unwrap().0) };
        let talk = |port: u16| { let (c, mut s) = pair(); (c, std::thread::spawn(move || { let mut r = BufReader::new(s.try_clone().unwrap()); let _ = converse(&mut s, &mut r, KEY, port); })) };
        let head = |r: &mut BufReader<TcpStream>| { let mut h = String::new(); while !h.ends_with("\r\n\r\n") { assert!(std::io::BufRead::read_line(r, &mut h).unwrap() > 0); } h };
        // what a server says is not masked
        let said = |r: &mut BufReader<TcpStream>| -> Option<String> {
            let mut h = [0u8; 2];
            r.read_exact(&mut h).ok().filter(|_| h[0] == 0x81)?;
            let n = match h[1] { 126 => { let mut b = [0; 2]; r.read_exact(&mut b).ok()?; u16::from_be_bytes(b) as u64 } 127 => { let mut b = [0; 8]; r.read_exact(&mut b).ok()?; u64::from_be_bytes(b) } n => n as u64 };
            let mut s = String::new();
            r.take(n).read_to_string(&mut s).ok().map(|_| s)
        };
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        // an engine that takes the call, repeats the first message and hangs up after the second
        let engine = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut r = BufReader::new(s.try_clone().unwrap());
            let q = read_request(&mut r).unwrap().ok().unwrap();
            assert!((q.path.as_str(), q.upgrade.as_deref(), &q.origin) == ("/v1/realtime", Some(KEY), &None));
            s.write_all(format!("HTTP/1.1 101 Switching Protocols\r\nSec-WebSocket-Accept: {}\r\n\r\n", socket::accept(KEY)).as_bytes()).unwrap();
            let mut w = Reader::new(r, 1 << 20);
            let Ok(Ok(Message::Text(t))) = w.next() else { panic!() };
            socket::text(&mut s, &t).unwrap();
            let _ = w.next();
            drop(s);
            // and one that refuses
            let (mut s, _) = l.accept().unwrap();
            let _ = read_request(&mut BufReader::new(s.try_clone().unwrap())).unwrap();
            let b = r#"{"error":{"message":"another live conversation is going on"}}"#;
            s.write_all(format!("HTTP/1.1 503 Service Unavailable\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}", b.len()).as_bytes()).unwrap();
        });
        let (mut c, t) = talk(port);
        let long = "a".repeat(100_000);
        c.write_all(&socket::masked(0x81, long.as_bytes())).unwrap();
        let mut r = BufReader::new(c.try_clone().unwrap());
        assert!(head(&mut r).starts_with("HTTP/1.1 101 "));
        assert_eq!(said(&mut r), Some(long));
        c.write_all(&socket::masked(0x81, b"bye")).unwrap();
        assert_eq!(said(&mut r), None); // the engine has gone, so has this
        drop((r, c));
        t.join().unwrap();
        for (port, why) in [(port, "another live"), (1, "No model")] {
            let (c, t) = talk(port);
            let mut r = BufReader::new(c);
            assert!(head(&mut r).contains(&socket::accept(KEY)));
            assert!(said(&mut r).is_some_and(|x| x.contains("session.closed") && x.contains(why)), "{why}");
            drop(r);
            t.join().unwrap();
        }
        engine.join().unwrap();
    }
    #[test] fn only_the_page_may_talk() {
        let q = |origin: Option<&str>, key: Option<&str>| Request { method: "GET".into(), path: "/api/live".into(), query: String::new(), origin: origin.map(|o| o.into()), host: "127.0.0.1:8090".into(), upgrade: key.map(|k| k.into()), keep: true, body: vec![] };
        let (own, key) = (Some("http://127.0.0.1:8090"), Some("dGhlIHNhbXBsZSBub25jZQ=="));
        assert!(may_talk(&q(own, key)).is_ok());
        for (o, k) in [(None, key), (own, None), (own, Some("")), (own, Some("dGhlIHNhbXBsZSBub25jZQ==\r\nX: y"))] { assert!(may_talk(&q(o, k)).is_err(), "{o:?} {k:?}"); }
        for o in ["http://evil.example", "null", "http://127.0.0.1:8091", "http://localhost:8090"] { assert!(allowed(&q(Some(o), key), 8090).is_err(), "{o}"); }
        PAGE.store(8090, SeqCst);
        assert!(nobody_else().contains("connect-src 'self' ws://127.0.0.1:8090 ws://localhost:8090; base-uri") && !nobody_else().contains("blob:") && !nobody_else().contains('{'));
    }
    #[test] fn starts_only_what_was_found() {
        let (tx, _rx) = channel();
        let verdict = models::Verdict { kind: models::Kind::Muse, ok: false, why: "no".into(), detail: String::new() };
        let one = models::Found { id: "00ff".into(), file: "m.gguf".into(), parts: vec![("m.gguf".into(), 1)], name: "m".into(), title: "m".into(), quant: String::new(), bits: None, bytes: 1, known: None, pictures: false, live: false, verdict };
        let root = std::env::temp_dir().join(format!("pyroclast-ui-{}-none", std::process::id()));
        let ui = Arc::new(Ui { port: 1, engine: vec![1], root, extra: None, card: None, keeper: Mutex::new(tx), own: Mutex::default(), seen: Mutex::default(), scan: Mutex::new(Scan { list: vec![one], ..Scan::default() }), kept: Mutex::default(), asked: Mutex::default(), connections: AtomicUsize::new(0), hub: Default::default(), jobs: Default::default(), link: Mutex::default() });
        let start = |b: &str| answer(&ui, "POST", "/api/start", b.as_bytes()).unwrap().unwrap_err();
        for b in [r#"{"id":"C:\\Windows\\notepad.exe"}"#, r#"{"id":"m.gguf"}"#, r#"{"id":"../m"}"#, r#"{"id":""}"#, r#"{"path":"m.gguf"}"#, "{}"] { assert!(start(b).contains("no longer there"), "{b}"); }
        assert_eq!(start(r#"{"id":"00ff"}"#), "no"); // found, but it cannot run
        // nothing is deleted without the list that was shown
        let delete = |b: &str| ui.delete(&J::parse(b).unwrap()).unwrap_err();
        for b in [r#"{"id":"m.gguf"}"#, r#"{"id":"C:\\Windows\\notepad.exe"}"#, "{}"] { assert!(delete(b).contains("no longer there"), "{b}"); }
        for b in [r#"{"id":"00ff"}"#, r#"{"id":"00ff","ticket":""}"#, r#"{"id":"00ff","ticket":"0000000000000000"}"#] { assert!(delete(b).contains("nothing was deleted"), "{b}"); }
        assert!(answer(&ui, "POST", "/api/folder", br#"{"path":"models"}"#).unwrap().is_err()); // no relative paths
        assert!(answer(&ui, "GET", "/api/start", b"{}").is_none() && answer(&ui, "GET", "/ui.json", b"").is_none());
    }
}
