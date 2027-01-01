// `pyroclast ui`: a page in the browser to start and stop models, change their settings, check the PC and chat. This program only serves
// the page and looks after the engine, which runs as a process of its own (keeper.rs): it loads no model and never touches the card.
//
// The page can start programs and read file names, so nobody else may use it: it listens on 127.0.0.1 only, `allowed` refuses other
// web pages, and models are named by an id from our own scan, never by a path.
//
// `pyroclast serve --ui` (`front`) is the same page on the server's own address and port, on a network too if --bind says so. This program
// then answers for both: what belongs to the page itself, everything else through the engine, which is a process of its own here too and
// listens on a port that only this PC reaches. So address and page stay when a model is changed, stopped or ends with an error. With
// --api-key both ask for the key: the page once (login.rs), the API with every request.
mod chats;
mod connect;
mod fetch;
mod history;
mod hub;
mod insight;
mod jobs;
mod keeper;
mod login;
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
use crate::key::Key;
use crate::server::{self, at_home, gone, read_request, reason, Request};
use keeper::{Do, Own, Phase, Start};
use std::io::{BufReader, Read, Write};
use std::net::{IpAddr, Ipv4Addr, SocketAddr, TcpListener, TcpStream};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst};
use std::sync::mpsc::{channel, Sender};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Where the engine listens if nothing else is said, as in `serve`.
const PORTS: [u16; 2] = [8083, 8082];
const PORT: u16 = 8090;
/// With `serve --ui`: from here on a free port is looked for, for the engine. Below those that systems give to outgoing connections.
const INNER: u16 = 18083;

/// Tells the files of the page apart from those of another version: a page that was left open over an update loads itself anew.
fn files() -> u64 {
    static MARK: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MARK.get_or_init(|| {
        use std::hash::{DefaultHasher, Hash, Hasher};
        let mut h = DefaultHasher::new();
        [include_str!("page/index.html"), include_str!("page/ui.css"), include_str!("page/ui.js"), include_str!("page/get.js"), include_str!("page/live.js"), include_str!("page/mic.js"), include_str!("page/chat.js")].hash(&mut h);
        h.finish()
    })
}
/// What the page remembers: a folder with models that the user named, and the model that ran last (id and name). In ui.json.
#[derive(Default, Clone, PartialEq)]
struct Kept { folder: String, last: (String, String) }
/// The models that were found, and where was looked.
#[derive(Default)]
struct Scan { busy: bool, folders: Vec<PathBuf>, list: Vec<models::Found> }

/// Who may open the page. `Here`: only this PC, on this port. `Served`: whoever reaches the server (serve --ui).
enum Door { Here(u16), Served(Served) }
/// The page on the server's address: under an address, a name that the user trusts (--hosts) or the one from Tailscale. `lan`, `open`: as in the server
/// itself, whose own doors stay shut here, or there would be a way past this program. `login`: only with --api-key.
struct Served { hosts: Vec<String>, https: Option<String>, ports: Vec<u16>, open: AtomicBool, lan: Option<Mutex<server::Lan>>, login: Option<login::Login> }
impl Served {
    fn new(hosts: Vec<String>, https: Option<String>, ports: &[u16], open: bool, key: bool) -> Served {
        Served { hosts, https, ports: ports.to_vec(), open: AtomicBool::new(open), lan: (!open).then(Mutex::default), login: key.then(|| login::Login::new(ports[0])) }
    }
}
/// What others can do on this address.
const CAN: &str = "use the model and read its answers, and on the page start, stop and delete models, download others and read the chats that are kept here";
/// What followed `serve --ui`: the options for the engine, and the id of the model they were meant for.
#[derive(Default)]
struct Typed { id: String, options: Vec<(String, String)> }

pub struct Ui {
    door: Door,
    /// Where we find the engine, on this PC.
    engine: Vec<u16>,
    /// Where other programs on this PC find it: host and port.
    api: String,
    /// --api-key: what the engine wants to see, and with `serve --ui` this program too.
    key: Option<Key>,
    typed: Typed,
    /// The folder of pyroclast.ps1 and pyroclast.sh, with settings.json and logs.
    root: PathBuf,
    /// --models
    extra: Option<PathBuf>,
    /// The folder of the model that followed `serve --ui`.
    beside: Option<PathBuf>,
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
    let extra = extra(a)?;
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
    let api = format!("127.0.0.1:{}", engine[0]);
    let ui = begin(Door::Here(port), engine, api, Key::of(a)?, Typed::default(), extra, None)?;
    if aside { let u = ui.clone(); go("aside", move || leave(&u))?; }
    println!("Pyroclast {}: {url}", crate::VERSION);
    if !aside { println!("This window belongs to the page. Closing it (or Ctrl+C) also stops the model that was started there."); }
    if browser && !pc::open(&url) { println!("No browser could be opened. Open the address above yourself."); }
    accept(&ui, listen);
    Ok(())
}

/// `pyroclast serve --ui`: the page and the engine's API on the same address and ports.
pub fn front(a: &crate::Args, ports: &[u16], hosts: Vec<String>, lan: bool, way: server::Way, key: Option<Key>) -> Result<(), String> {
    let ip = server::address(a.str("bind").unwrap_or("127.0.0.1"), CAN, key.is_some())?;
    let (extra, https) = (extra(a)?, crate::tailscale_host(a.str("tailscale"))?);
    // without --model it is the one that `serve` takes, if that is there; if not, one is chosen on the page
    let model = match crate::model_dir(a) {
        Ok(m) if !m.exists() => return Err(format!("--model {}: there is no such file or folder", m.display())),
        Ok(m) => Some(m),
        Err(e) if a.str("model").is_some() => return Err(e),
        Err(_) => None,
    };
    let mut open = ports.iter().map(|&p| TcpListener::bind((ip, p)).map_err(|e| format!("port {p}: {e}"))).collect::<Result<Vec<_>, _>>()?;
    let inner = (INNER..INNER + 100).find(|p| !ports.contains(p) && TcpListener::bind((Ipv4Addr::LOCALHOST, *p)).is_ok()).ok_or("no free port was found for the engine")?;
    let mut options: Vec<(String, String)> = a.opt.iter().filter(|o| !["ui", "port", "bind", "lan", "lan-bind", "lan-port", "api-key", "models", "model"].contains(&o.0.as_str())).map(|(k, v)| (k.clone(), v.clone())).collect();
    options.sort();
    let (mut typed, mut first, mut beside) = (Typed { id: String::new(), options }, None, None);
    if let Some(m) = model {
        let name = crate::served_name(a)?;
        let (file, key) = models::named(&m, &name);
        typed.id = models::id(&file);
        beside = file.parent().map(PathBuf::from);
        first = Some(Start { id: typed.id.clone(), name, model: a.str("model").unwrap_or(&key).into(), key, typed: true, undo: None });
    }
    // 0.0.0.0 is every address of this PC, and no address to go to
    let api = SocketAddr::new(if ip.is_unspecified() { IpAddr::V4(Ipv4Addr::LOCALHOST) } else { ip }, ports[0]).to_string();
    let mut served = Served::new(hosts, https, ports, !ip.is_loopback(), key.is_some());
    if let Some(l) = &mut served.lan { l.get_mut().unwrap().way = way; }
    let door = Door::Served(served);
    let ui = begin(door, vec![inner], api, key, typed, extra, beside)?;
    println!("Pyroclast {}: the page http://{}, for other programs http://{1}/v1{}", crate::VERSION, ui.api, if ui.key.is_some() { ", both with your key" } else { "" });
    match first { Some(s) => ui.tell(|t| Do::Start(Box::new(s), t))?, None => println!("No model was named with --model: choose one on the page.") }
    if lan { if let Err(why) = switch_lan(&ui, Some(way)) { eprintln!("  no LAN access: {why}"); } }
    let main = open.remove(0);
    for l in open { let u = ui.clone(); go("http accept", move || accept(&u, l))?; }
    accept(&ui, main);
    Ok(())
}

/// --models
fn extra(a: &crate::Args) -> Result<Option<PathBuf>, String> { a.str("models").map(|d| std::path::absolute(d).ok().filter(|d| d.is_dir()).ok_or_else(|| format!("--models {d}: there is no such folder"))).transpose() }
fn go(name: &str, f: impl FnOnce() + Send + 'static) -> Result<(), String> { std::thread::Builder::new().name(name.into()).spawn(f).map(|_| ()).map_err(|e| e.to_string()) }

/// Everything behind the page: who looks after the engine, who watches it, the downloads and the first look for models.
fn begin(door: Door, engine: Vec<u16>, api: String, key: Option<Key>, typed: Typed, extra: Option<PathBuf>, beside: Option<PathBuf>) -> Result<Arc<Ui>, String> {
    let exe = std::env::current_exe().map_err(|e| e.to_string())?;
    let root = exe.ancestors().find(|d| d.join("pyroclast.ps1").is_file() || d.join("pyroclast.sh").is_file()).or(exe.parent()).unwrap_or(&exe).to_path_buf();
    let (kept, link) = (Kept::load(&root), connect::Link::load(&root));
    let (tx, rx) = channel();
    let ui = Arc::new(Ui { door, engine, api, key, typed, root, extra, beside, card: pc::card(), keeper: Mutex::new(tx), own: Mutex::default(), seen: Mutex::default(), scan: Mutex::default(), kept: Mutex::new(kept), asked: Mutex::default(), connections: AtomicUsize::new(0), hub: Default::default(), jobs: Default::default(), link: Mutex::new(link) });
    ui.jobs.load(&ui.root);
    let u = ui.clone(); go("keeper", move || keeper::run(&u, rx))?;
    let u = ui.clone(); go("watch", move || watch::run(&u))?;
    let u = ui.clone(); go("downloads", move || jobs::Jobs::run(&u))?;
    rescan(&ui);
    Ok(ui)
}

/// Serves whoever comes, for as long as the program runs.
fn accept(ui: &Arc<Ui>, listen: TcpListener) {
    for s in listen.incoming() {
        let Ok(s) = s else { std::thread::sleep(Duration::from_millis(50)); continue };
        meet(ui, s);
    }
}
fn meet(ui: &Arc<Ui>, s: TcpStream) {
    if ui.connections.load(SeqCst) >= 64 { return; } // dropping it closes it
    ui.connections.fetch_add(1, SeqCst);
    let u = ui.clone();
    if go("http", move || { let _ = serve(s, &u); u.connections.fetch_sub(1, SeqCst); }).is_err() { ui.connections.fetch_sub(1, SeqCst); }
}
/// Opens the page and the API to this PC's network, or closes them again: --lan, and the switch on the page.
fn switch_lan(ui: &Arc<Ui>, way: Option<server::Way>) -> Result<(), String> {
    let (Some(f), u) = (ui.front(), ui.clone()) else { return Err("this is not the server".into()) };
    server::switch_ports(&f.lan, &f.open, &f.ports, way, lan_ips, &server::others(CAN, ui.key.is_some()), move |s| meet(&u, s))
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
    fn front(&self) -> Option<&Served> { match &self.door { Door::Served(f) => Some(f), Door::Here(_) => None } }
    fn served(&self) -> bool { self.front().is_some() }
    /// The line by which the engine knows us.
    fn pass(&self) -> String { self.key.as_ref().map_or(String::new(), Key::line) }
    fn remember(&self, change: impl FnOnce(&mut Kept)) {
        let mut k = self.kept.lock().unwrap();
        let before = k.clone();
        change(&mut k);
        if *k != before { let _ = settings::replace(&self.root.join("ui.json"), &k.json()); }
    }
    fn folders(&self) -> Vec<PathBuf> {
        let picked = self.kept.lock().unwrap().folder.clone();
        let mut all = models::usual();
        for f in self.extra.iter().chain(&self.beside).cloned().chain((!picked.is_empty()).then(|| picked.into())) { if !all.contains(&f) { all.push(f); } }
        all
    }
    /// Where downloads go: the folder the user named, else the first of the usual ones, else a new one: beside Pyroclast's folder, as in the
    /// docs, or in it if it holds nothing but the program.
    fn store(&self) -> PathBuf {
        let picked = PathBuf::from(self.kept.lock().unwrap().folder.clone());
        if picked.is_dir() { return picked; }
        if let Some(f) = self.extra.iter().cloned().chain(models::usual()).chain(self.beside.clone()).next() { return f; }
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
        let s = Start { id: f.id.clone(), name: f.name.clone(), model: f.model(), key: f.key().into(), typed: false, undo };
        self.tell(|t| Do::Start(Box::new(s), t))
    }
}

/// Looks for models in the background. A second one while the first is busy does nothing.
fn rescan(ui: &Arc<Ui>) {
    { let mut s = ui.scan.lock().unwrap(); if s.busy { return; } s.busy = true; }
    let u = ui.clone();
    let work = move || loop {
        let folders = u.folders();
        let mut list = models::scan(&folders);
        // the model that followed `serve --ui`, with a word table that lies elsewhere
        if let Some((f, table)) = list.iter_mut().find(|f| f.id == u.typed.id && !f.verdict.ok).zip(u.typed.options.iter().find(|o| o.0 == "ple")) { f.with_table(&table.1); }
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

impl Door {
    fn allowed(&self, q: &Request) -> Result<(), String> {
        match self {
            Door::Here(port) => allowed(q, *port).map_err(String::from),
            Door::Served(f) => invited(q, &f.hosts, f.https.as_deref()),
        }
    }
}
/// The same on the server's address. There the page has as many addresses as the PC has, so Host may be any plain address: none can be pointed at
/// another PC. Names have to be known, as for the engine. Origin must be exactly that host, so a page from elsewhere can change nothing.
fn invited(q: &Request, hosts: &[String], https: Option<&str>) -> Result<(), String> {
    server::welcome(&q.host, None, hosts, https)?;
    let host = q.host.to_ascii_lowercase();
    match &q.origin {
        // https: from a proxy that adds it
        Some(o) if ["http", "https"].iter().any(|s| o.to_ascii_lowercase() == format!("{s}://{host}")) => Ok(()),
        None if q.method == "GET" => Ok(()),
        _ => Err("only Pyroclast's own page may do this".into()),
    }
}

const NOBODY_ELSE: &str = "Content-Security-Policy: default-src 'none'; script-src 'self'; style-src 'self'; img-src 'self' data:; connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'\r\nX-Content-Type-Options: nosniff\r\nX-Frame-Options: DENY\r\nReferrer-Policy: same-origin\r\nCross-Origin-Resource-Policy: same-origin\r\nCache-Control: no-store\r\n";
fn reply(s: &mut TcpStream, code: u16, kind: &str, body: &str, keep: bool) -> std::io::Result<()> { reply_with(s, code, kind, body, keep, "") }
/// A live conversation is a WebSocket to the page's own address. Not every browser takes `'self'` for that, so the address stands there, too, as
/// the browser said it (`Door::allowed` has looked at it before, but not at what follows the colon).
fn rules(host: &str) -> String {
    let plain = !host.is_empty() && host.bytes().all(|b| b.is_ascii_alphanumeric() || b".-:".contains(&b));
    NOBODY_ELSE.replace("connect-src 'self'", &if plain { format!("connect-src 'self' ws://{host} wss://{host}") } else { "connect-src 'self'".into() })
}
/// `more`: further lines for the head.
fn reply_with(s: &mut TcpStream, code: u16, kind: &str, body: &str, keep: bool, more: &str) -> std::io::Result<()> { send(s, code, kind, body, keep, more, NOBODY_ELSE) }
fn send(s: &mut TcpStream, code: u16, kind: &str, body: &str, keep: bool, more: &str, rules: &str) -> std::io::Result<()> {
    s.write_all(format!("HTTP/1.1 {code} {}\r\nContent-Type: {kind}; charset=utf-8\r\nContent-Length: {}\r\n{rules}{more}Connection: {}\r\n\r\n{body}", reason(code), body.len(), if keep { "keep-alive" } else { "close" }).as_bytes())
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
    let local = server::local_peer(&s);
    let mut r = BufReader::new(s.try_clone()?);
    loop {
        let mut rq = match read_request(&mut r)? { Ok(q) => q, Err((code, why)) => return reply(&mut s, code, "text/plain", why, false) };
        let file = match rq.path.as_str() {
            "/" => Some(("text/html", include_str!("page/index.html"))),
            "/ui.css" => Some(("text/css", include_str!("page/ui.css"))),
            "/ui.js" => Some(("text/javascript", include_str!("page/ui.js"))),
            "/get.js" => Some(("text/javascript", include_str!("page/get.js"))),
            "/live.js" => Some(("text/javascript", include_str!("page/live.js"))),
            "/mic.js" => Some(("text/javascript", include_str!("page/mic.js"))),
            "/chat.js" => Some(("text/javascript", include_str!("page/chat.js"))),
            "/login.js" => Some(("text/javascript", include_str!("page/login.js"))),
            "/icon.svg" => Some(("image/svg+xml", include_str!("page/icon.svg"))),
            "/makers/deepseek.svg" => Some(("image/svg+xml", include_str!("../../docs/img/makers/deepseek.svg"))),
            "/makers/gemma.svg" => Some(("image/svg+xml", include_str!("../../docs/img/makers/gemma.svg"))),
            "/makers/meta.svg" => Some(("image/svg+xml", include_str!("../../docs/img/makers/meta.svg"))),
            "/makers/mistral.svg" => Some(("image/svg+xml", include_str!("../../docs/img/makers/mistral.svg"))),
            "/makers/qwen.svg" => Some(("image/svg+xml", include_str!("../../docs/img/makers/qwen.svg"))),
            _ => None,
        };
        if let Some(f) = ui.front() {
            // connections from before the switch was turned off get no more answers either
            if !local && !f.open.load(SeqCst) { return reply(&mut s, 403, "text/plain", server::CLOSED, false); }
            if file.is_none() && !rq.path.starts_with("/api/") { rq.keep = false; return forward(&mut s, &mut r, &rq, ui, f, local); }
        }
        if let Err(why) = ui.door.allowed(&rq) { return reply(&mut s, 403, "text/plain", &why, false); }
        if let Some((l, key)) = ui.front().and_then(|f| f.login.as_ref()).zip(ui.key.as_ref()) {
            if l.gate(&mut s, &rq, key)? { if rq.keep { continue; } return Ok(()); }
        }
        if ui.served() && rq.path == "/api/lan" && !at_home(local, &rq) { return reply(&mut s, 400, "application/json", "{\"error\":\"This can only be switched on the PC that Pyroclast runs on.\"}", false); }
        match (rq.method.as_str(), file) {
            ("GET", Some((kind, text))) => send(&mut s, 200, kind, text, rq.keep, "", &rules(&rq.host))?,
            ("POST", _) if rq.path == "/api/chat" => return chat(&mut s, &rq.body, ui),
            ("GET", _) if rq.path == "/api/live" => return match may_talk(&rq) {
                // it goes on for minutes, so it ends when others are shut out
                Ok(key) => converse(&mut s, &mut r, key, ui.engine[0], &ui.pass(), &|| local || ui.front().is_none_or(|f| f.open.load(SeqCst))),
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
            let on = b.get("on").is_some_and(J::is_true);
            let way = server::Way::asked(&b, ui.front().map_or(ui.engine[0], |f| f.ports[0]))?;
            // here it is about this program, not about a model, and like all that was typed after `serve` it is not kept
            if ui.served() { return switch_lan(ui, on.then_some(way)); }
            let f = ui.found(&b)?;
            if on { way.addresses(lan_ips())?; }
            let s = J::parse(&watch::state(ui)).unwrap_or(J::Null);
            // a running model is switched at once; what is saved counts for the next start. It is always asked, whatever this page
            // last heard from it: a port must never stay open behind a page that says "Off".
            match s.get("engine").and_then(J::str) {
                Some("loading") => return Err("Wait for the model to finish loading.".into()),
                Some("ready") if !s.get("own").is_some_and(J::is_true) => return Err("This model was started by another program.".into()),
                Some("ready") => watch::set_lan(ui, on.then_some(way))?,
                _ => {}
            }
            settings::set_lan(&ui.root, f.key(), on, way)
        })),
        _ => return None,
    })
}

/// A request from the page's own chat.
fn chat(s: &mut TcpStream, body: &[u8], ui: &Ui) -> std::io::Result<()> {
    let port = ui.engine[0];
    let Some(e) = watch::connect(port) else { return reply(s, 503, "application/json", "{\"error\":\"No model is running.\"}", false) };
    relay(s, e, &format!("POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{}", ui.pass()), body)
}
/// A request for the engine, as it came. While a model starts this waits until the engine takes requests, which then wait there, as without the page.
fn forward(s: &mut TcpStream, r: &mut BufReader<TcpStream>, q: &Request, ui: &Ui, f: &Served, local: bool) -> std::io::Result<()> {
    // the engine refuses other web pages itself; what is answered here must not reach them either
    if let Err(why) = server::welcome(&q.host, q.origin.as_deref(), &f.hosts, f.https.as_deref()) { return server::reply(s, None, 403, &server::fail("forbidden", &why)); }
    if !server::knows(s, q, ui.key.as_ref())? { return Ok(()); }
    let path = q.path.strip_prefix("/v1").unwrap_or(&q.path); // as the engine reads it
    // what is only for programs on this PC: to the engine everybody would seem to be one
    if path.starts_with("/_pyroclast/") { return server::reply(s, Some(q), 404, &server::fail("not_found", "not found")); }
    let e = loop {
        if let Some(e) = watch::connect(ui.engine[0]) { break e; }
        let why = { let o = ui.own.lock().unwrap(); match o.phase { Phase::Loading | Phase::Ready => None, Phase::Crashed => Some(if server::free(q) { "the model has stopped with an error".into() } else { format!("the model has stopped with an error: {}", o.why) }), Phase::None => Some("no model is running: start one on Pyroclast's page".into()) } };
        if let Some(why) = why { return server::reply(s, Some(q), 503, &server::fail("unavailable_error", &why)); }
        if gone(s) { return Ok(()); }
        std::thread::sleep(Duration::from_millis(100));
    };
    // whether the network can reach us only we know
    if let Some(h) = (q.method == "GET" && path == "/health" && f.open.load(SeqCst)).then(|| watch::ask(ui.engine[0], "/health")).flatten().filter(|h| watch::ours(h).is_some()) {
        return server::reply(s, Some(q), if h.starts_with("{\"status\":\"ok\"") { 200 } else { 503 }, &h.replace("\"lan\":false", "\"lan\":true"));
    }
    let origin = q.origin.as_ref().map_or(String::new(), |o| format!("Origin: {o}\r\n"));
    // a live conversation: both sides talk at the same time, for as long as it takes
    if let Some(key) = (q.method == "GET" && path == "/realtime").then(|| socket_key(q)).flatten() {
        return bridge(s, r, e, &format!("GET {}{}{} HTTP/1.1\r\nHost: {}\r\n{origin}{}{}", q.path, if q.query.is_empty() { "" } else { "?" }, q.query, q.host, ui.pass(), upgrade(key)), &|| local || f.open.load(SeqCst));
    }
    relay(s, e, &format!("{} {}{}{} HTTP/1.1\r\nHost: {}\r\n{origin}{}", q.method, q.path, if q.query.is_empty() { "" } else { "?" }, q.query, q.host, ui.pass()), &q.body)
}
/// Hands a request to the engine and its answer back as it comes. If the client goes away, so does the request.
fn relay(s: &mut TcpStream, mut e: TcpStream, head: &str, body: &[u8]) -> std::io::Result<()> {
    e.set_nodelay(true)?;
    e.write_all(format!("{head}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len()).as_bytes())?;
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

/// The word by which both sides know that the other speaks WebSocket. It goes into lines of our own, so it has to be one.
fn socket_key(q: &Request) -> Option<&str> { q.upgrade.as_deref().filter(|k| k.len() == 24 && k.bytes().all(|b| b.is_ascii_alphanumeric() || b"+/=".contains(&b))) }
fn upgrade(key: &str) -> String { format!("Upgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Version: 13\r\nSec-WebSocket-Key: {key}\r\n\r\n") }
/// A WebSocket begins with a GET, but it starts something: so here the page has to say who it is, which a browser always does. `allowed` has
/// seen before that the answer is right, and with --api-key the login that there was one.
fn may_talk(q: &Request) -> Result<&str, &'static str> {
    if q.origin.is_none() { return Err("only Pyroclast's own page may do this"); }
    socket_key(q).ok_or("this is a WebSocket")
}
/// Hands a live conversation to the engine's /v1/realtime and back, as it comes. A browser does not tell its page why a WebSocket was refused,
/// so a refusal goes there as the conversation's first and last message. `pass`: the line by which the engine knows us.
fn converse(s: &mut TcpStream, r: &mut BufReader<TcpStream>, key: &str, port: u16, pass: &str, still: &(dyn Fn() -> bool + Sync)) -> std::io::Result<()> {
    use crate::socket;
    let refuse = |s: &mut TcpStream, why: &str| {
        s.write_all(format!("HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Accept: {}\r\n\r\n", socket::accept(key)).as_bytes())?;
        socket::text(s, &format!("{{\"type\":\"session.closed\",\"reason\":\"refused\",\"diagnostic\":{{\"message\":{}}}}}", q(why)))?;
        socket::close(s, 1000)
    };
    let Some(mut e) = watch::connect(port) else { return refuse(s, "No model is running.") };
    e.set_read_timeout(Some(SILENT))?;
    e.write_all(format!("GET /v1/realtime HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{pass}{}", upgrade(key)).as_bytes())?;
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
    both_ways(s, r, e, from, still)
}
/// The same for a program that knows the engine's API: what the engine answers is for the program to read, a refusal too.
fn bridge(s: &mut TcpStream, r: &mut BufReader<TcpStream>, mut e: TcpStream, head: &str, still: &(dyn Fn() -> bool + Sync)) -> std::io::Result<()> {
    e.write_all(head.as_bytes())?;
    let from = e.try_clone()?;
    both_ways(s, r, e, from, still)
}
/// Until one side ends; then so does the other. `still`: whether whoever talks here may go on.
fn both_ways(s: &mut TcpStream, r: &mut BufReader<TcpStream>, mut e: TcpStream, mut from: impl Read + Send, still: &(dyn Fn() -> bool + Sync)) -> std::io::Result<()> {
    fn hand(from: &mut impl Read, to: &mut TcpStream, still: &(dyn Fn() -> bool + Sync)) {
        let mut b = [0u8; 16 << 10];
        while let Ok(n @ 1..) = from.read(&mut b) { if !still() || to.write_all(&b[..n]).is_err() { break; } }
    }
    e.set_nodelay(true)?;
    for t in [&*s, &e] { t.set_read_timeout(Some(SILENT))?; t.set_write_timeout(Some(SILENT))?; }
    let mut back = s.try_clone()?;
    std::thread::scope(|t| {
        t.spawn(move || { hand(&mut from, &mut back, still); let _ = back.shutdown(std::net::Shutdown::Write); });
        hand(r, &mut e, still);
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
    fn ask(method: &str, host: &str, origin: Option<&str>) -> bool { allowed(&Request { method: method.into(), path: "/".into(), query: String::new(), origin: origin.map(|o| o.into()), host: host.into(), upgrade: None, bearer: None, cookie: String::new(), keep: true, body: vec![] }, 8090).is_ok() }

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
    #[test] fn served_only_to_its_own_page() {
        let mine = ["llm.lan".to_string()];
        let ask = |method: &str, host: &str, origin: Option<&str>| invited(&Request { method: method.into(), path: "/".into(), query: String::new(), origin: origin.map(|o| o.into()), host: host.into(), upgrade: None, bearer: None, cookie: String::new(), keep: true, body: vec![] }, &mine, Some("node.example")).is_ok();
        for h in ["127.0.0.1:8083", "localhost:8083", "192.168.1.5:8080", "[fe80::1]:8080", "llm.lan", "LLM.lan:8080", "node.example"] {
            assert!(ask("GET", h, None) && ask("POST", h, Some(&format!("http://{h}"))) && ask("GET", h, Some(&format!("http://{h}"))), "{h}");
            assert!(!ask("POST", h, None) && !ask("OPTIONS", h, None), "{h}"); // a browser always says where a POST comes from
            for o in ["null", "", "https://evil.example", "http://192.168.1.66", "http://192.168.1.5", "http://192.168.1.5:3000", "http://127.0.0.1:3000", "http://192.168.1.5:8080.evil.example"] { assert!(!ask("POST", h, Some(o)) && !ask("GET", h, Some(o)), "{h} {o}"); }
        }
        assert!(ask("POST", "node.example", Some("https://node.example")) && ask("POST", "llm.lan", Some("https://llm.lan"))); // behind a proxy
        // a name that was pointed at this PC, though its page asks "itself"
        for h in ["", "evil.example:8080", "192.168.1.5.evil.example:8080", "x.llm.lan", "node.example.evil"] { assert!(!ask("GET", h, None) && !ask("POST", h, Some(&format!("http://{h}"))), "{h}"); }
    }
    /// Without anything behind it.
    fn bare(door: Door, engine: u16, key: Option<Key>) -> Ui {
        Ui { door, engine: vec![engine], api: "127.0.0.1:1".into(), key, typed: Typed::default(), root: std::env::temp_dir().join(format!("pyroclast-ui-{}-bare", std::process::id())), extra: None, beside: None, card: None, keeper: Mutex::new(channel().0), own: Mutex::default(), seen: Mutex::default(), scan: Mutex::default(), kept: Mutex::default(), asked: Mutex::default(), connections: AtomicUsize::new(0), hub: Default::default(), jobs: Default::default(), link: Mutex::default() }
    }
    /// `serve --ui` before an engine that answers with what it was asked: how to ask it.
    fn served(key: Option<&str>, open: bool) -> impl Fn(&str, &str, &str, &str) -> (u16, String) {
        let engine = TcpListener::bind("127.0.0.1:0").unwrap();
        let (listen, inner) = (TcpListener::bind("127.0.0.1:0").unwrap(), engine.local_addr().unwrap().port());
        std::thread::spawn(move || for s in engine.incoming() {
            let mut s = s.unwrap();
            let q = read_request(&mut BufReader::new(s.try_clone().unwrap())).unwrap().unwrap();
            let b = format!("ENGINE {} {} key={} upgrade={}", q.method, q.path, q.bearer.unwrap_or_default(), q.upgrade.unwrap_or_default());
            write!(s, "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{b}", b.len()).unwrap();
        });
        let port = listen.local_addr().unwrap().port();
        let key = key.map(|k| Key::new(k.into()).unwrap());
        let ui = Arc::new(bare(Door::Served(Served::new(vec![], None, &[port], open, key.is_some())), inner, key));
        std::thread::spawn(move || accept(&ui, listen));
        move |method, path, more, body| {
            let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
            let origin = if method == "POST" { format!("Origin: http://127.0.0.1:{port}\r\n") } else { String::new() };
            write!(s, "{method} {path} HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{origin}{more}Connection: close\r\nContent-Length: {}\r\n\r\n{body}", body.len()).unwrap();
            let mut t = String::new();
            s.read_to_string(&mut t).unwrap();
            (t[9..12].parse().unwrap(), t)
        }
    }
    #[test] fn nobody_gets_past_the_key() {
        let ask = served(Some("the-right-key"), false);
        let page = |c: &str| ask("GET", "/", c, "");
        // before the login: the page for it and what that is made of, and nothing else
        assert!(page("").1.contains("id=\"login\"") && !page("").1.contains("/ui.js"));
        for p in ["/ui.css", "/login.js", "/icon.svg"] { assert_eq!(ask("GET", p, "", "").0, 200, "{p}"); }
        for p in ["/ui.js", "/chat.js", "/api/state", "/api/chats", "/api/log", "/api/open"] { assert_eq!(ask("GET", p, "", "").0, 401, "{p}"); }
        for p in ["/api/chat", "/api/start", "/api/stop", "/api/models/delete", "/api/lan", "/api/chats/open"] { let (code, text) = ask("POST", p, "", "{}"); assert!(code == 401 && !text.contains("ENGINE"), "{p}"); }
        // the key itself opens no page: only the login does
        assert_eq!(ask("GET", "/api/state", "Authorization: Bearer the-right-key\r\n", "").0, 401);
        for b in ["{\"key\":\"the-wrong-key\"}", "{\"key\":\"\"}", "{}", "x"] { let (code, text) = ask("POST", "/api/login", "", b); assert!(code == 401 && !text.contains("Set-Cookie"), "{b}"); }
        let (code, text) = ask("POST", "/api/login", "", "{\"key\":\"the-right-key\"}");
        let set = text.lines().find_map(|l| l.strip_prefix("Set-Cookie: ")).unwrap();
        assert!(code == 200 && set.contains("HttpOnly") && set.contains("SameSite=Lax") && !set.contains("the-right-key"));
        let cookie = format!("Cookie: {}\r\n", set.split(';').next().unwrap());
        assert!(page(&cookie).1.contains("/ui.js") && ask("GET", "/api/state", &cookie, "").1.contains("\"login\":true"));
        assert!(ask("POST", "/api/chat", &cookie, "{}").1.contains("ENGINE POST /v1/chat/completions key=the-right-key"));
        // programs: with the key, not with the cookie
        for more in ["", &cookie, "Authorization: Bearer the-wrong-key\r\n", "Authorization: the-right-key\r\n"] { let (code, text) = ask("GET", "/v1/models", more, ""); assert!(code == 401 && !text.contains("ENGINE"), "{more}"); }
        let key = "Authorization: bearer the-right-key\r\n";
        assert!(ask("GET", "/v1/models", key, "").1.contains("ENGINE GET /v1/models key=the-right-key"));
        assert!(ask("GET", "/health", "", "").1.contains("ENGINE GET /health"));
        // to the engine we would look like somebody at this PC
        // other web pages learn nothing, not even why there is no answer
        let (code, text) = ask("GET", "/v1/models", &format!("{key}Origin: https://evil.example\r\n"), "");
        assert!(code == 403 && !text.contains("ENGINE") && !text.contains("Access-Control-Allow-Origin"));
        for p in ["/_pyroclast/lan", "/v1/_pyroclast/lan"] { let (code, text) = ask("POST", p, key, "{\"on\":true}"); assert!(code == 404 && !text.contains("ENGINE"), "{p}"); }
        assert_eq!(ask("POST", "/api/logout", &cookie, "").0, 200);
        assert!(page(&cookie).1.contains("id=\"login\"") && ask("GET", "/api/state", &cookie, "").0 == 401);
    }
    #[test] fn without_a_key_nobody_is_asked() {
        for open in [false, true] {
            let ask = served(None, open);
            assert!(ask("GET", "/", "", "").1.contains("/ui.js"));
            let state = ask("GET", "/api/state", "", "").1;
            assert!(state.contains("\"login\":false") && state.contains(&format!("\"lan\":{open},\"lan_control\":{}", !open)));
            assert!(ask("GET", "/v1/models", "", "").1.contains("ENGINE GET /v1/models key="));
            assert_eq!(ask("POST", "/api/login", "", "{\"key\":\"x\"}").0, 404);
        }
    }
    /// The page over there and the engine here, both made by hand.
    #[test] fn hands_a_live_conversation_on() {
        use crate::socket::{self, Message, Reader};
        const KEY: &str = "dGhlIHNhbXBsZSBub25jZQ==";
        let pair = || { let l = TcpListener::bind("127.0.0.1:0").unwrap(); let c = TcpStream::connect(l.local_addr().unwrap()).unwrap(); c.set_read_timeout(Some(Duration::from_secs(10))).unwrap(); (c, l.accept().unwrap().0) };
        let talk = |port: u16| { let (c, mut s) = pair(); (c, std::thread::spawn(move || { let mut r = BufReader::new(s.try_clone().unwrap()); let _ = converse(&mut s, &mut r, KEY, port, "Authorization: Bearer the-key\r\n", &|| true); })) };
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
            assert!((q.path.as_str(), q.upgrade.as_deref(), q.bearer.as_deref(), &q.origin) == ("/v1/realtime", Some(KEY), Some("the-key"), &None));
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
        let q = |origin: Option<&str>, key: Option<&str>| Request { method: "GET".into(), path: "/api/live".into(), query: String::new(), origin: origin.map(|o| o.into()), host: "127.0.0.1:8090".into(), upgrade: key.map(|k| k.into()), bearer: None, cookie: String::new(), keep: true, body: vec![] };
        let (own, key) = (Some("http://127.0.0.1:8090"), Some("dGhlIHNhbXBsZSBub25jZQ=="));
        assert!(may_talk(&q(own, key)).is_ok());
        for (o, k) in [(None, key), (own, None), (own, Some("")), (own, Some("dGhlIHNhbXBsZSBub25jZQ==\r\nX: y"))] { assert!(may_talk(&q(o, k)).is_err(), "{o:?} {k:?}"); }
        for o in ["http://evil.example", "null", "http://127.0.0.1:8091", "http://localhost:8090"] { assert!(allowed(&q(Some(o), key), 8090).is_err(), "{o}"); }
        // the page may connect to where it came from, and nobody can write rules of their own into that line
        for h in ["127.0.0.1:8090", "localhost:8090", "llm.lan", "192.168.1.5:8083"] { assert!(rules(h).contains(&format!("connect-src 'self' ws://{h} wss://{h}; base-uri")) && !rules(h).contains("blob:"), "{h}"); }
        for h in ["", "127.0.0.1:1; script-src *", "127.0.0.1:1 *", "a\rb", "x'y", "[::1]:8090"] { assert_eq!(rules(h), NOBODY_ELSE, "{h}"); }
    }
    /// With `serve --ui --api-key`: the page only after the login, programs only with the key, and then both ways at once.
    #[test] fn a_live_conversation_needs_the_key_too() {
        use crate::socket::{self, Message, Reader};
        const KEY: &str = "dGhlIHNhbXBsZSBub25jZQ==";
        let ask = served(Some("the-right-key"), false);
        let up = format!("Upgrade: websocket\r\nSec-WebSocket-Key: {KEY}\r\n");
        let key = "Authorization: Bearer the-right-key\r\n";
        for more in [up.clone(), format!("{up}{key}"), format!("{up}Cookie: pyroclast-1=x\r\n")] { let (code, text) = ask("GET", "/api/live", &more, ""); assert!(code == 401 && !text.contains("ENGINE"), "{more}"); }
        let text = ask("POST", "/api/login", "", "{\"key\":\"the-right-key\"}").1;
        let cookie = format!("Cookie: {}\r\n", text.lines().find_map(|l| l.strip_prefix("Set-Cookie: ")).unwrap().split(';').next().unwrap());
        assert_eq!(ask("GET", "/api/live", &format!("{up}{cookie}"), "").0, 403); // logged in, but it does not say that it is the page
        assert_eq!(ask("GET", "/api/live", &format!("{up}{cookie}Origin: https://evil.example\r\n"), "").0, 403);
        for path in ["/v1/realtime", "/realtime"] {
            for more in [up.clone(), format!("{up}{cookie}"), format!("{up}Authorization: Bearer the-wrong-key\r\n")] { let (code, text) = ask("GET", path, &more, ""); assert!(code == 401 && !text.contains("ENGINE"), "{path} {more}"); }
            assert_eq!(ask("GET", path, &format!("{up}{key}Origin: https://evil.example\r\n"), "").0, 403);
            assert!(ask("GET", path, &format!("{up}{key}"), "").1.contains(&format!("ENGINE GET {path} key=the-right-key upgrade={KEY}")));
        }
        // an engine that says back what it hears
        let (engine, listen) = (TcpListener::bind("127.0.0.1:0").unwrap(), TcpListener::bind("127.0.0.1:0").unwrap());
        let (inner, port) = (engine.local_addr().unwrap().port(), listen.local_addr().unwrap().port());
        std::thread::spawn(move || {
            let (mut s, _) = engine.accept().unwrap();
            let mut r = BufReader::new(s.try_clone().unwrap());
            let q = read_request(&mut r).unwrap().ok().unwrap();
            assert!(q.bearer.as_deref() == Some("the-right-key") && q.query == "a=b");
            s.write_all(format!("HTTP/1.1 101 Switching Protocols\r\nSec-WebSocket-Accept: {}\r\n\r\n", socket::accept(q.upgrade.as_deref().unwrap())).as_bytes()).unwrap();
            let mut w = Reader::new(r, 1 << 20);
            while let Ok(Ok(Message::Text(t))) = w.next() { socket::text(&mut s, &t).unwrap(); }
        });
        let ui = Arc::new(bare(Door::Served(Served::new(vec![], None, &[port], false, true)), inner, Some(Key::new("the-right-key".into()).unwrap())));
        std::thread::spawn(move || accept(&ui, listen));
        let mut c = TcpStream::connect(("127.0.0.1", port)).unwrap();
        c.set_read_timeout(Some(Duration::from_secs(10))).unwrap();
        write!(c, "GET /v1/realtime?a=b HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\n{key}{up}\r\n").unwrap();
        let (mut r, mut head) = (BufReader::new(c.try_clone().unwrap()), String::new());
        while !head.ends_with("\r\n\r\n") { assert!(std::io::BufRead::read_line(&mut r, &mut head).unwrap() > 0); }
        assert!(head.starts_with("HTTP/1.1 101 ") && head.contains(&socket::accept(KEY)));
        for word in ["one", "two", "three"] {
            c.write_all(&socket::masked(0x81, word.as_bytes())).unwrap();
            let mut b = vec![0; 2 + word.len()];
            r.read_exact(&mut b).unwrap();
            assert_eq!(&b[2..], word.as_bytes());
        }
    }
    #[test] fn starts_only_what_was_found() {
        let (tx, _rx) = channel();
        let verdict = models::Verdict { kind: models::Kind::Muse, ok: false, why: "no".into(), detail: String::new() };
        let one = models::Found { id: "00ff".into(), file: "m.gguf".into(), parts: vec![("m.gguf".into(), 1)], name: "m".into(), title: "m".into(), quant: String::new(), bits: None, bytes: 1, known: None, pictures: false, live: false, verdict };
        let root = std::env::temp_dir().join(format!("pyroclast-ui-{}-none", std::process::id()));
        let ui = Arc::new(Ui { root, scan: Mutex::new(Scan { list: vec![one], ..Scan::default() }), keeper: Mutex::new(tx), ..bare(Door::Here(1), 1, None) });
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
