"use strict";
// Talking with MiniCPM-o: live conversations, spoken answers and recordings. Uses what ui.js defines; chat.js comes after it and uses this.

/// Whether the model that runs, or the one that the next message starts, is the one that can talk.
function talker() {
  if (!state) return false;
  const on = running(), m = on ? modelOf(state) : preferredModel();
  return m ? m.who === "c" : on && !!state.hears;
}

// ---------------------------------------------------------------- the loudspeaker
const RATE = 24000, HEARS = 16000;
/// Plays pieces of sound one right behind another. 0.2 s are kept in hand against delays, for every answer anew: one that follows right
/// behind another would begin with what that one has left, which may be nothing. `of`: the answer that a piece belongs to.
function speaker(changed) {
  let out = null, playing = [], end = 0, answer = null;
  const s = {
    gaps: 0,
    async open() { out = out || new AudioContext({ sampleRate: RATE }); await out.resume(); },
    /// When it will be heard, on the loudspeaker's own clock.
    play(sound, of) {
      const b = out.createBuffer(1, sound.length, RATE), n = out.createBufferSource(), now = out.currentTime;
      b.copyToChannel(sound, 0); n.buffer = b; n.connect(out.destination);
      if (of !== answer) { answer = of; end = Math.max(end, now + .2); } else if (end < now) { s.gaps++; end = now + .2; }
      const at = end;
      n.start(at); end += b.duration; playing.push(n);
      n.onended = () => { playing = playing.filter(x => x !== n); if (!playing.length && changed) changed(); };
      return at;
    },
    quiet() { for (const n of playing) { n.onended = null; try { n.stop(); } catch (e) { /* not begun yet */ } } const was = playing.length; playing = []; end = 0; answer = null; if (was && changed) changed(); },
    get busy() { return playing.length > 0; },
    get end() { return end; },
    get now() { return out ? out.currentTime - (out.outputLatency || 0) : 0; },
    close() { s.quiet(); if (out) out.close().catch(() => {}); out = null; },
  };
  return s;
}
const bytesOf = text => Uint8Array.from(atob(text), c => c.charCodeAt(0));
function base64Of(a) {
  const b = new Uint8Array(a.buffer, a.byteOffset, a.byteLength);
  let s = "";
  for (let i = 0; i < b.length; i += 8192) s += String.fromCharCode(...b.subarray(i, i + 8192));
  return btoa(s);
}

// ---------------------------------------------------------------- the microphone
const noMic = e => e.name === "NotAllowedError" ? "The browser may not use the microphone. Allow it for this page, next to the address, and try again." : e.name === "NotFoundError" ? "No microphone was found." : `The microphone cannot be used: ${e.message}`;
/// Hands `heard` what the microphone hears, a tenth of a second at a time. `lost`: what to do if it is pulled out. Returns what ends it.
async function listen(heard, lost) {
  if (!navigator.mediaDevices) throw new Error("This browser gives no page the microphone at this address. Open the page at http://127.0.0.1 on this PC.");
  const mic = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1 } });
  let into = null;
  const stop = () => { for (const t of mic.getTracks()) { t.onended = null; t.stop(); } if (into) into.close().catch(() => {}); into = null; };
  try {
    into = new AudioContext({ sampleRate: HEARS });
    await into.audioWorklet.addModule("/mic.js");
    const node = new AudioWorkletNode(into, "mic");
    node.port.onmessage = e => { if (into) heard(e.data); };
    into.createMediaStreamSource(mic).connect(node);
    await into.resume();
    for (const t of mic.getTracks()) t.onended = () => { stop(); lost(); };
  } catch (e) { stop(); throw e; }
  return stop;
}
const loudness = a => Math.min(1, Math.sqrt(a.reduce((s, x) => s + x * x, 0) / a.length) * 4);

// ---------------------------------------------------------------- tools of a live conversation
// They run in this page. What one returns is told the model; a timer that is over is an event nobody has asked about.
const fn = (name, description, properties = {}) => ({ type: "function", function: { name, description, parameters: { type: "object", properties, required: Object.keys(properties) } } });
const LIVE_TOOLS = [
  fn("get_time", "Tells the current date and time"),
  fn("set_timer", "Starts a timer. When it is over, an event says so. Its number is for stop_timer alone: do not say it", { seconds: { type: "integer", description: "how long, in seconds" }, label: { type: "string", description: "what it is for, in a few words" } }),
  // without it a timer the user has corrected rings all the same, and the model, which thinks it gone, keeps quiet about it
  fn("stop_timer", "Stops a running timer. Also when the user wants another time instead of it", { timer: { type: "integer", description: "its number, as set_timer has told" } }),
  fn("write_note", "Writes a note where the user can see it", { text: { type: "string", description: "the note" } })];
const MOST_FOUND = 6000; // letters of what the internet says: a second has to be enough to read them
/// Does what the model asks for: [what it is told, the line for the reader, the line's kind].
async function useTool(c, name, a) {
  const text = k => String(a[k] ?? "").trim();
  if (name === "get_time") return [{ now: new Date().toLocaleString("en-GB", { weekday: "long", year: "numeric", month: "long", day: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit" }) }, "Looked at the clock", "tool"];
  if (name === "set_timer") {
    const secs = Number(a.seconds), label = text("label");
    if (!(secs >= 1 && secs <= 86400)) return [{ error: "a timer takes from 1 second to a day" }, "A timer that was not possible", "tool"];
    const n = c.timers.length + 1;
    c.timers.push(setTimeout(() => {
      c.timers[n - 1] = null;
      c.line("tool", `Timer over: ${label || time(secs)}`);
      c.send({ type: "input.standalone_event", content: `The timer ${n}, "${label}" (${secs} seconds), is over. Tell the user now.` });
    }, secs * 1000));
    return [{ status: "started", timer: n, seconds: secs, label }, `Timer for ${time(secs)}${label ? `: ${label}` : ""}`, "tool"];
  }
  if (name === "stop_timer") {
    const n = Number(a.timer), t = c.timers[n - 1];
    if (!t) return [{ error: `no timer ${n} is running` }, "No such timer", "tool"];
    clearTimeout(t); c.timers[n - 1] = null;
    return [{ status: "stopped", timer: n }, "Timer stopped", "tool"];
  }
  if (name === "write_note") return text("text") ? [{ status: "written" }, text("text"), "note"] : [{ error: "the note is empty" }, "An empty note", "tool"];
  if (c.web && ["web_search", "open_page"].includes(name)) {
    const x = { id: "", name, args: JSON.stringify(a) };
    await lookUp(x, [{ steps: [{ calls: c.looked }] }], c.stop.signal);
    c.looked.push(x);
    const what = name === "web_search" ? "Searched for" : x.bad ? "Could not open" : "Opened";
    return [x.text.length > MOST_FOUND ? `${x.text.slice(0, MOST_FOUND)}\n(cut here)` : x.text, `${what} ${readableAddress(x.what) || "nothing"}${x.bad ? `: ${x.bad}` : ""}`, "tool"];
  }
  return [{ error: "no such tool" }, `Asked for ${name}, which does not exist`, "tool"];
}

// ---------------------------------------------------------------- a conversation
// As a message of a chat: {role: "live", lines, seconds}; a line: {kind, text, cut}, where kind is said, tool, note, thought or off, and `cut`
// means that the user interrupted it. What the user says is not in it: the model hears it, but nobody writes it down.
const LINES = ["said", "tool", "note", "thought", "off"];
const savedLines = list => (Array.isArray(list) ? list : []).filter(l => l && typeof l.text === "string" && LINES.includes(l.kind)).map(l => ({ kind: l.kind, text: l.text, cut: !!l.cut }));
function drawLine(l) {
  if (!l.box) l.box = l.kind === "thought" ? el("details", "live-thought", el("summary", "", "A thought"), el("p")) : el("p", `live-${l.kind}`);
  put(l.kind === "thought" ? l.box.lastChild : l.box, l.text + (l.cut ? " — interrupted" : ""));
  return l.box;
}
function drawLive(m) {
  if (!m.box) { m.box = el("div", "said live", el("p", "live-head dim"), el("div", "live-lines")); for (const l of m.lines) l.box = null; $("talk").append(m.box); }
  put(m.box.firstChild, `Live conversation${m.seconds ? `, ${time(m.seconds)}` : ""}. It shows what the model said, not what you said.`);
  for (const l of m.lines) { const had = l.box, b = drawLine(l); if (!had) m.box.lastChild.append(b); }
}

// The words of a second come before their sound, and the voice says them later still: measured with the model's own ears, from about 0.4 s
// after the beginning of that second's sound to 1.4 s after it. So a word waits until then, and none is shown before the voice is heard. What
// is never said is not shown.
const LATER = .4, PACE = .045; // and nobody says a letter faster than PACE
let call = null; // the conversation that is going on, from the click on
const ENDS = { idle: "Nothing was heard for 30 seconds.", too_fast: "The model could not keep up.", engine_error: "The model stopped.", bad_message: "The model did not understand this page." };

async function converse() {
  const c = call = {
    ws: null, film: null, hush: false, muted: false, heard: null, over: false, timers: [], looked: [], web: onWeb(), stop: new AbortController(), turns: [], turn: null, deaf: false, times: [], last: null, tools: $("live-tools").checked,
    sound: speaker(), message: null, home: null, state: "connecting",
    send(x) { if (c.ws && c.ws.readyState === 1) c.ws.send(JSON.stringify(x)); },
    line(kind, text) { const l = { kind, text, cut: false }; if (c.message) { c.message.lines.push(l); c.changed = true; c.draw(); } return l; },
    draw() { if (c.message && c.home === chat && c.message.box) drawLive(c.message); },
  };
  complain(""); drawCall();
  const see = $("live-see").value, about = $("live-about").value.trim();
  try {
    await c.sound.open();
    // first the screen: a browser only offers it right after a click, and the question for the microphone may take its time
    if (see) await picture(c, see);
    if (c.over) return;
    c.heard = await listen(a => hear(c, a), () => finish(c, "The microphone is gone."));
    if (c.over) return c.heard();
  } catch (e) { return finish(c, e.name === "AbortError" ? "" : e.film ? e.message : noMic(e), true); }
  if (chat.messages.some(m => m.role !== "live")) showChat(fresh());
  c.home = chat; chat.title = chat.title || `Live conversation at ${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}`;
  c.ws = new WebSocket(`ws://${location.host}/api/live`);
  c.ws.onopen = () => {
    const p = { mode: "full_duplex", config: {} };
    if (about) p.system_prompt = about;
    if (c.tools) p.tools = [...LIVE_TOOLS, ...(c.web ? TOOLS : [])];
    c.send({ type: "session.init", payload: p });
  };
  c.ws.onmessage = e => { if (!c.over) told(c, JSON.parse(e.data)); };
  c.ws.onclose = () => finish(c, c.state === "connecting" ? "The conversation could not begin. The Status page says whether the model is still running." : "The conversation broke off. The Status page says whether the model is still running.");
  drawCall();
}
/// Switches the camera or the screen on, or what is on off.
async function picture(c, what) {
  if (c.film) { for (const t of c.film.stream.getTracks()) { t.onended = null; t.stop(); } $("live-film").srcObject = null; c.film = null; drawCall(); }
  if (!what) return;
  let stream;
  try { stream = what === "camera" ? await navigator.mediaDevices.getUserMedia({ video: { width: 640 } }) : await navigator.mediaDevices.getDisplayMedia({ video: true }); }
  catch (e) { throw Object.assign(new Error(what === "camera" ? (e.name === "NotFoundError" ? "No camera was found." : "The browser may not use the camera, or another program has it.") : "No screen or window was chosen."), { film: true }); }
  if (c.over || c.film) { for (const t of stream.getTracks()) t.stop(); return; }
  c.film = { what, stream, n: 0 };
  for (const t of stream.getTracks()) t.onended = () => picture(c, "");
  $("live-film").srcObject = stream; $("live-film").play().catch(() => {});
  drawCall();
}
async function toggleFilm(what) {
  const c = call;
  if (!c) return;
  complain("");
  try { await picture(c, c.film && c.film.what === what ? "" : what); } catch (e) { complain(e.message); }
}
const canvas = document.createElement("canvas");
/// What the camera or the screen shows now, as a JPEG. The model takes nothing that is more than four times as wide as high.
function frameOf(film) {
  const v = $("live-film"), w = v.videoWidth, h = v.videoHeight;
  if (!w || !h) return null;
  const k = Math.min(1, 640 / Math.max(w, h)), W = Math.max(2, Math.round(w * k)), H = Math.max(2, Math.round(h * k)), least = Math.ceil(Math.max(W, H) / 3.5);
  canvas.width = Math.max(W, least); canvas.height = Math.max(H, least);
  const g = canvas.getContext("2d");
  g.fillRect(0, 0, canvas.width, canvas.height);
  g.drawImage(v, (canvas.width - W) / 2, (canvas.height - H) / 2, W, H);
  return canvas.toDataURL("image/jpeg", .85).split(",")[1];
}
/// A tenth of a second from the microphone. Silence is sent, too: the conversation's clock is its sound.
function hear(c, a) {
  if (c.over || c.state === "connecting") return;
  if (c.muted) a.fill(0);
  const input = { audio: base64Of(a) };
  if (c.film && c.film.n++ % 10 === 0) { const f = frameOf(c.film); if (f) input.video_frames = [f]; }
  c.send({ type: "input.append", input });
  $("live-level").firstChild.style.width = `${100 * loudness(a)}%`;
}
function words(c, text) { if (!c.turn) { c.turn = { held: [], due: [], voice: 0, last: 0, over: false, line: null }; c.turns.push(c.turn); } c.turn.held.push({ text, from: null }); }
/// The sound of a second is on its way: when its words are due.
function timed(c, from, sound) {
  const t = c.turn;
  if (!t) return;
  t.held.filter(h => h.from === null).reverse().forEach((h, i) => { h.from = from - i; }); // seconds with too few words had no sound of their own
  if (!t.voice) { const i = sound.findIndex(x => Math.abs(x) > .02); if (i < 0) return; t.voice = from + i / RATE; }
  for (const h of t.held) {
    let n = 0;
    for (const w of h.text.match(/\s*\S+/g) || [h.text]) { const at = Math.max(t.last, t.voice, h.from + LATER + n / h.text.length); t.due.push([at, w]); t.last = at + w.length * PACE; n += w.length; }
  }
  t.held = [];
}
function showWords(c) {
  const now = c.sound.now;
  let any = false;
  for (const t of c.turns) while (t.due.length && t.due[0][0] <= now) { t.line = t.line || c.line("said", ""); t.line.text = (t.line.text + t.due.shift()[1]).replace(/^\s+/, ""); any = true; }
  c.turns = c.turns.filter(t => !t.over || t.due.length);
  if (any) { c.changed = true; c.draw(); }
}
function told(c, e) {
  if (e.type === "session.created") {
    c.state = "listening"; c.withTools = e.tools; c.aloud = e.speech; c.since = performance.now(); c.kept = c.since;
    c.message = { role: "live", content: "", lines: [], seconds: 0, done: true };
    c.home.messages.push(c.message);
    if (c.home === chat) { follow = true; if (talk.length === 1) { $("talk").replaceChildren(); $("talk").dataset.key = ""; } drawLive(c.message); }
    if (!e.speech) c.line("off", "Its voice is not loaded, so it answers in writing only.");
    c.clock = setInterval(() => tick(c), 40);
    drawChatState(); drawCall(); return;
  }
  if (e.type === "session.closed") return finish(c, e.reason === "client_closed" ? "" : (e.diagnostic && e.diagnostic.message) || ENDS[e.reason] || `The conversation has ended: ${e.reason}`);
  if (e.reason === "cancelled") { c.deaf = false; return; }
  if (e.type === "response.warning") { c.line("off", e.message); return; }
  if (e.type === "response.think.end") { if (e.full_text.trim()) c.line("thought", e.full_text.trim()); return; }
  if (e.type === "response.tool_call.done") { if (e.call) useIt(c, e); else c.line("off", `A call that could not be read: ${e.error}`); return; }
  // what was on its way when the user interrupted
  if (!c.deaf) {
    if (e.kind === "text") words(c, e.text);
    if (e.kind === "audio") { const f = new Float32Array(bytesOf(e.audio).buffer); timed(c, c.sound.play(f, e.response_id), f); }
    if (e.kind === "listen") c.state = "listening";
    if (e.type === "response.done") {
      c.state = "speaking";
      const t = c.turn;
      if (t && (e.end_of_turn || !c.aloud)) { // its last words, and all of them if nothing is spoken
        for (const h of t.held) t.due.push([t.last, h.text]);
        t.held = [];
        for (const d of t.due) d[0] = Math.min(d[0], c.sound.end);
        if (e.end_of_turn) { t.over = true; c.turn = null; }
      }
    }
  }
  // with tools the last event of a second says how long all of it took
  if (e.kind === "listen" || e.type === "response.done") c.last = e.metrics;
  if (c.last && (c.withTools ? e.type === "response.non_spoken.end" : e.metrics === c.last)) c.times.push(e.metrics.wall_clock_ms);
}
async function useIt(c, e) {
  let r;
  try { r = await useTool(c, e.call.name, e.call.arguments || {}); } catch (x) { if (c.over) return; r = [{ error: x.message }, `${e.call.name} did not work: ${x.message}`, "tool"]; }
  if (c.over) return;
  c.line(r[2], r[1]);
  c.send({ type: "input.tool_result", tool_call_id: e.tool_call_id, content: r[0] });
}
/// 25 times a second: the words that are heard now, and now and then the rest.
function tick(c) {
  showWords(c);
  const now = performance.now(), m = c.message;
  if (now - (c.drew || 0) > 250) {
    c.drew = now; m.seconds = (now - c.since) / 1000;
    c.draw(); drawCall();
  }
  if (c.changed && now - c.kept > 5000) { c.kept = now; c.changed = false; keepCall(c); } // in case the page is closed meanwhile
}
const keepCall = c => saveChat(c.home);
/// Silences it at once. What it had said already stays on the page.
function interrupt() {
  const c = call;
  if (!c || c.state === "connecting" || !c.sound.busy && !c.turn) return;
  c.send({ type: "response.cancel" }); c.deaf = true;
  const t = [...c.turns].reverse().find(t => t.line);
  c.sound.quiet(); c.turns = []; c.turn = null; c.state = "listening";
  if (t) { t.line.cut = true; c.changed = true; c.draw(); }
  drawCall();
}
/// Ends it, for whatever reason; only the first one counts.
function finish(c, why, before) {
  if (c.over) return;
  c.over = true;
  c.send({ type: "session.close" });
  const ws = c.ws;
  if (ws) { ws.onclose = null; setTimeout(() => ws.close(), 300); }
  c.stop.abort(); clearInterval(c.clock);
  for (const t of c.timers) clearTimeout(t);
  if (c.heard) c.heard();
  picture(c, "");
  c.sound.close();
  const m = c.message;
  if (m) {
    m.seconds = (performance.now() - c.since) / 1000;
    if (why) c.line("off", why);
    m.seconds < 1 && !m.lines.length ? cutCall(c) : (c.draw(), keepCall(c));
  }
  if (why && (before || !m)) complain(why);
  if (call === c) call = null;
  drawChatState(); drawCall();
}
function cutCall(c) { const at = c.home.messages.indexOf(c.message); if (at >= 0) c.home.messages.splice(at, 1); if (c.message.box) c.message.box.remove(); }

// ---------------------------------------------------------------- what the page shows of it
let wanted = false; // the box for a conversation is open, though none has begun
/// What keeps the model from talking, if anything: [for the reader, the button's words, what the button does].
function obstacle() {
  const on = running(), m = on ? modelOf(state) : preferredModel();
  if (state.engine === "loading") return [`The model is loading: ${stageNow()}`];
  if (on && state.hears && state.speaks) return null;
  if (foreign()) return ["This model was started in another way, without its voice. Start it there with --voice on."];
  if (!m) return ["Start MiniCPM-o first."];
  if (!m.live) return ["The files it hears and speaks with are missing. Get models downloads them: choose the same version again, and only what is missing comes."];
  const has = m.chosen.voice === "on";
  return [has ? on ? "It is running without its voice. It has to start again." : "" : "To speak, it needs its voice, which takes 1.5 GiB of graphics memory. It will be loaded with the model from now on; the settings page switches it off.", on ? "Start again with its voice" : "Start the model", async () => {
    if (has) return post("/api/start", { id: m.id });
    options = options || await get("/api/options");
    const mine = options.filter(o => o.who.includes("c")).map(o => o.name);
    await post("/api/settings", { id: m.id, values: { ...Object.fromEntries(Object.entries(m.chosen).filter(([k]) => mine.includes(k))), voice: "on" }, restart: on });
    await loadModels();
    if (!on) await post("/api/start", { id: m.id });
  }];
}
function drawCall() {
  const c = call, can = talker();
  if (!c && !can) wanted = false;
  const open = !!c || wanted && !!state;
  show($("live-open"), can && !open && !writing); show($("live"), open); show($("box"), !open);
  document.body.classList.toggle("talking", !!c);
  if (!open) return;
  const no = c ? null : obstacle(), going = c && c.state !== "connecting";
  show($("live-before"), !c); show($("live-during"), !!c);
  if (!c) {
    put($("live-say"), no ? no[0] : "It listens and speaks at the same time, in English or Chinese. Interrupt it by speaking. Headphones help if it hears itself.");
    show($("live-say"), !!$("live-say").textContent);
    show($("live-go"), !no || !!no[1]); put($("live-go"), no ? no[1] || "" : "Start talking");
    $("live-go").onclick = no ? () => act($("live-go"), no[2]) : converse;
    for (const o of $("live-see").options) o.disabled = !!o.value && running() && !state.pictures;
    return;
  }
  const speaks = going && c.sound.busy, what = !going ? "connecting" : speaks ? "speaking" : c.muted ? "muted" : "listening";
  $("live-state").className = what;
  put($("live-state").lastChild, { connecting: "Connecting …", speaking: "Speaking", muted: "Microphone off", listening: "Listening" }[what]);
  $("live-stop").disabled = !speaks;
  const press = (b, on, text) => { b.setAttribute("aria-pressed", `${on}`); put(b, text); };
  press($("live-mute"), c.muted, c.muted ? "Microphone on" : "Microphone off");
  for (const x of ["camera", "screen"]) { const on = !!c.film && c.film.what === x; press($(`live-${x}`), on, `${on ? "Stop" : "Show"} ${x}`); $(`live-${x}`).disabled = !going || !state.pictures; }
  show($("live-film"), !!c.film);
  const s = [...c.times].sort((a, b) => a - b), n = s.length;
  put($("live-numbers"), n < 3 ? "" : `${n} seconds, 95 of 100 took at most ${Math.round(s[Math.floor(n * .95)])} ms, the slowest ${Math.round(s[n - 1])} ms; ${c.sound.gaps || "no"} gap${c.sound.gaps === 1 ? "" : "s"} in the sound`);
}
/// Opens the box, where a click then begins the conversation.
function wantCall() { if (writing) return; wanted = true; drawCall(); if (!$("live-go").hidden) $("live-go").focus(); }
$("live-open").onclick = wantCall;
$("live-leave").onclick = () => { wanted = false; drawCall(); $("text").focus(); };
$("live-end").onclick = () => { if (call) finish(call, ""); };
$("live-stop").onclick = interrupt;
$("live-mute").onclick = () => { if (call) { call.muted = !call.muted; drawCall(); } };
$("live-camera").onclick = () => toggleFilm("camera");
$("live-screen").onclick = () => toggleFilm("screen");
addEventListener("keydown", e => { if (e.code === "Space" && call && page === "chat" && !/^(INPUT|TEXTAREA|SELECT|BUTTON|SUMMARY)$/.test(e.target.tagName)) { e.preventDefault(); interrupt(); } });
addEventListener("pagehide", () => { if (call) finish(call, ""); });
for (const [id, key] of [["live-about", "live-about"], ["live-see", "live-see"]]) { try { $(id).value = localStorage.getItem(key) || ""; } catch (e) { /* no memory */ } $(id).onchange = () => { try { localStorage.setItem(key, $(id).value); } catch (e) { /* only for now */ } }; }
try { $("live-tools").checked = localStorage.getItem("live-tools") !== "off"; } catch (e) { /* on */ }
$("live-tools").onchange = () => { try { localStorage.setItem("live-tools", $("live-tools").checked ? "on" : "off"); } catch (e) { /* only for now */ } };

// ---------------------------------------------------------------- recordings for the chat
const SOUND = /\.(wav|mp3|m4a|ogg|opus|flac|aac|wma|webm)$/i;
const isSound = f => f.kind === "sound" && /^data:audio\//.test(f.data);
/// A recording as a WAV file: 16 bits, one channel.
function wavOf(pieces) {
  const n = pieces.reduce((s, p) => s + p.length, 0), b = new DataView(new ArrayBuffer(44 + 2 * n)), word = (at, s) => [...s].forEach((c, i) => b.setUint8(at + i, c.charCodeAt(0)));
  word(0, "RIFF"); b.setUint32(4, 36 + 2 * n, true); word(8, "WAVEfmt "); b.setUint32(16, 16, true); b.setUint16(20, 1, true); b.setUint16(22, 1, true); b.setUint32(24, HEARS, true); b.setUint32(28, 2 * HEARS, true); b.setUint16(32, 2, true); b.setUint16(34, 16, true); word(36, "data"); b.setUint32(40, 2 * n, true);
  let at = 44;
  for (const p of pieces) for (const x of p) { b.setInt16(at, Math.max(-1, Math.min(1, x)) * 32767, true); at += 2; }
  return new Uint8Array(b.buffer);
}
let taping = null; // the recording that is being made: {pieces, stop}
const MOST_TAPED = 600; // seconds
async function tape() {
  if (taping || call) return;
  const t = taping = { pieces: [], stop: null };
  drawTape();
  try { t.stop = await listen(a => { t.pieces.push(a); drawTape(loudness(a)); if (t.pieces.length >= 10 * MOST_TAPED) taped(true); }, () => taped(true)); }
  catch (e) { complain(noMic(e)); if (taping === t) taping = null; drawTape(); return; }
  if (taping !== t) t.stop();
}
function taped(keepIt) {
  const t = taping;
  if (!t) return;
  taping = null; if (t.stop) t.stop();
  if (keepIt && t.pieces.length > 2) { const w = wavOf(t.pieces); files.push({ name: `Recording, ${time(t.pieces.length / 10)}`, kind: "sound", data: `data:audio/wav;base64,${base64Of(w)}`, size: w.length }); }
  drawTape(); drawFiles(); $("text").focus();
}
function drawTape(level) {
  show($("tape"), !!taping);
  if (taping) { put($("tape-time"), `Recording, ${time(taping.pieces.length / 10)}`); $("tape-level").firstChild.style.width = `${100 * (level || 0)}%`; }
}
$("tape-keep").onclick = () => taped(true);
$("tape-drop").onclick = () => taped(false);

// ---------------------------------------------------------------- spoken answers, and hearing recordings again
const aloud = speaker(() => drawChatState());
const AGAIN = {}; // stands for what is heard again
async function hearSound(sound) { aloud.quiet(); await aloud.open(); aloud.play(sound, AGAIN); drawChatState(); }
async function hearFile(f) {
  try {
    const c = new OfflineAudioContext(1, 1, RATE), b = await c.decodeAudioData(bytesOf(f.data.split(",")[1]).buffer);
    await hearSound(b.getChannelData(0).slice());
  } catch (e) { complain("The browser cannot play this recording. The model may still be able to hear it."); }
}
/// The sound of an answer in 16 bits, as it comes.
function speakOn(a, text) {
  const b = bytesOf(text), x = new Int16Array(b.buffer, 0, b.length >> 1), f = Float32Array.from(x, v => v / 32768);
  (a.sound = a.sound || []).push(f);
  aloud.play(f, a);
}
function hearAgain(a) { const n = a.sound.reduce((s, p) => s + p.length, 0), all = new Float32Array(n); let at = 0; for (const p of a.sound) { all.set(p, at); at += p.length; } hearSound(all); }
const speaksUp = () => talker() && kept("speak") === "on" && !!(state && state.speaks);
/// The switch in the menu. Without a loaded voice it opens the box that loads one.
function switchSpeech() {
  const on = kept("speak") !== "on";
  kept("speak", on ? "on" : "");
  if (!on) aloud.quiet(); else if (running() && !state.speaks) wantCall();
  syncComposerMenus();
}
