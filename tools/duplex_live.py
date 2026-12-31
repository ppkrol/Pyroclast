#!/usr/bin/env python3
"""A page to talk to MiniCPM-o with a microphone, to try live conversations out. It is served from this PC only.

    python tools/duplex_live.py [--server 127.0.0.1:8083] [--port 8084] [--play FILE.wav]

Start the server first (serve --voice on). The browser takes the loudspeaker's echo out of what the microphone hears; headphones do it better.
--play: this recording is heard instead of the microphone, for a test without one.
Only the standard library."""
import argparse, http.server, webbrowser

PAGE = r"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Live conversation</title><meta name="viewport" content="width=device-width">
<style>
:root{color-scheme:light dark;font:16px/1.5 system-ui,sans-serif}body{max-width:44rem;margin:2rem auto;padding:0 1rem}
button,select,input{font:inherit;padding:.5rem .9rem;border-radius:.5rem;border:1px solid #8886}button{cursor:pointer}button:disabled{opacity:.4;cursor:default}
#go{background:#1a7f4b;color:#fff;border:0}#go.on{background:#b3372f}.row{display:flex;gap:.6rem;flex-wrap:wrap;align-items:center;margin:.8rem 0}
#state{display:inline-flex;align-items:center;gap:.5rem}#dot{width:.8rem;height:.8rem;border-radius:50%;background:#888}#dot.hear{background:#2a8bd8}#dot.speak{background:#1a7f4b}
#level{width:8rem;height:.5rem;background:#8883;border-radius:9px;overflow:hidden}#level i{display:block;height:100%;width:0;background:#2a8bd8}
#log{white-space:pre-wrap;border-top:1px solid #8884;margin-top:1rem;padding-top:1rem;min-height:12rem}#log p{margin:.3rem 0}#log .off{opacity:.55}small{opacity:.7}video{max-width:12rem;border-radius:.5rem}
</style>
<h1>Live conversation</h1>
<div class="row"><button id="go">Start</button><button id="hush" disabled>Interrupt (space)</button>
<select id="see"><option value="">sound only</option><option value="camera">with the camera</option><option value="screen">with the screen</option></select>
<span id="state"><span id="dot"></span><span id="what">not connected</span></span><span id="level" title="microphone"><i></i></span></div>
<div class="row"><input id="system" style="flex:1" placeholder="What it should know (optional), e.g.: You are a friendly English teacher."></div>
<video id="film" muted playsinline hidden></video>
<small id="numbers">Speak English. Use headphones if it answers itself.</small><div id="log"></div>
<script>
const SERVER = "@@SERVER@@", FILE = @@FILE@@, $ = i => document.getElementById(i);
let ws, mic, into, out, film, timer, end = 0, playing = [], turn = null, turns = [], aloud = true, times = [], gaps = 0;
const say = (t, c) => { const p = document.createElement("p"); p.textContent = t; if (c) p.className = c; $("log").append(p); p.scrollIntoView({block: "end"}); return p; };
const state = (t, c) => { $("what").textContent = t; $("dot").className = c || ""; };
const b64 = a => { const b = new Uint8Array(a.buffer, a.byteOffset, a.byteLength); let s = ""; for (let i = 0; i < b.length; i += 8192) s += String.fromCharCode(...b.subarray(i, i + 8192)); return btoa(s); };
function quiet() { for (const n of playing) try { n.stop(); } catch {} playing = []; end = 0; turns = []; turn = null; }
function hush() { if (!ws || ws.readyState !== 1) return; ws.send('{"type":"response.cancel"}'); const l = turns.findLast(t => t.line)?.line; quiet(); if (l) l.textContent += " \u2014 (interrupted)"; }
// The words of a second come before their sound, and the voice says them later still: measured with the model's own ears, from about 0.4 s after the
// beginning of that second's sound to 1.4 s after it. So a word waits until then, and none is shown before the voice is heard. What is never said is not shown.
const LATER = 0.4, PACE = 0.045;                       // and nobody says a letter faster than PACE
function words(text) { turn ??= (turns.push({held: [], due: [], voice: 0, last: 0, over: false, line: null}), turns.at(-1)); turn.held.push({text, from: null}); }
function timed(from, sound) {                         // the sound of a second is on its way: when its words are due
  const t = turn; if (!t) return;
  t.held.filter(h => h.from === null).reverse().forEach((h, i) => { h.from = from - i; });  // seconds with too few words had no sound of their own
  if (!t.voice) { const i = sound.findIndex(x => Math.abs(x) > 0.02); if (i < 0) return; t.voice = from + i / 24000; }
  for (const h of t.held) {
    const all = h.text.match(/\s*\S+/g) ?? [h.text]; let n = 0;
    for (const w of all) { const at = Math.max(t.last, t.voice, h.from + LATER + n / h.text.length); t.due.push([at, w]); t.last = at + w.length * PACE; n += w.length; }
  }
  t.held = [];
}
function show() {
  const now = out ? out.currentTime - (out.outputLatency || 0) : 0;
  for (const t of turns) while (t.due.length && t.due[0][0] <= now) { t.line ??= say(""); t.line.textContent += t.due.shift()[1]; }
  turns = turns.filter(t => !t.over || t.due.length);
}
setInterval(show, 40);
function play(text) {
  const b = Uint8Array.from(atob(text), c => c.charCodeAt(0)), f = new Float32Array(b.buffer), a = out.createBuffer(1, f.length, 24000), n = out.createBufferSource();
  a.copyToChannel(f, 0); n.buffer = a; n.connect(out.destination);
  const now = out.currentTime;
  if (end && now > end) gaps++;
  if (end < now) end = now + 0.2;                     // what is kept in hand against delays
  timed(end, f); n.start(end); end += a.duration; playing.push(n); n.onended = () => { playing = playing.filter(x => x !== n); };
}
function told(t) {
  const e = JSON.parse(t.data);
  if (e.type === "session.created") { aloud = e.speech; state("listening", "hear"); say("connected" + (e.speech ? "" : " (no voice: start the server with --voice on)"), "off"); return; }
  if (e.type === "session.closed") { say("closed: " + e.reason + (e.diagnostic ? " \u2014 " + e.diagnostic.message : ""), "off"); return; }
  if (e.reason === "cancelled") return;
  if (e.kind === "text") words(e.text);
  if (e.kind === "audio") play(e.audio);
  if (e.kind === "listen") { state("listening", "hear"); if (!playing.length) end = 0; }
  if (e.type === "response.done") { state("speaking", "speak"); if (e.end_of_turn || !aloud) { if (turn) { const t = turn; for (const h of t.held) t.due.push([t.last, h.text]); t.held = []; for (const d of t.due) d[0] = Math.min(d[0], end); if (e.end_of_turn) { t.over = true; turn = null; } } } if (e.end_of_turn) { const at = end; setTimeout(() => { if (end === at) end = 0; }, Math.max(0, (end - out.currentTime) * 1000)); } }
  if (e.metrics && e.unit_index !== undefined && (e.kind === "listen" || e.type === "response.done")) {
    times.push(e.metrics.wall_clock_ms); const s = [...times].sort((a, b) => a - b);
    $("numbers").textContent = `${times.length} s \u00b7 last second ${e.metrics.wall_clock_ms.toFixed(0)} ms, 95% within ${s[Math.floor(s.length * .95)].toFixed(0)} ms, worst ${s.at(-1).toFixed(0)} ms \u00b7 ${gaps} gaps \u00b7 chance of speaking ${e.metrics.p_speak.toFixed(2)} \u00b7 ${e.metrics.kv_cache_length} tokens`;
  }
}
async function start() {
  times = []; gaps = 0; $("go").disabled = true;
  try {
    if (FILE) { const c = new AudioContext(), d = c.createMediaStreamDestination(), n = c.createBufferSource(); n.buffer = await c.decodeAudioData(await (await fetch("/play.wav")).arrayBuffer()); n.connect(d); mic = d.stream; await c.resume(); setTimeout(() => n.start(), 1500); }
    else mic = await navigator.mediaDevices.getUserMedia({audio: {echoCancellation: true, noiseSuppression: true, autoGainControl: true, channelCount: 1}});
    const see = $("see").value;
    if (see) { film = see === "camera" ? await navigator.mediaDevices.getUserMedia({video: {width: 640}}) : await navigator.mediaDevices.getDisplayMedia({video: true}); const v = $("film"); v.srcObject = film; v.hidden = false; await v.play(); }
    into = new AudioContext({sampleRate: 16000}); out = new AudioContext({sampleRate: 24000}); await out.resume();
    const code = "registerProcessor('mic',class extends AudioWorkletProcessor{constructor(){super();this.a=new Float32Array(1600);this.n=0}process(i){const x=i[0][0];if(x)for(const v of x){this.a[this.n++]=v;if(this.n==1600){this.port.postMessage(this.a.slice());this.n=0}}return true}})";
    await into.audioWorklet.addModule(URL.createObjectURL(new Blob([code], {type: "text/javascript"})));
  } catch (x) { say("No microphone or picture: " + x.message, "off"); $("go").disabled = false; stop(); return; }
  state("connecting"); ws = new WebSocket(`ws://${SERVER}/v1/realtime`); ws.onmessage = told; ws.onclose = () => { stop(); };
  ws.onerror = () => say(`No answer from ${SERVER}. Is the server running, with --voice on?`, "off");
  ws.onopen = () => {
    const p = {mode: "full_duplex", config: {}}; if ($("system").value.trim()) p.system_prompt = $("system").value.trim();
    ws.send(JSON.stringify({type: "session.init", payload: p}));
    const node = new AudioWorkletNode(into, "mic"), c = document.createElement("canvas"); let n = 0;
    into.createMediaStreamSource(mic).connect(node);
    node.port.onmessage = ({data}) => {
      if (ws?.readyState !== 1) return;
      const input = {audio: b64(data)}, v = $("film");
      if (film && n++ % 10 === 0 && v.videoWidth) { const k = Math.min(1, 640 / Math.max(v.videoWidth, v.videoHeight)); c.width = v.videoWidth * k; c.height = v.videoHeight * k; c.getContext("2d").drawImage(v, 0, 0, c.width, c.height); input.video_frames = [c.toDataURL("image/jpeg", .85).split(",")[1]]; }
      ws.send(JSON.stringify({type: "input.append", input}));
      $("level").firstChild.style.width = Math.min(100, Math.sqrt(data.reduce((a, x) => a + x * x, 0) / data.length) * 400) + "%";
    };
    $("go").disabled = false; $("go").textContent = "End"; $("go").className = "on"; $("hush").disabled = false; $("see").disabled = $("system").disabled = true;
  };
}
function stop() {
  if (ws) { if (ws.readyState === 1) ws.send('{"type":"session.close"}'); const w = ws; ws = null; setTimeout(() => w.close(), 300); }
  quiet(); for (const s of [mic, film]) s?.getTracks().forEach(t => t.stop()); mic = film = null; $("film").hidden = true; into?.close().catch(() => {}); into = null;
  state("not connected"); $("go").disabled = false; $("go").textContent = "Start"; $("go").className = ""; $("hush").disabled = true; $("see").disabled = $("system").disabled = false; $("level").firstChild.style.width = 0;
}
$("go").onclick = () => ws ? stop() : start(); $("hush").onclick = hush;
addEventListener("keydown", e => { if (e.code === "Space" && ws && e.target.tagName !== "INPUT") { e.preventDefault(); hush(); } });
</script></html>"""

def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--server", default="127.0.0.1:8083"); a.add_argument("--port", type=int, default=8084); a.add_argument("--no-browser", action="store_true"); a.add_argument("--play")
    a = a.parse_args()
    if not all(c.isalnum() or c in ".:-[]" for c in a.server): raise SystemExit("--server HOST:PORT")
    page = PAGE.replace("@@SERVER@@", a.server).replace("@@FILE@@", "true" if a.play else "false").encode()
    files = {"/": ("text/html; charset=utf-8", page)} | ({"/play.wav": ("audio/wav", open(a.play, "rb").read())} if a.play else {})
    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            kind, body = files.get(self.path, ("text/plain", b""))
            self.send_response(200 if body else 404); self.send_header("Content-Type", kind); self.send_header("Content-Length", str(len(body))); self.send_header("Cache-Control", "no-store"); self.end_headers()
            self.wfile.write(body)
        def log_message(self, *_): pass
    s = http.server.ThreadingHTTPServer(("127.0.0.1", a.port), H)
    url = f"http://localhost:{a.port}/"
    print(f"{url}  (Ctrl+C ends it)")
    if not a.no_browser: webbrowser.open(url)
    try: s.serve_forever()
    except KeyboardInterrupt: pass

if __name__ == "__main__": main()
