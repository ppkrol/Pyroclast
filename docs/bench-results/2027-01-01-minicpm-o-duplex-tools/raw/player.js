// player.js duplex_live.py: the page's own player with a clock of ours. Two answers, the second right behind the first, whose last piece is short; times as measured.
const fs = require("fs"), s = fs.readFileSync(process.argv[2], "utf8"), js = s.slice(s.indexOf("<script>") + 8, s.indexOf("</script>")).replace("@@FILE@@", "false").replace("@@SERVER@@", "x");
const timers = []; let T = 0;
const el = () => ({style: {}, firstChild: {style: {}}, classList: {}, append() {}, scrollIntoView() {}, set onclick(f) {}, checked: true, value: "", textContent: ""});
const env = {document: {getElementById: el, createElement: el}, addEventListener() {}, setInterval() {}, setTimeout: (f, ms) => timers.push([T + ms / 1000, f]), clearTimeout() {}, WebSocket: class {}, navigator: {}, AudioContext: class {}, performance: {now: () => T * 1000}};
const P = new Function(...Object.keys(env), js + "\n;return {told, set out(x) { out = x; }, get gaps() { return gaps; }, get end() { return end; }, get playing() { return playing; }};")(...Object.values(env));
const nodes = [];
P.out = {get currentTime() { return T; }, outputLatency: 0, createBuffer: (c, n, r) => ({duration: n / r, copyToChannel() {}}), createBufferSource() { const n = {connect() {}, start(at) { n.at = at; nodes.push(n); }, stop() {}}; return n; }};
const go = t => { for (;;) { const e = [...timers.map((x, i) => [x[0], () => { timers.splice(i, 1); x[1](); }]), ...nodes.filter(n => !n.done).map(n => [n.at + n.buffer.duration, () => { n.done = 1; n.onended(); }])].filter(x => x[0] <= t).sort((a, b) => a[0] - b[0])[0]; if (!e) break; T = Math.max(T, e[0]); e[1](); } T = t; };
const ev = o => P.told({data: JSON.stringify(o)}), sound = sec => Buffer.from(new Float32Array(Math.round(sec * 24000)).fill(0.1).buffer).toString("base64");
const run = (name, pieces) => {        // [answer, when it comes, seconds of sound, last of its answer]
  const g = P.gaps, left = [];
  for (const [a, at, sec, over] of pieces) { go(at); left.push(P.end ? Math.round((P.end - T) * 1000) : null); ev({type: "response.output.delta", kind: "audio", response_id: a, unit_index: 1, audio: sound(sec)}); ev({type: "response.done", response_id: a, end_of_turn: over, unit_index: 1}); }
  go(T + 5); console.log(`${name}: ${P.gaps - g} gaps, left in hand ${left.join(" ")}`); return P.gaps - g;
};
ev({type: "session.created", speech: true, tools: true});
let bad = 0;
bad += run("one answer", [["a", 10.23, 1, 0], ["a", 11.25, 1, 0], ["a", 12.2, .6, 1]]);
bad += run("an answer right behind another", [["b", 30.18, 1, 0], ["b", 31.13, .76, 1], ["c", 32.1, 1, 0], ["c", 33.25, 1, 0], ["c", 34.2, .5, 1]]);
bad += run("the same, a little shorter", [["d", 50.18, 1, 0], ["d", 51.13, .6, 1], ["e", 52.1, 1, 0], ["e", 53.25, 1, 0], ["e", 54.2, .5, 1]]);
const late = run("a real gap is still counted", [["f", 70.2, 1, 0], ["f", 71.6, 1, 1]]);
console.log(bad ? "FAILED" : "ok", late === 1 ? "ok" : "FAILED");
