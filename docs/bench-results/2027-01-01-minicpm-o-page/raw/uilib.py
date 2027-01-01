"""The page in a real Chrome of its own (new profile every time), with a recording in place of the microphone. Page files come from the worktree, so that a change needs no new build."""
import json, time, sys, contextlib, urllib.request
from playwright.sync_api import sync_playwright
U = "http://127.0.0.1:8290"; SRC = "F:/Pyroclast/.claude/worktrees/minicpm-o/src/ui/page/"; SHOTS = "F:/minicpm-ref/uitest/shots/"
KIND = {"js": "text/javascript", "css": "text/css"}
def served(f): return lambda r: r.fulfill(status=200, content_type=KIND[f.split(".")[1]], body=open(SRC + f, encoding="utf8").read())
def api(path, body=None):
    r = urllib.request.Request(U + path, None if body is None else json.dumps(body).encode(), {"Origin": U, "Content-Type": "application/json"})
    try: return json.loads(urllib.request.urlopen(r, timeout=60).read())
    except urllib.error.HTTPError as e: raise SystemExit(f'{path}: {e.read().decode()}')
@contextlib.contextmanager
def page(wav=None, fresh=True, size=(1280, 860), headless=True, loop=False, extra=()):
    with sync_playwright() as p:
        a = ["--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream", "--autoplay-policy=user-gesture-required", "--mute-audio", *extra]
        if wav: a.append(f"--use-file-for-fake-audio-capture={wav}" + ("" if loop else "%noloop"))
        b = p.chromium.launch(channel="chrome", headless=headless, args=a)
        c = b.new_context(viewport={"width": size[0], "height": size[1]}); g = c.new_page(); g.errors = []
        g.on("pageerror", lambda e: g.errors.append(str(e))); g.on("console", lambda m: g.errors.append(m.text) if m.type == "error" else None)
        # Chrome's own fake camera ends at once here. This one shows a red circle, and from the 14th second on a blue square
        g.add_init_script("""(() => { const real = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices);
          navigator.mediaDevices.getUserMedia = async q => { if (!q.video) return real(q); const c = document.createElement("canvas"); c.width = 640; c.height = 480; const t0 = performance.now(), g = c.getContext("2d");
            setInterval(() => { g.fillStyle = "white"; g.fillRect(0, 0, 640, 480); if (performance.now() - t0 < 14000) { g.fillStyle = "red"; g.beginPath(); g.arc(320, 240, 150, 0, 7); g.fill(); } else { g.fillStyle = "blue"; g.fillRect(180, 100, 280, 280); } }, 50);
            return c.captureStream(20); }; })()""")
        if fresh:
            for f in ("ui.js", "get.js", "live.js", "mic.js", "chat.js", "ui.css"):
                g.route(f"**/{f}", served(f))
        try: yield g
        finally: b.close()
def ready(model="MiniCPM-o-5_5-Q4_K_M", voice=True):
    s = api("/api/state")
    if s["engine"] == "ready" and s["name"] == model and s["speaks"] == voice: return
    while api("/api/models")["busy"]: time.sleep(.5)
    m = next(m for m in api("/api/models")["models"] if m["name"] == model)
    api("/api/settings", {"id": m["id"], "values": {"voice": "on"} if voice and m["who"] == "c" else {}})
    api("/api/start", {"id": m["id"]})
    while (s := api("/api/state"))["engine"] == "loading": time.sleep(.5)
    assert s["engine"] == "ready", s["why"]

def until(g, what, seconds=30):
    """wait_for_function needs eval, which the page's own rules forbid."""
    t = time.time()
    while not g.evaluate(what):
        if time.time() - t > seconds: raise SystemExit(f"never: {what} | {g.errors} | {g.inner_text('#message')}")
        time.sleep(.1)
