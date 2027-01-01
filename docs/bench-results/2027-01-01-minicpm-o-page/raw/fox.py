"""fox.py WAV SECONDS: the same conversation in the real Firefox (its own empty profile, without a window), by its Marionette protocol. The page's files come from the program itself."""
import socket, json, subprocess, tempfile, time, sys, base64, os; sys.path.insert(0, "F:/minicpm-ref/scripts"); from uilib import *
wav, secs = sys.argv[1], int(sys.argv[2]); ready()
d = tempfile.mkdtemp(prefix="fox"); open(d + "/user.js", "w").write("".join(f"user_pref({json.dumps(k)}, {json.dumps(v)});\n" for k, v in {"marionette.port": 2829, "media.navigator.permission.disabled": True, "media.navigator.streams.fake": True, "media.getusermedia.camera.fake.force": True, "media.getdisplaymedia.screencapturekit.enabled": False, "media.autoplay.default": 0, "media.volume_scale": "0.0", "browser.shell.checkDefaultBrowser": False, "datareporting.policy.dataSubmissionEnabled": False, "toolkit.telemetry.enabled": False, "app.update.disabledForTesting": True}.items()))
p = subprocess.Popen(["C:/Program Files/Mozilla Firefox/firefox.exe", "--marionette", "--headless", "--no-remote", "--profile", d], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
for _ in range(100):
    try: s = socket.create_connection(("127.0.0.1", 2829), 1); break
    except OSError: time.sleep(.2)
s.settimeout(40); f = s.makefile("rb"); n = 0
def read():
    k = b""
    while (c := f.read(1)) != b":": k += c
    return json.loads(f.read(int(k)))
hello = read()
def do(name, **a):
    global n; n += 1; b = json.dumps([0, n, name, a]).encode(); s.sendall(str(len(b)).encode() + b":" + b); r = read()
    if r[2]: raise SystemExit(f"{name}: {r[2]['error']} {r[2]['message'][:400]}")
    return r[3]
js = lambda code, *args: do("WebDriver:ExecuteScript", script=code, args=list(args), sandbox=None).get("value")
def wait(code, t=25):
    e = time.time() + t
    while not js("return !!(" + code + ")"):
        if time.time() > e: raise SystemExit("never: " + code + " | " + str(js("return document.getElementById('message').textContent")))
        time.sleep(.15)
click = lambda css: do("WebDriver:ElementClick", id=list(do("WebDriver:FindElement", using="css selector", value=css)["value"].values())[0])
try:
    print("Firefox", do("WebDriver:NewSession", capabilities={})["capabilities"]["browserVersion"])
    do("WebDriver:Navigate", url=U + "/#chat"); wait("document.getElementById('live-open') && !document.getElementById('live-open').hidden")
    # a recording instead of its test tone; the camera stays Firefox's own test picture
    js("""const real = navigator.mediaDevices.getUserMedia.bind(navigator.mediaDevices), b = Uint8Array.from(atob(arguments[0]), c => c.charCodeAt(0));
      navigator.mediaDevices.getUserMedia = async q => { if (!q.audio) return real(q); const c = new AudioContext(), d = c.createMediaStreamDestination(), n = c.createBufferSource(); n.buffer = await c.decodeAudioData(b.buffer.slice(0)); n.connect(d); await c.resume(); n.start(c.currentTime + 1); return d.stream; };""", base64.b64encode(open(wav, "rb").read()).decode())
    click("#live-open"); js("document.getElementById('live-see').value = arguments[0]", sys.argv[3] if len(sys.argv) > 3 else ""); click("#live-go"); wait("document.querySelector('.live-head')")
    if "behind" in sys.argv:  # as when a window is shared: this tab is not the one in front
        js("window.seen = new Set(); window.shots = 0; window.hid = 0; const d = HTMLCanvasElement.prototype.toDataURL; HTMLCanvasElement.prototype.toDataURL = function (...a) { const r = d.apply(this, a); window.shots++; window.hid += document.hidden; window.seen.add(r.length + r.slice(-400, -300)); return r; }")
        mine = do("WebDriver:GetWindowHandle")["value"]; new = do("WebDriver:NewWindow", type="tab", focus=True)["handle"]; do("WebDriver:SwitchToWindow", handle=new, focus=True); time.sleep(secs); do("WebDriver:SwitchToWindow", handle=mine, focus=False)
        print("pictures sent, of them while hidden, different ones:", js("return [window.shots, window.hid, window.seen.size]"))
    else: time.sleep(secs)
    print(js("return document.getElementById('live-numbers').textContent")); print("film:", js("const v = document.getElementById('live-film'); return [v.hidden, v.videoWidth]")); open(SHOTS + "fox.png", "wb").write(base64.b64decode(do("WebDriver:TakeScreenshot", full=False)["value"]))
    click("#live-end"); time.sleep(.6); print(js("return document.querySelector('.said.live').innerText")); print("message:", js("return document.getElementById('message').innerText"))
finally:
    try: do("Marionette:Quit", flags=["eForceQuit"])
    except BaseException: pass
    time.sleep(.5); p.terminate()
