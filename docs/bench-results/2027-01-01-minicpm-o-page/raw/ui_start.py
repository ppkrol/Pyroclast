"""From nothing to a conversation, only with clicks: the model without its voice, the box that loads it, and the first answer."""
import time, sys; sys.path.insert(0, "F:/minicpm-ref/scripts"); from uilib import *
while api("/api/models")["busy"]: time.sleep(.5)
m = next(m for m in api("/api/models")["models"] if m["name"] == "MiniCPM-o-5_5-Q4_K_M")
api("/api/settings", {"id": m["id"], "values": {}})
if api("/api/state")["engine"] != "none": api("/api/stop", {})
with page("F:/minicpm-ref/duplexdata/tools/say-sky.wav") as g:
    g.goto(U + "/#chat"); until(g, "models.length > 0 && state"); time.sleep(1)
    g.screenshot(path=SHOTS + "a-chat.png")
    g.click("#model-menu-btn"); g.click("#model-menu >> text=MiniCPM-o >> nth=0"); g.screenshot(path=SHOTS + "b-picked.png")
    print("live button:", g.is_visible("#live-open"), "| effort:", g.inner_text("#effort-menu-btn"))
    g.click("#live-open"); g.screenshot(path=SHOTS + "c-box.png"); print(g.inner_text("#live"))
    t = time.time(); g.click("#live-go"); until(g, "state.engine === 'loading'"); g.screenshot(path=SHOTS + "d-loading.png")
    until(g, "state.engine === 'ready'", 120); time.sleep(.6); print("loaded after", round(time.time() - t, 1), api("/api/state")["speaks"]); g.screenshot(path=SHOTS + "e-ready.png")
    g.click("#live-go"); g.wait_for_selector(".live-head", timeout=20000); time.sleep(9); g.screenshot(path=SHOTS + "f-talk.png")
    print(g.inner_text(".said.live"), "\n", g.inner_text("#live-numbers")); g.click("#live-end"); time.sleep(.7); g.screenshot(path=SHOTS + "g-over.png")
    print("errors", g.errors)
