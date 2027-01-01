"""ui_talk.py WAV SECONDS [camera|screen] [web] [hush=SECOND] [model=NAME]: a conversation on the page with a recording in place of the microphone; what was said, the numbers, pictures of the page."""
import sys, time; sys.path.insert(0, "F:/minicpm-ref/scripts"); from uilib import *
wav, secs, more = sys.argv[1], int(sys.argv[2]), sys.argv[3:]; opt = dict(x.split("=") for x in more if "=" in x)
see = next((x for x in more if x in ("camera", "screen")), ""); tag = opt.get("tag", "talk"); ready(opt.get("model", "MiniCPM-o-5_5-Q4_K_M"))
with page(wav, size=(1280, 860), loop="loop" in more) as g:
    g.goto(U + "/#chat"); until(g, "models.length > 0 && state && !scanning"); g.evaluate("setWeb(%s)" % ("true" if "web" in more else "false"))
    g.click("#live-open"); g.select_option("#live-see", see); g.click("#live-go"); until(g, "call && call.message", 20); t = time.time(); hushed = False
    while time.time() - t < secs:
        time.sleep(.25)
        if "hush" in opt and not hushed and time.time() - t > float(opt["hush"]) and g.evaluate("call.sound.busy"): g.keyboard.press("Space"); hushed = True; time.sleep(.2); print("after the interruption:", g.evaluate("[call.sound.busy, call.state, call.deaf]")); g.screenshot(path=SHOTS + tag + "-hush.png")
        if g.evaluate("!call"): print("ENDED after", time.time() - t); break
    g.screenshot(path=SHOTS + tag + ".png"); print(g.inner_text("#live-numbers"))
    print("frames:", g.evaluate("call && call.film ? call.film.n : 0"))
    if g.evaluate("!!call"): g.click("#live-end")
    time.sleep(.8); print(g.inner_text(".said.live")); print("errors", g.errors, "| message:", g.inner_text("#message span") if g.is_visible("#message") else "")
    g.reload(); time.sleep(1.5); print("after a reload:", len(g.inner_text("#talk")), "letters;", g.inner_text("#chats").replace("\n", " ")[:120])
