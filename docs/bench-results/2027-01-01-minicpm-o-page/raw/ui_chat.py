"""The ordinary chat with MiniCPM-o: a typed question, thinking on and off, a spoken answer and silence, a recording from the microphone and from a file, and a saved conversation opened again."""
import sys,time; sys.path.insert(0,"F:/minicpm-ref/scripts"); from uilib import *
W="F:/minicpm-ref/uitest/wav/"; ready()
def ask(g, text, wait=60):
    n = g.evaluate("talk.length"); g.fill("#text", text); g.click("#send"); until(g, f"talk.length === {n}+2 && talk.at(-1).done && !writing", wait); return g.evaluate("(({content,error,thoughts,numbers,sound})=>({content,error,thoughts,numbers,sound:sound?sound.reduce((s,p)=>s+p.length,0)/24000:0}))(talk.at(-1))")
with page(W+"see.wav") as g:
    g.goto(U+"/#chat"); until(g,"models.length>0 && state && state.engine==='ready'"); bodies=[]; g.on("request", lambda r: bodies.append(json.loads(r.post_data)) if r.url.endswith("/api/chat") else None)
    print("plain", ask(g,"What is 17 times 23? Answer with the number only.")); print("  sent", {k:v for k,v in bodies[-1].items() if k!="messages"})
    g.click("#effort-menu-btn"); print("menu:", g.inner_text("#effort-menu").split("\n")); g.click("#effort-menu [data-effort=on]"); print("thinking", ask(g,"What is 18 times 23? Answer with the number only.")); print("  sent", bodies[-1]["reasoning_effort"], "| others keep:", g.evaluate("localStorage.getItem('effort')"))
    g.click("#effort-menu-btn"); g.click("#effort-menu [data-effort=off]")
    g.click("#plus-btn"); g.screenshot(path=SHOTS+"menu.png"); g.click("#menu-speak"); print("spoken", ask(g,"Say in two sentences why the sky is blue.")); print("  plays:", g.evaluate("[aloud.busy, aloud.gaps]"), "halt visible:", g.is_visible("#halt"), g.get_attribute("#halt","title")); g.screenshot(path=SHOTS+"spoken.png")
    g.click("#halt"); time.sleep(.3); print("  after stop:", g.evaluate("aloud.busy"), g.is_visible("#halt")); g.click(".said:last-child .hear"); time.sleep(.5); print("  again:", g.evaluate("aloud.busy")); g.click("#halt"); g.click("#plus-btn"); g.click("#menu-speak")
    g.click("#plus-btn"); g.click("#menu-tape"); time.sleep(8); g.screenshot(path=SHOTS+"tape.png"); print("taping:", g.inner_text("#tape-time")); g.click("#tape-keep"); print("files:", g.inner_text("#files").replace("\n"," ")); print("heard", ask(g,"Write down word for word what I say in the recording.")); g.screenshot(path=SHOTS+"heard.png")
    g.set_input_files("#pick", W+"web.wav"); time.sleep(.5); print("from a file", ask(g,"And this one?")); g.click(".said.user:nth-last-child(2) .hear"); time.sleep(.5); print("  played:", g.evaluate("aloud.busy")); g.evaluate("aloud.quiet()")
    live = next(c for c in api("/api/chats") if c["title"].startswith("Live")); g.evaluate("openChat('%s')" % live["id"]); time.sleep(.8); print("saved talk:", g.inner_text(".said.live")[:200].replace("\n"," ")); g.screenshot(path=SHOTS+"saved.png")
    print("errors", g.errors)
