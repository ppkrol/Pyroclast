"""Another model on the page: nothing of MiniCPM-o shows, and its chat works as before. Then back, with the model chosen in the menu."""
import sys,time; sys.path.insert(0,"F:/minicpm-ref/scripts"); from uilib import *
name = sys.argv[1]; ready(name, False)
with page() as g:
    g.goto(U+"/#chat"); until(g,"models.length>0 && state && state.engine==='ready'"); bodies=[]; g.on("request", lambda r: bodies.append(json.loads(r.post_data)) if r.url.endswith("/api/chat") else None)
    g.click("#plus-btn"); print("menu:", g.inner_text("#plus-menu").split("\n"), "| live:", g.is_visible("#live-open"), g.is_visible("#live")); g.keyboard.press("Escape")
    g.click("#effort-menu-btn"); print("effort:", g.inner_text("#effort-menu").split("\n")); g.click("#effort-menu [data-effort=low]")
    g.fill("#text","What is 17 times 23? Answer with the number only."); g.click("#send"); until(g,"talk.length===2 && talk[1].done",60); print(g.evaluate("[talk[1].content, talk[1].error, talk[1].numbers]"), {k:v for k,v in bodies[-1].items() if k!="messages"}, bodies[-1]["messages"])
    g.screenshot(path=SHOTS+"other.png"); print("kept:", g.evaluate("[localStorage.getItem('effort'), localStorage.getItem('think')]"), "errors", g.errors)
