"""What can go wrong in a conversation on the page."""
import sys,time; sys.path.insert(0,"F:/minicpm-ref/scripts"); from uilib import *
W="F:/minicpm-ref/uitest/wav/"; ready()
def begin(g): g.goto(U+"/#chat"); until(g,"models.length>0 && state && state.engine==='ready'"); g.click("#live-open"); g.click("#live-go")
msg = lambda g: g.inner_text("#message span") if g.is_visible("#message") else ""
with page() as g:
    for name in ("NotAllowedError","NotFoundError"):
        g.add_init_script(f"navigator.mediaDevices.getUserMedia = async () => {{ throw new DOMException('x', '{name}') }}"); begin(g); time.sleep(.6); print(name, "|", msg(g), "| box again:", g.is_visible("#live-go"), "| call:", g.evaluate("!!call")); g.goto("about:blank")
with page(W+"talk-story.wav") as g:
    begin(g); until(g,"call && call.message")
    h = g.context.new_page(); h.goto(U+"/#chat"); until(h,"models.length>0 && state"); h.click("#live-open"); h.click("#live-go"); time.sleep(3.5); print("second tab |", msg(h), "|", h.evaluate("!!call"))
    h.click("#live-leave"); h.fill("#text","Hello"); h.click("#send"); time.sleep(1.5); print("typed in it |", h.evaluate("talk.at(-1).error")); h.close()
    g.click("a[href='#status']"); time.sleep(.5); print("goes on behind another page:", g.evaluate("!!call")); g.screenshot(path=SHOTS+"behind.png"); g.click("a[href='#chat']")
    g.click("#new"); time.sleep(.5); print("new chat meanwhile:", g.evaluate("[!!call, chat === call.home, call.home.messages.length]")); g.click("#chats .open >> nth=0") if g.query_selector("#chats .open") else None; time.sleep(.5)
    n = api("/api/state"); api("/api/stop", {}); time.sleep(1.5); print("model stopped |", msg(g), "|", g.evaluate("[!!call, document.querySelector('.live-off')?.textContent]")); print("errors", g.errors)
ready()
with page(W+"see.wav") as g:
    begin(g); until(g,"call && call.message"); time.sleep(1); g.goto("about:blank"); time.sleep(1.2)
    begin(g); until(g,"call && call.message"); time.sleep(1); print("left and came back:", g.evaluate("!!call")); i = g.evaluate("call.home.id"); g.evaluate("dropChat('%s')" % i); time.sleep(1); print("deleted meanwhile:", g.evaluate("[!!call, chats.some(c => c.id === '%s')]" % i)); print("errors", g.errors)
with page(size=(390, 780)) as g:
    g.goto(U+"/#chat"); until(g,"models.length>0 && state"); g.click("#live-open"); g.screenshot(path=SHOTS+"small-box.png"); g.click("#live-go"); until(g,"call && call.message"); time.sleep(1); g.screenshot(path=SHOTS+"small.png"); g.click("#live-end"); print("wider than the window:", g.evaluate("document.documentElement.scrollWidth > innerWidth"))
