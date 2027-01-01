"""Little conversations with the page's tools. A plan is a list of (second, what): a recording say-NAME.wav that begins then, or an event {"event": text}.
fast: as quickly as the seconds are answered. real: in real time, with a player that keeps 0.2 s in hand, like the page; how much it has left is noted for every piece."""
import sys, json, base64, struct, wave, time, threading; sys.path.insert(0, "F:/Pyroclast/.claude/worktrees/minicpm-o/tools"); sys.dont_write_bytecode = True
from duplex_bench import Ws
fn = lambda name, what, **p: {"type": "function", "function": {"name": name, "description": what, "parameters": {"type": "object", "properties": p, "required": list(p)}}}
TOOLS = [fn("get_time", "Tells the current date and time"), fn("set_timer", "Starts a timer. When it is over, an event says so", seconds={"type": "integer", "description": "how long, in seconds"}, label={"type": "string", "description": "what it is for, in a few words"}), fn("write_note", "Writes a note where the user can see it", text={"type": "string", "description": "the note"})]
def result(c):
    a = c["arguments"]
    return {"now": "Friday 1 January 2027 at 11:52:09"} if c["name"] == "get_time" else {"status": "started", **a} if c["name"] == "set_timer" else {"status": "written"}
def wav(k):
    w = wave.open(f"F:/minicpm-ref/duplexdata/tools/say-{k}.wav"); n = w.getnframes(); return [x / 32768 for x in struct.unpack(f"<{n}h", w.readframes(n))]
OVER = 'The timer "eggs" (20 seconds) is over. Tell the user now.'
def talk(plan, seconds, seed, real=False, over=OVER, system=None, show=False, tools=True):
    x = [0.0] * (16000 * seconds); ev = {}
    for at, what in plan:
        if isinstance(what, str):
            v = wav(what); i = int(at * 16000); x[i:i + len(v)] = v
        else: ev.setdefault(int(at), []).append(what["event"])
    w = Ws("ws://127.0.0.1:8083/v1/realtime"); p = {"mode": "full_duplex", "config": {"seed": seed}}
    if tools: p["tools"] = TOOLS
    if system: p["system_prompt"] = system
    w.send({"type": "session.init", "payload": p}); assert w.recv()["type"] == "session.created"
    t0 = time.monotonic(); sent = {}
    def speak():
        for i in range(seconds * 10):
            d = t0 + (i + 1) / 10 - time.monotonic()
            if d > 0: time.sleep(d)
            if i % 10 == 0:
                for e in ev.get(i // 10, []): w.send({"type": "input.standalone_event", "content": e})
            if i % 10 == 9: sent[i // 10] = time.monotonic()
            w.send({"type": "input.append", "input": {"audio": base64.b64encode(struct.pack("<1600f", *x[i * 1600:(i + 1) * 1600])).decode()}})
    if real: threading.Thread(target=speak, daemon=True).start()
    out, end, left = [], None, []
    for s in range(seconds - 1):
        if not real:
            for e in ev.get(s, []): w.send({"type": "input.standalone_event", "content": e})
            w.send({"type": "input.append", "input": {"audio": base64.b64encode(struct.pack("<16000f", *x[s * 16000:(s + 1) * 16000])).decode()}})
        for e in ev.get(s, []): out.append((s, "EVENT", e))
        while True:
            e = w.recv(); now = time.monotonic()
            if e.get("kind") == "text": out.append((s, "says", e["text"]))
            if e["type"] == "response.tool_call.done": out.append((s, "calls", json.dumps(e.get("call", e.get("error"))))); "call" in e and w.send({"type": "input.tool_result", "tool_call_id": e["tool_call_id"], "content": result(e["call"])})
            if e["type"] == "response.warning": out.append((s, "WARNING", e["message"]))
            if e.get("kind") == "audio" and real:
                n = len(base64.b64decode(e["audio"])) / 4 / 24000; first = end is None
                if not first: left.append((s, round((end - now) * 1000), round((now - sent[s]) * 1000), round(n, 2)))
                else: left.append((s, None, round((now - sent[s]) * 1000), round(n, 2)))
                end = (now + 0.2 if first else max(end, now)) + n
            if e["type"] == "response.done" and e["end_of_turn"]: end = None; out.append((s, "|", ""))
            if (e["type"] == "response.non_spoken.end") if tools else (e.get("kind") == "listen" or e["type"] == "response.done"): break
    w.send({"type": "session.close"})
    while w.recv(): pass
    w.close(); time.sleep(0.3)
    if show:
        line = ""
        for s, k, t in out: line += f"<{s}>{t}" if k == "says" else " |" if k == "|" else f"\n   [{s} {k}] {t}\n   "
        print(line)
    return out, left
