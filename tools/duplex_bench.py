#!/usr/bin/env python3
"""Plays a recording into a live conversation (/v1/realtime) as fast as it is spoken, and measures.

    python tools/duplex_bench.py FILE.wav [--url ws://127.0.0.1:8083/v1/realtime] [--frames DIR] [--repeat SECONDS] [--out FILE.wav] [--json FILE]
                                 [--cancel-after SECONDS] [--fast] [--tools FILE]

FILE.wav: 16,000 samples a second, 16 bits, one channel. --repeat: begins again until so many seconds have passed. --frames: pictures, one a second.
--cancel-after: interrupts every answer after so many seconds. --fast: sends a second as soon as the one before is answered; then only the time per second counts.
--tools: {"tools": [OpenAI's functions], "system": "..", "results": ["..", ..]}; a call is answered at once with the next of the results, the last one again and again. The time of a
second then includes what the model thinks and calls without a word, and the time from a result to the first sound of the answer after it is measured, too.
What a listener would hear is worked out with a player that has 0.2 s in hand at the beginning of every answer: a gap is where it has run out of sound within one.
For a server with --api-key put the key into PYROCLAST_API_KEY. Only the standard library."""
import argparse, base64, json, os, socket, struct, sys, threading, time, urllib.parse, wave

RATE, OUT, PIECE = 16000, 24000, 0.1      # samples a second in and out; seconds of sound per message
CUSHION = 0.2                             # what the player keeps in hand

class Ws:
    """A WebSocket client, as small as it can be."""
    def __init__(self, url, timeout=60, origin=None, more=""):
        u = urllib.parse.urlparse(url)
        self.s = socket.create_connection((u.hostname, u.port or 80), timeout=timeout)
        self.s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        key = base64.b64encode(os.urandom(16)).decode()
        o = (f"Origin: {origin}\r\n" if origin else "") + more # further lines for the head
        if os.environ.get("PYROCLAST_API_KEY"): o += f"Authorization: Bearer {os.environ['PYROCLAST_API_KEY']}\r\n"
        self.s.sendall(f"GET {u.path} HTTP/1.1\r\nHost: {u.netloc}\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n{o}\r\n".encode())
        self.f = self.s.makefile("rb")
        self.status = int(self.f.readline().split()[1])
        self.lock = threading.Lock()
        length = 0
        while (l := self.f.readline().strip()):
            if l.lower().startswith(b"content-length:"): length = int(l.split(b":")[1])
        self.body = self.f.read(length) if self.status != 101 else b""
    def frame(self, kind, b, last=True):
        n, mask = len(b), os.urandom(4)
        h = bytes([(128 if last else 0) | kind]) + (bytes([128 | n]) if n < 126 else bytes([254]) + struct.pack(">H", n) if n < 65536 else bytes([255]) + struct.pack(">Q", n)) + mask
        m = int.from_bytes((mask * (n // 4 + 1))[:n], "big") if n else 0
        with self.lock: self.s.sendall(h + (int.from_bytes(b, "big") ^ m).to_bytes(n, "big"))
    def send(self, o): self.frame(1, json.dumps(o).encode())
    def recv(self):
        """The next message as JSON; None when the connection is over."""
        while True:
            h = self.f.read(2)
            if len(h) < 2: return None
            n = h[1] & 127
            if n == 126: n = struct.unpack(">H", self.f.read(2))[0]
            elif n == 127: n = struct.unpack(">Q", self.f.read(8))[0]
            b = self.f.read(n)
            if h[0] & 15 == 8: return None
            if h[0] & 15 == 9: self.frame(10, b)
            if h[0] & 15 == 10: self.pong = b
            if h[0] & 15 == 1: return json.loads(b)
    def close(self):
        for x in (self.f, self.s):
            try: x.close()
            except OSError: pass

def floats(pcm16): return struct.pack(f"<{len(pcm16) // 2}f", *(x / 32768 for x in struct.unpack(f"<{len(pcm16) // 2}h", pcm16)))
def part(v, p): v = sorted(v); return v[min(len(v) - 1, int(len(v) * p))] if v else float("nan")

def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("file"); a.add_argument("--url", default="ws://127.0.0.1:8083/v1/realtime"); a.add_argument("--frames"); a.add_argument("--repeat", type=float, default=0)
    a.add_argument("--out"); a.add_argument("--json"); a.add_argument("--cancel-after", type=float); a.add_argument("--fast", action="store_true"); a.add_argument("--system"); a.add_argument("--seed", type=int); a.add_argument("--context", type=int); a.add_argument("--quiet", action="store_true"); a.add_argument("--tools")
    a = a.parse_args()
    w = wave.open(a.file)
    if (w.getframerate(), w.getsampwidth(), w.getnchannels()) != (RATE, 2, 1): sys.exit("the recording needs 16,000 samples a second, 16 bits, one channel")
    pcm = w.readframes(w.getnframes())
    whole = max(a.repeat, len(pcm) / 2 / RATE)
    frames = [base64.b64encode(open(os.path.join(a.frames, f), "rb").read()).decode() for f in sorted(os.listdir(a.frames)) if f.endswith((".jpg", ".png"))] if a.frames else []
    ws = Ws(a.url)
    if ws.status != 101: sys.exit(f"HTTP {ws.status}: {ws.body.decode()}")
    p = {"mode": "full_duplex", "config": {}}
    if a.system: p["system_prompt"] = a.system
    if a.seed is not None: p["config"]["seed"] = a.seed
    if a.context: p["config"]["context_max_tokens"] = a.context
    tools = json.load(open(a.tools, encoding="utf8")) if a.tools else None
    if tools: p |= {"tools": tools["tools"]} | ({"system_prompt": tools["system"]} if "system" in tools else {})
    t = time.monotonic()
    ws.send({"type": "session.init", "payload": p})
    e = ws.recv()
    if not e or e["type"] != "session.created": sys.exit(f"no conversation: {e}")
    print(f"begins after {(time.monotonic() - t) * 1000:.0f} ms")
    start, events, answered = time.monotonic(), [], threading.Semaphore(1)
    sent = {}                              # when a second was complete
    def speak():
        n = int(PIECE * RATE) * 2
        for i in range(int(whole / PIECE)):
            at = i * n
            b = b"".join(pcm[(at + k * len(pcm)) % len(pcm):][:n] for k in (0,))
            if len(b) < n: b += pcm[:n - len(b)]
            m = {"audio": base64.b64encode(floats(b)).decode()}
            second, first = divmod(i, round(1 / PIECE))
            if first == 0 and a.fast: answered.acquire()
            if first == 0 and frames: m["video_frames"] = [frames[second % len(frames)]]
            if not a.fast:
                d = start + (i + 1) * PIECE - time.monotonic()    # a microphone hands over a piece when it is over
                if d > 0: time.sleep(d)
            if first == round(1 / PIECE) - 1: sent[second] = time.monotonic()
            try: ws.send({"type": "input.append", "input": m})
            except OSError: return
        time.sleep(1.0)
        try: ws.send({"type": "session.close"})
        except OSError: pass
    threading.Thread(target=speak, daemon=True).start()
    out, end, gaps, firsts, ms, late, quiet, cancelled, silent = bytearray(int((whole + 4) * OUT) * 2), None, [], [], [], [], [], None, []
    text, began, over, why, heard = "", None, True, "", 0.0
    calls, thoughts, steps, put_off, told, after = [], 0, [], 0, None, []
    while (e := ws.recv()):
        now = time.monotonic()
        if e["type"] == "session.closed": why = e["reason"] + (": " + e["diagnostic"]["message"] if "diagnostic" in e else ""); break
        if e.get("reason") == "cancelled":
            silent.append((now - cancelled) * 1000); end, over = None, True
            if not a.quiet: print(f"{now - start:7.1f}  -- interrupted, quiet after {silent[-1]:.0f} ms: {text}")
            text = ""; continue
        if e["type"] == "response.warning": print("warning:", e["message"])
        if e["type"] == "response.think.end": thoughts += 1; a.quiet or print(f"{now - start:7.1f}  (thinks) {e['full_text'].strip()}")
        if e["type"] == "response.tool_call.done":
            calls.append({"second": e["unit_index"], "ms": (now - sent.get(e["unit_index"], now)) * 1000, "call": e.get("call"), "error": e.get("error")})
            if not a.quiet: print(f"{now - start:7.1f}  (calls) {json.dumps(e.get('call') or e['error'])}")
            r = tools.get("results") or ["{\"status\": \"ok\"}"]
            if "call" in e: ws.send({"type": "input.tool_result", "tool_call_id": e["tool_call_id"], "content": r[min(sum(c["call"] is not None for c in calls), len(r)) - 1]}); told = now
        if e["type"] == "response.non_spoken.end":      # the last of a second, and its time is that of all of it
            ms.append(e["metrics"]["wall_clock_ms"]); steps.append(e["metrics"]["n_tokens"]); put_off += e["reason"] == "budget_reached"; answered.release()
        if "unit_index" not in e: continue
        u, k = e["unit_index"], e.get("kind")
        if k == "listen" or e["type"] == "response.done":
            late.append((now - sent.get(u, now)) * 1000); events.append(e["metrics"] | {"second": u, "kind": k or "speak"})
            if not tools: ms.append(e["metrics"]["wall_clock_ms"]); answered.release()
        if k == "text": text += e["text"]
        if k == "audio":
            b = base64.b64decode(e["audio"]); n = len(b) // 4
            # one loudspeaker: an answer right behind another waits for its end, and begins with the same in hand
            new = over
            if over: began, end, over = now, max(end or 0, now + CUSHION), False; firsts.append((now - sent.get(u, now)) * 1000)
            if told is not None and not cancelled: after.append(now - told); told = None
            play = max(end, now)
            if not new and now > end: gaps.append((round(play - start, 1), (now - end) * 1000))
            end = play + n / OUT; heard += n / OUT
            at = int((play - start) * OUT) * 2
            s = struct.pack(f"<{n}h", *(int(max(-1, min(1, x)) * 32767) for x in struct.unpack(f"<{n}f", b)))
            if at + len(s) <= len(out): out[at:at + len(s)] = s
            if a.cancel_after and now - began > a.cancel_after and cancelled != began: cancelled = now; ws.send({"type": "response.cancel"}); began = float("inf")
        if e["type"] == "response.done" and e["end_of_turn"]:
            over = True
            if not a.quiet: print(f"{now - start:7.1f}  {text.strip()}")
            text = ""
    r = {"file": os.path.basename(a.file), "seconds": len(ms), "minutes": round(len(ms) / 60, 1), "ms_per_second": {"p50": part(ms, .5), "p95": part(ms, .95), "p99": part(ms, .99), "max": max(ms, default=0)}, "within_1s": sum(x < 1000 for x in ms) / max(1, len(ms)),
         "answer_to_a_second_ms": {"p50": part(late, .5), "p95": part(late, .95), "max": max(late, default=0)}, "first_sound_ms": {"n": len(firsts), "p50": part(firsts, .5), "max": max(firsts, default=0)}, "speech_seconds": round(heard, 1), "gaps": gaps, "quiet_after_cancel_ms": silent, "ended": why} | ({"calls": calls, "thoughts": thoughts, "silent_steps": sum(steps), "put_off": put_off, "result_to_sound_s": after} if tools else {})
    print(f"{r['seconds']} seconds heard, {heard:.0f} s spoken; each took {part(ms, .5):.0f} ms (p95 {part(ms, .95):.0f}, p99 {part(ms, .99):.0f}, max {max(ms, default=0):.0f}); {100 * r['within_1s']:.1f}% within a second")
    if not a.fast: print(f"the answer to a second is there {part(late, .5):.0f} ms after it (p95 {part(late, .95):.0f}, max {max(late, default=0):.0f}); first sound of {len(firsts)} answers: {part(firsts, .5):.0f} ms after the second that called for it (max {max(firsts, default=0):.0f}); {len(gaps)} gaps {gaps[:8]}")
    if silent: print(f"{len(silent)} interruptions, confirmed after {part(silent, .5):.0f} ms (max {max(silent):.0f}); a player stops by itself at once")
    if tools:
        good = [c for c in calls if c["call"]]
        print(f"{len(calls)} calls ({len(calls) - len(good)} damaged), {thoughts} thoughts; {sum(steps)} silent tokens, at most {max(steps, default=0)} in a second, {put_off} seconds went on in the next one; a call is there {part([c['ms'] for c in calls], .5):.0f} ms after its second (max {max([c['ms'] for c in calls], default=0):.0f}); the next sound comes {part(after, .5):.1f} s after a result (max {max(after, default=0):.1f})")
    print("ended:", why)
    if a.json: json.dump(r | {"events": events}, open(a.json, "w"), indent=1)
    if a.out:
        x = bytearray(len(out) * 2); src = pcm * (int(whole * RATE * 2 / len(pcm)) + 1)
        for i in range(len(out) // 2):
            j = i * RATE // OUT * 2; x[i * 4:i * 4 + 2] = src[j:j + 2] if j < whole * RATE * 2 else b"\0\0"; x[i * 4 + 2:i * 4 + 4] = out[i * 2:i * 2 + 2]
        o = wave.open(a.out, "wb"); o.setnchannels(2); o.setsampwidth(2); o.setframerate(OUT); o.writeframes(bytes(x)); o.close()

if __name__ == "__main__": main()
