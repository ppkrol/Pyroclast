"""lag.py WAV TXT: how many letters of an answer have been heard at each half second, by the model's own ears, against the letters it had written by then."""
import sys, re, io, wave, array, json, base64, urllib.request, difflib
f = wave.open(sys.argv[1]); r = f.getframerate(); C = f.getnchannels(); x = array.array("h", f.readframes(f.getnframes()))[C - 1::C]; print(C, "channels,", len(x) / r, "s; the last one is the model")
rows = [(int(m[1]), json.loads('"' + m[2] + '"')) for m in re.finditer(r'^ *(\d+) speak .*?"(.*)"', open(sys.argv[2], encoding="utf8").read(), re.M)]
flat = lambda s: "".join(c for c in s.lower() if c.isalnum())
def hear(a):
    b = io.BytesIO(); w = wave.open(b, "wb"); w.setnchannels(1); w.setsampwidth(2); w.setframerate(r); w.writeframes(a.tobytes()); w.close()
    m = [{"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": base64.b64encode(b.getvalue()).decode(), "format": "wav"}}, {"type": "text", "text": "Transcribe this recording word for word."}]}]
    q = urllib.request.Request("http://127.0.0.1:8083/v1/chat/completions", json.dumps({"messages": m, "temperature": 0, "max_tokens": 60}).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(q, timeout=60))["choices"][0]["message"]["content"]
turns = []
for n, t in rows:
    if turns and n == turns[-1][-1][0] + 1: turns[-1].append((n, t))
    else: turns.append([(n, t)])
for turn in turns:
    s0 = turn[0][0] - 1; v = x[s0 * r:(turn[-1][0] + 1) * r]; print("sound begins %.2f s after the second begins, ends at %.2f of %d" % (next(i for i, y in enumerate(v) if abs(y) > 600) / r, (len(v) - next(i for i, y in enumerate(reversed(v)) if abs(y) > 600)) / r, len(turn))); whole = flat("".join(t for _, t in turn)); print("---", "".join(t for _, t in turn))
    for h in range(1, 2 * len(turn) + 1):
        t = h / 2; a = x[s0 * r:int((s0 + t) * r)]
        if max(map(abs, a), default=0) < 600: print(f"{t:4.1f} s silent"); continue
        got = hear(a); g = flat(got)
        # letters of the answer covered by what was heard
        m = max((b.a + b.size for b in difflib.SequenceMatcher(None, whole, g, False).get_matching_blocks() if b.size > 1), default=0)
        wrote = len(flat("".join(t2 for n, t2 in turn if n - 1 - s0 < t))); before = len(flat("".join(t2 for n, t2 in turn if n - s0 <= t)))
        print(f"{t:4.1f} s written {wrote:3} (finished seconds {before:3}) heard {m:3} of {len(whole)}: {got[-50:]!r}", flush=True)
