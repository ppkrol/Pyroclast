"""again3.py N FILE: N different answers about the recording, each asked on twice: continued, and read as a whole (a system message that nothing before had)."""
import sys, json, base64, urllib.request, time
def post(m, **k):
    r = json.load(urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8083/v1/chat/completions", json.dumps({"messages": m, "chat_template_kwargs": {"enable_thinking": True}, **k}).encode(), {"Content-Type": "application/json"}), timeout=200))
    return r["choices"][0]["message"], r
snd = base64.b64encode(open("F:/Models/MiniCPM-o-5_5-samples/assets/example_case/data/audio_16k.wav", "rb").read()).decode()
say = {"role": "user", "content": [{"type": "input_audio", "input_audio": {"data": snd, "format": "wav"}}, {"type": "text", "text": "Transcribe this recording word for word."}]}
n, f = int(sys.argv[1]), open(sys.argv[2], "a", encoding="utf8"); t0 = time.time()
flat = lambda s: "".join(c for c in s.lower() if c.isalnum() or c == " ").split()
for i in range(n):
    if time.time() - t0 > 95: break
    a, r = post([say], temperature=0.7, seed=int(time.time() * 1000) % 1000003, max_tokens=1500)
    if r["choices"][0]["finish_reason"] != "stop": print("cut off"); continue
    chat = [say, {"role": "assistant", "content": a["content"], "reasoning_content": a.get("reasoning_content") or ""}, {"role": "user", "content": "Repeat only the first three words of it."}]
    out = []
    for how, m in (("warm", chat), ("cold", [{"role": "system", "content": f"Chat {time.time()}."}] + chat)):
        b, r = post(m, temperature=0); out.append((how, r["timings"]["prompt_n"], r["usage"]["prompt_tokens"], b["content"], b.get("reasoning_content")))
    f.write(json.dumps([a, out]) + "\n")
    print(f"{flat(a['content'])[:4]}", *(f"| {h} read {p} of {q}: {c[:45]!r} {'ok' if flat(a['content'])[0] in flat(c) else 'OTHER'}" for h, p, q, c, _ in out), flush=True)
