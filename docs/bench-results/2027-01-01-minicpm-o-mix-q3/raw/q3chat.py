"""Three chats, one after another: how fast they are written and read, by the server's own timings."""
import json, urllib.request
def ask(m, n):
    r = urllib.request.Request("http://127.0.0.1:8083/v1/chat/completions", json.dumps({"messages": [{"role": "user", "content": m}], "max_tokens": n, "temperature": 0.6, "seed": 1}).encode(), {"Content-Type": "application/json"}); return json.loads(urllib.request.urlopen(r, timeout=120).read())["timings"]
text = open("docs/HOW-IT-WORKS.md", encoding="utf8").read()[:24000]
for what, m in [("a story", "Write a story of about 400 words about a lighthouse keeper."), ("advice", "How do I plan a vegetable garden? Explain in detail."), ("a long text", text + "\n\nWhat is this about? Answer in 200 words.")]:
    t = ask(m, 600); print(f"chat, {what}: read {t['prompt_n']} at {t['prompt_per_second']:.0f} tok/s, wrote {t['predicted_n']} at {t['predicted_per_second']:.0f} tok/s")
