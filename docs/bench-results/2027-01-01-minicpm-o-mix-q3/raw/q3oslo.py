"""The weather in Oslo is asked for twice in one conversation: does it call the tool the second time, or say what it knows? As fast as the seconds are answered, several seeds."""
import sys, json, wave, struct, base64; sys.path.insert(0, "F:/Pyroclast/.claude/worktrees/minicpm-o/tools"); sys.dont_write_bytecode = True
from duplex_bench import Ws
w = wave.open("F:/minicpm-ref/uitest/wav/oslo.wav"); q = w.readframes(w.getnframes()); q = [x / 32768 for x in struct.unpack(f"<{len(q) // 2}h", q)]; q += [0.0] * (-len(q) % 16000)
T = [{"type": "function", "function": {"name": "get_weather", "description": "The current weather in a city", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
n = 0
for seed in range(1, int(sys.argv[1]) + 1):
    s = Ws("ws://127.0.0.1:8083/v1/realtime"); s.send({"type": "session.init", "payload": {"tools": T, "config": {"seed": seed}}}); s.recv(); out = []
    for turn in (0, 1):
        calls, said = 0, ""; x = [0.0] * 16000 + q + [0.0] * 16000 * 12
        for i in range(0, len(x), 16000):
            s.send({"type": "input.append", "input": {"audio": base64.b64encode(struct.pack("<16000f", *x[i:i + 16000])).decode()}})
            while True:
                e = s.recv()
                if e.get("kind") == "text": said += e["text"]
                if e["type"] == "response.tool_call.done": calls += 1; s.send({"type": "input.tool_result", "tool_call_id": e["tool_call_id"], "content": ["-7 degrees, heavy snow", "sunny, 31 degrees"][turn]})
                if e["type"] == "response.non_spoken.end": break
        out.append((calls, said.strip()[:110]))
    s.send({"type": "session.close"}); n += out[1][0] > 0; print(seed, out, flush=True)
print("called the second time:", n, "of", sys.argv[1])
