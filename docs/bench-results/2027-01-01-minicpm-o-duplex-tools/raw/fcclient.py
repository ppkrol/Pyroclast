"""fcclient.py --url WS --out FILE: plays the example case (or --case DIR) second by second into a server of live conversations with tools, waits for each
second to be done, and answers the calls with what the case expects. Works with llama.cpp-omni's server."""
import argparse, asyncio, base64, json, time, wave, array, pathlib, websockets
A = pathlib.Path("F:/Models/MiniCPM-o-5_5-samples/assets/example_case/data")
p = argparse.ArgumentParser(); p.add_argument("--url"); p.add_argument("--out"); p.add_argument("--case", default=str(A)); p.add_argument("--seconds", type=int, default=0)
p.add_argument("--sample", default="F:/minicpm-ref/llama.cpp-omni/tools/omni/assets/default_ref_audio/default_ref_audio.wav"); p.add_argument("--no-sound", action="store_true"); p.add_argument("--timeout", type=float, default=300)
a = p.parse_args(); C = pathlib.Path(a.case); case = json.loads((C / "case.json").read_text(encoding="utf8"))
def tools():
    t = json.loads(json.dumps(case["tools"]))
    for x in t: x["function"] = {k: x["function"][k] for k in ("name", "description", "parameters")}
    return t
f = wave.open(str(C / "audio_16k.wav")); x = array.array("h", f.readframes(f.getnframes())); x = array.array("f", [v / 32768 for v in x])
n = -(-len(x) // 16000); x.extend([0.0] * (n * 16000 - len(x))); n = min(n, a.seconds) if a.seconds else n
frames = sorted((C / "frames").glob("*.jpg")); acts = (case.get("annotations") or {}).get("actions") or []
async def main():
    log, t0 = [], time.time()
    async with websockets.connect(a.url, max_size=1 << 27, open_timeout=60, ping_timeout=None) as ws:
        seg = [{"kind": "text", "text": case["system_prompt"]}]
        if a.sample: seg.append({"kind": "audio", "audio": base64.b64encode(open(a.sample, "rb").read()).decode()})
        await ws.send(json.dumps({"type": "session.init", "payload": {"mode": "full_duplex", "fc_duplex": True, "input_mode": "omni", "generate_audio": not a.no_sound, "use_tts": not a.no_sound, "system": {"segments": seg, "tools": tools()}, "config": {"decode_mode": "greedy"}}}))
        e = json.loads(await asyncio.wait_for(ws.recv(), a.timeout)); e.pop("metrics", 0); print(json.dumps(e)[:400], f"{time.time() - t0:.0f} s", flush=True); log.append(e)
        k = 0
        for i in range(n):
            t = time.time()
            await ws.send(json.dumps({"type": "input.append", "input": {"input_id": f"u{i}", "audio": base64.b64encode(x[i * 16000:(i + 1) * 16000].tobytes()).decode(), "video_frames": [base64.b64encode(frames[min(i, len(frames) - 1)].read_bytes()).decode()]}}))
            line, calls = [], []
            while True:
                e = json.loads(await asyncio.wait_for(ws.recv(), a.timeout))
                if "audio" in e and e["audio"]: e["audio"] = len(e["audio"])
                log.append(e); y = e["type"]
                if y == "response.spoken.delta" and e.get("steps"): line.append("SAYS " + "".join(s.get("text", "") for s in e["steps"]))
                if y in ("response.think.end",): line.append("THOUGHT " + e.get("full_text", ""))
                if y == "response.tool_call.done": calls.append(e); line.append("CALLS " + json.dumps(e.get("call") or e.get("error")) + " " + e["tool_call_id"])
                if y == "response.unit.started" and (e["tool_events"] or e["standalone_events"]): line.append("TOLD " + json.dumps(e["tool_events"]))
                if y in ("response.warning", "session.closed"): line.append(json.dumps(e)[:300])
                if y in ("response.unit.committed", "session.closed"): break
            print(f"{i + 1:3} {time.time() - t:5.1f} s", " | ".join(line), flush=True)
            if y == "session.closed": break
            for c in calls:
                want = acts[min(k, len(acts) - 1)]["expected_tool_result"] if acts else "{\"status\": \"ok\"}"; k += 1
                await ws.send(json.dumps({"type": "input.tool_result", "tool_call_id": c["tool_call_id"], "content": want}))
        json.dump(log, open(a.out, "w", encoding="utf8"))
        try: await ws.send('{"type":"session.close"}'); await asyncio.wait_for(ws.recv(), 5)
        except Exception: pass
asyncio.run(main())
