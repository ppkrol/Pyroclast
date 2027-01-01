import sys; import talks; from talks import *
STOP = fn("stop_timer", "Stops a running timer. Also when the user wants another time instead of it", timer={"type": "integer", "description": "its number, as set_timer has told"})
SET = json.loads(json.dumps(TOOLS[1])); SET["function"]["description"] += ". Its number is for stop_timer alone: do not say it"
talks.TOOLS = [TOOLS[0], SET, STOP, TOOLS[2]]
n = [0]; first = talks.result
def result(c):
    if c["name"] == "set_timer": n[0] += 1; return {"status": "started", "timer": n[0], **c["arguments"]}
    if c["name"] == "stop_timer": return {"status": "stopped", **c["arguments"]}
    return first(c)
talks.result = result
for name, second in (("corrects it", "instead"), ("wants a second one", "second")):
    r = []; loud = 0
    for seed in range(1, 8):
        n[0] = 0; out, _ = talk([(2, "timer"), (13, second)], 26, seed); c = [json.loads(t) for s, k, t in out if k == "calls"]
        said = "".join(t for s, k, t in out if k == "says"); loud += "number" in said.lower() or "timer one" in said.lower() or "timer two" in said.lower()
        r.append(" ".join(x["name"][:4] + ":" + str(x["arguments"].get("timer", x["arguments"].get("seconds"))) for x in c))
    print(name, "| says the number:", loud, "of 7 |", r, "|", said[:160], flush=True)
