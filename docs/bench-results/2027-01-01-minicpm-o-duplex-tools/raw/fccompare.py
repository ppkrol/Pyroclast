"""fccompare.py split NAME: the reference's run NAME as a trace to follow. fccompare.py NAME OURS: both on the same words."""
import sys, json, math
T = "F:/minicpm-ref/duplexdata/tools/"; UNIT, S0, S1, N0, N1, LATER, LISTEN, TALK, SLOT = 248094, 248159, 248160, 248161, 248162, 248165, 248102, 248103, 248114
def units(name):
    h = [int(x) for x in open(T + name + "-top.jsonl.history").read().split()]; i = h.index(UNIT); start, out = h[:i], []
    while i < len(h):
        j = next((k for k in range(i + 1, len(h)) if h[k] == UNIT), len(h)); u = h[i:j]; i = j
        part = lambda a, b: u[u.index(a) + 1:u.index(b)] if a in u and b in u else None
        out.append((part(S0, S1), part(N0, N1), u))
    return start, out
if sys.argv[1] == "split":
    start, us = units(sys.argv[2])
    with open(T + sys.argv[2] + "-follow.jsonl", "w") as f:
        for s, n, _ in us:
            if s is None or n is None: break
            f.write(json.dumps({"ids": s, "silent": [x for x in n if x != LATER]}) + "\n")
    sys.exit()
start, us = units(sys.argv[1]); L = [json.loads(l) for l in open(T + sys.argv[2] + ".jsonl")]
print("the beginning of the chat is the same:", L[0]["start"] == start, len(start), len(L[0]["start"])); ours = L[1:]
# the reference's steps, in the order they were drawn
top = [json.loads(l) for l in open(T + sys.argv[1] + "-top.jsonl")]; by = {}
for t in top: by.setdefault(t["unit"], []).append(t)
def kl(a, b):
    a, b = dict(a), dict(b); k = [t for t in a if t in b]
    if len(k) < 2: return None
    f = lambda d: (lambda m: [math.exp(d[t] - m) for t in k])(max(d[t] for t in k)); p, q = f(a), f(b); P, Q = sum(p), sum(q)
    return sum(x / P * math.log((x / P) / (y / Q)) for x, y in zip(p, q))
res = {"spoken": [], "silent": []}; dec = [0, 0]; d = []
for i, o in enumerate(ours):
    r = by.get(i, [])
    if not r: break
    sp, si = o["scores"], o["silent_scores"]
    # forced steps are missing in the reference (one token may come): walk both with the words
    s, n, _ = us[i]
    if s is None or n is None: break
    k = 0
    if r[0]["decides"]: dec[0] += (r[0]["chance"] > 0.3) == (o["chance"] > 0.3); dec[1] += 1; d.append((i + 1, r[0]["chance"], o["chance"])); k = 1
    words = [x for x in s[1:]]
    if s[0] == TALK:
        for j, w in enumerate(words):
            if j and words[j - 1] in (248143, 248117): break      # what follows is forced
            if j + 1 >= len(sp) or k >= len(r): break
            res["spoken"].append((i + 1, r[k]["top"], sp[j + 1])); k += 1
    for j in range(len([x for x in n if x != LATER])):
        if k >= len(r): break
        res["silent"].append((i + 1, r[k]["top"], si[j])); k += 1
    if k != len(r): print("steps differ in second", i + 1, k, len(r))
print(f"decisions: {dec[0]} of {dec[1]} the same; greatest difference of the chance {max(abs(a - b) for _, a, b in d):.4f}")
for k, v in res.items():
    same = sum(a[0][0] == b[0][0] for _, a, b in v); q = [x for x in (kl(a, b) for _, a, b in v) if x is not None]
    print(f"{k}: {same} of {len(v)} likeliest tokens the same; mean KL over the 8 best {sum(q) / len(q):.4f}, worst {max(q):.4f}")
    for s, a, b in v:
        if a[0][0] != b[0][0]: print(f"   second {s}: reference {a[:3]} here {b[:3]}")
