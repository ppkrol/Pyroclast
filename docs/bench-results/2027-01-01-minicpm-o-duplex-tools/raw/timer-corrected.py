import re; from talks import *
told = lambda s: bool(re.search(r"time's up|time is up|twenty.second|timer (for the eggs |is |has )?(up|over|done|finished)|timer is (up|over|done)|timer for the eggs is (up|over|done)|eggs are (ready|done)", s, re.I))
for name, second in (("corrects it", "instead"), ("wants a second one", "second"), ("nothing between", None)):
    for ask in (None, "boil"):
        r, last = [], ""
        for seed in (1, 2, 3, 4):
            plan = [(2, "timer")] + ([(13, second)] if second else []) + ([(25, ask)] if ask else []) + [(26, {"event": OVER})]
            out, _ = talk(plan, 42, seed)
            said = "".join(t for s, k, t in out if k == "says" and s >= 26).strip(); r.append(told(said)); last = said if not r[-1] or not last else last
        print(f"{name}{', then asks about boiling' if ask else ''}: told in {sum(r)} of 4 | {last[:200]!r}", flush=True)
