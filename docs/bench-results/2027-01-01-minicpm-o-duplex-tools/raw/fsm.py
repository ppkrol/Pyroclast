"""fsm.py: every way through silent slots that the authors' ProtocolFsm allows, up to N symbols, with what it allows at each place; and a hash of all that.
pydantic is not needed for it and may be missing."""
import sys, types, importlib.util
if importlib.util.find_spec("pydantic") is None:
    m = types.ModuleType("pydantic"); m.BaseModel = type("BaseModel", (), {"__init_subclass__": classmethod(lambda c, **k: None)}); m.ConfigDict = dict
    m.Field = lambda *a, **k: None; m.field_serializer = lambda *a, **k: (lambda f: f); sys.modules["pydantic"] = m
s = importlib.util.spec_from_file_location("fc", "F:/minicpm-ref/authors/fc_protocol.py"); fc = importlib.util.module_from_spec(s); sys.modules["fc"] = fc; s.loader.exec_module(fc)
K, A = fc.SpecialTokenKey, fc.Abstract
L = {"N": K.NO_ACTION, "T": K.THINK_START, "t": K.THINK_END, "C": K.TOOL_CALL_START, "c": K.TOOL_CALL_END, "E": K.NON_SPOKEN_EOS, "o": A.ORDINARY}; back = {v: k for k, v in L.items()}
def unit(f):
    for x in (K.UNIT_START, A.UNIT_PREFILL, K.AI_SPOKEN_SLOT_START, K.LISTEN, K.AI_SPOKEN_SLOT_END, K.AI_NON_SPOKEN_SLOT_START): f.advance(x)
def walk(w):
    f = fc.ProtocolFsm(fc.FsmConfig()); f.advance(A.SYSTEM_PREFILL); unit(f)
    for c in w:
        if c == "|": f.advance(K.NON_SPOKEN_BUDGET_REACHED)
        else: f.advance(L[c])
        if c in "|NE": f.advance(K.AI_NON_SPOKEN_SLOT_END); f.advance(K.UNIT_END); unit(f)
    o = f.options(); return "".join(sorted(back[x] for x in o.model)), bool(o.framework)
n, h, todo, N = 0, 0xcbf29ce484222325, [""], int(sys.argv[1])
while todo:
    w = todo.pop(); may, pause = walk(w); n += 1
    for b in (w + ":" + may + "\n").encode(): h = (h ^ b) * 0x100000001b3 % 2**64
    if len(w) < N: todo += [w + c for c in may + ("|" if pause else "")]
    if n < 12: print(repr(w), may, pause)
print(n, hex(h))
