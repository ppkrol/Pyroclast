"""Hugging Face, played from the files on this PC, and a download through the page: Q4_K_M lies there already, the rest comes. Also another file of the project (the same model under another name)."""
import http.server, threading, json, os, re, shutil, subprocess, sys, time, hashlib, urllib.parse; sys.path.insert(0, "F:/minicpm-ref/scripts")
R = "F:/Models/MiniCPM-o-5_5-gguf"; REPO = "openbmb/MiniCPM-o-5_5-gguf"; D = "F:/minicpm-ref/uihub"; asked = []
tree = json.load(open(next(os.path.join(R, ".cache/huggingface/trees", f) for f in os.listdir(R + "/.cache/huggingface/trees"))))
tree = tree.get("files", tree); tree["MiniCPM-o-5_5-Q5_K_M.gguf"] = tree["MiniCPM-o-5_5-Q4_K_M.gguf"]
where = lambda p: R + "/" + p.replace("Q5_K_M", "Q4_K_M")
class H(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    def log_message(self, *a): pass
    def send(self, b, code=200, more={}):
        self.send_response(code); [self.send_header(*x) for x in {"Content-Length": len(b), **more}.items()]; self.end_headers(); self.wfile.write(b)
    def do_GET(self):
        u = urllib.parse.urlsplit(self.path); path = urllib.parse.unquote(u.path)
        if path.endswith("/tree/main"): return self.send(json.dumps([{"type": "file", "path": p, "size": f["size"], **({"lfs": {"oid": f["lfs_sha256"], "size": f["lfs_size"]}} if "lfs_sha256" in f else {})} for p, f in tree.items() if isinstance(f, dict)]).encode())
        if path == "/api/models": return self.send(json.dumps([{"id": REPO, "downloads": 5, "likes": 1, "siblings": [{"rfilename": p} for p in tree]}] if "minicpm" in u.query.lower() else []).encode())
        p = path.split("/resolve/main/")[1]; n = os.path.getsize(where(p)); m = re.match(r"bytes=(\d+)-(\d*)", self.headers.get("Range", "")); a, b = (int(m[1]), min(int(m[2] or n - 1), n - 1)) if m else (0, n - 1)
        asked.append((p, b - a + 1)); self.send_response(206 if m else 200); self.send_header("Content-Length", b - a + 1); self.send_header("Content-Range", f"bytes {a}-{b}/{n}"); self.end_headers()
        with open(where(p), "rb") as f:
            f.seek(a); left = b - a + 1
            while left: x = f.read(min(1 << 20, left)); self.wfile.write(x); left -= len(x)
class S(http.server.ThreadingHTTPServer):
    daemon_threads = True
    def handle_error(self, *a): pass
threading.Thread(target=S(("127.0.0.1", 8299), H).serve_forever, daemon=True).start()
shutil.rmtree(D, ignore_errors=True); M = D + "/models/MiniCPM-o-5_5-gguf"; os.makedirs(M); os.link(R + "/MiniCPM-o-5_5-Q4_K_M.gguf", M + "/MiniCPM-o-5_5-Q4_K_M.gguf"); shutil.copy(os.environ.get("EXE", "F:/minicpm-ref/testtarget/release/pyroclast.exe"), D)
p = subprocess.Popen([D + "/pyroclast.exe", "ui", "--port", "8291", "--engine-port", "8184", "--browser", "off"], env={**os.environ, "PYROCLAST_HUB": "http://127.0.0.1:8299"}, stdout=subprocess.DEVNULL)
try:
    import uilib; uilib.U = "http://127.0.0.1:8291"; from uilib import *; api = uilib.api; time.sleep(1); api("/api/folder", {"path": os.path.abspath(D + "/models")})
    while api("/api/models")["busy"]: time.sleep(.3)
    mine = lambda: [(m["name"], m["ok"], m["pictures"], m["live"], m["known"]) for m in api("/api/models")["models"] if "uihub" in m["where"]]
    print("before:", mine())
    print("search:", [(x["id"], x["family"], x["bits"], x["models"]) for x in api("/api/get/search", {"family": "minicpm", "text": "", "order": "downloads"})["projects"]])
    print("versions:", [(m["name"], m["bits"], m["fit"]) for m in api("/api/get/project", {"project": REPO, "family": "minicpm"})["models"]])
    o = api("/api/get/plan", {"project": REPO, "key": "MiniCPM-o-5_5-Q5_K_M"}); print("another file:", o["ok"], o["fit"], o["why"], [(f["name"], f["what"]) for f in o["files"]])
    with uilib.page(size=(1280, 1000)) as g:
        g.goto(uilib.U + "/#get"); until(g, "shop && !scanning && models.length > 0"); g.evaluate("document.getElementById('tested').open = true"); g.evaluate("plan('offer minicpm', { offer: 'minicpm' })"); time.sleep(1.5)
        print("button:", g.inner_text("section.offer:has-text(\"MiniCPM-o\") .version >> nth=0").split("\n")[-1:]); h = g.query_selector("section.offer:has-text('MiniCPM-o')"); h.scroll_into_view_if_needed(); h.screenshot(path=uilib.SHOTS + "get.png"); print(h.inner_text()); print("errors", g.errors)
    q = api("/api/get/plan", {"offer": "minicpm"}); print("plan:", [(f["name"], f["what"], f["there"]) for f in q["files"]], "missing", round(q["missing"] / 2**30, 2), "of", round(q["bytes"] / 2**30, 2)); asked.clear(); t = time.time(); api("/api/get/start", {"plan": q["plan"]})
    while any(j["now"] not in ("done", "failed") for j in api("/api/get/jobs")) and time.time() - t < 90: time.sleep(.5)
    print("after", round(time.time() - t, 1), "s:", [(j["now"], j.get("why")) for j in api("/api/get/jobs")]); api("/api/scan", {})
    while api("/api/models")["busy"]: time.sleep(.3)
    print("now:", mine(), "| the model itself was asked for:", any("Q4_K_M" in a[0] for a in asked))
    bad = [f for f in tree if "/" in f and not (os.path.isfile(M + "/" + f) and os.path.getsize(M + "/" + f) == tree[f]["size"])]; print("missing or of another size:", bad)
    m = next(m for m in api("/api/models")["models"] if "uihub" in m["where"]); l = api("/api/models/look", {"id": m["id"]}); print("delete would take:", [f["name"] for f in l["files"]], l["stays"])
    api("/api/models/delete", {"id": m["id"], "ticket": l["ticket"]}); print("left after deleting:", os.listdir(D + "/models"), "| the original is there:", os.path.isfile(R + "/MiniCPM-o-5_5-Q4_K_M.gguf"))
finally: p.kill(); p.wait(); time.sleep(.3); shutil.rmtree(D, ignore_errors=True)
