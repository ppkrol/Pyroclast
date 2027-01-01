"""The same model started again and again while it runs, as new settings do it. Once, this sometimes failed: "The running model could not be stopped"."""
import sys,time; sys.path.insert(0,"F:/minicpm-ref/scripts"); from uilib import *
ready(); m = next(m for m in api("/api/models")["models"] if m["name"] == "MiniCPM-o-5_5-Q4_K_M"); n = 0
for i in range(int(sys.argv[1])):
    time.sleep(.4 + .13 * (i % 4)); api("/api/start", {"id": m["id"]}); n += 1; time.sleep(1.2)
print(n, "starts, none refused"); ready(); print("runs:", api("/api/state")["engine"])
