"""Summarize a torch-profiler chrome trace (rank 0): GPU kernel time by name, CPU op time, span."""
import collections, glob, gzip, json, sys

d = sys.argv[1]
files = sorted(glob.glob(f"{d}/**/*.json*", recursive=True))
f = next((x for x in files if "rank0" in x or "rank_0" in x or "TP0" in x), files[0])
print("trace", f, "of", len(files))
op = gzip.open if f.endswith(".gz") else open
ev = json.load(op(f, "rt"))["traceEvents"]
k = collections.Counter(); kn = collections.Counter(); cpu = collections.Counter()
t0, t1 = 1e30, 0
for e in ev:
    if e.get("ph") != "X":
        continue
    cat = e.get("cat", "")
    if cat in ("kernel", "gpu_memcpy", "gpu_memset"):
        n = e["name"][:110]
        k[n] += e["dur"]; kn[n] += 1
        t0 = min(t0, e["ts"]); t1 = max(t1, e["ts"] + e["dur"])
    elif cat == "cpu_op":
        cpu[e["name"][:90]] += e["dur"]
tot = sum(k.values())
print(f"GPU busy {tot/1e3:.1f} ms over span {(t1-t0)/1e3:.1f} ms; kernels {sum(kn.values())}")
for n, v in k.most_common(int(sys.argv[2]) if len(sys.argv) > 2 else 40):
    print(f"{v/1e3:9.1f} ms {100*v/tot:5.1f}% n={kn[n]:6d}  {n}")
print("-- top cpu ops (inclusive)")
for n, v in cpu.most_common(25):
    print(f"{v/1e3:9.1f} ms  {n}")
