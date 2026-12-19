import collections, sys
# py-spy raw (collapsed) -> top self frames and top inclusive frames
self_c, incl, tot = collections.Counter(), collections.Counter(), 0
for line in open(sys.argv[1]):
    stack, _, n = line.rstrip().rpartition(" ")
    n = int(n); tot += n
    frames = stack.split(";")
    self_c[frames[-1][:120]] += n
    for f in set(frames):
        incl[f[:120]] += n
print("samples", tot)
print("-- self"); [print(f"{100*v/tot:5.1f}% {k}") for k, v in self_c.most_common(14)]
print("-- inclusive"); [print(f"{100*v/tot:5.1f}% {k}") for k, v in incl.most_common(22)]
