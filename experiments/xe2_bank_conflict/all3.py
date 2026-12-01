# Count mads in the main loop (L720 .. its back-jump) whose three sources are distinct GRFs in the same bank (reg % 2).
import re, sys
L = open(sys.argv[1]).read().splitlines()
a = next(i for i, l in enumerate(L) if l.startswith("L720:")); b = next(i for i in range(a, len(L)) if "jmpi" in L[i] and "L720" in L[i])
n = a3 = 0
for l in L[a:b]:
    if " mad " not in l: continue
    ops = re.findall(r"(r\d+|acc\d)\.\d+<", l.split("//")[0])[1:4]; n += 1
    r = [int(o[1:]) for o in ops if o.startswith("r")]
    if len(r) == 3 and len(set(r)) == 3 and len({x % 2 for x in r}) == 1: a3 += 1
print(f"{sys.argv[1]}: loop mads {n}, all-3-same-bank {a3}")
