#!/usr/bin/env python3
"""regdiff.py ORIG.asm RENAMED.asm : list the GRF substitutions between an IGA disassembly and its renamed copy
(same instructions; only register numbers differ). Prints one line: old->new pairs, sub-register granularity."""
import re, sys
REG = re.compile(r"\br(\d+)(?:\.(\d+))?")
def regs(line):
    line = line.split("//")[0]
    return [(m.group(1), m.group(2)) for m in REG.finditer(line)]
a = [l for l in open(sys.argv[1]) if l.strip()]
b = [l for l in open(sys.argv[2]) if l.strip()]
if len(a) != len(b):
    sys.exit("line count differs")
pairs = {}
for la, lb in zip(a, b):
    ra, rb = regs(la), regs(lb)
    if len(ra) != len(rb):
        sys.exit("register count differs: " + la.strip())
    for (ga, sa), (gb, sb) in zip(ra, rb):
        if ga != gb:
            key = f"r{ga}" + (f".{sa}" if sa is not None else "")
            val = f"r{gb}" + (f".{sb}" if sb is not None else "")
            pairs.setdefault(key, set()).add(val)
def k(s):
    g, _, sub = s[1:].partition(".")
    return (int(g), int(sub) if sub else -1)
print(" ".join(f"{o}->{'/'.join(sorted(pairs[o]))}" for o in sorted(pairs, key=k)) or "(none)")
