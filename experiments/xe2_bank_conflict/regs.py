# Register usage of an IGA .asm (Xe2, 64-byte GRF): every rN referenced, with send payload/destination ranges expanded.
import re, sys, collections
used = collections.Counter(); ranged = set()
lines = open(sys.argv[1]).read().splitlines()
for l in lines:
    code = l.split("//")[0]
    for m in re.finditer(r"\br(\d+)\b", code): used[int(m.group(1))] += 1
    m = re.search(r"send\S*\s+\(\d+\|M\d+\)\s+(r\d+|null)(?:\.\d+)?(?::\S+)?\s+(r\d+)(?::\S+)?\s+(r\d+|null)", code)
    c = re.search(r"wr:(\d+)\+(\d+), rd:(\d+)", l)
    if m and c:
        dst, s0, s1 = m.groups(); wr0, wr1, rd = map(int, c.groups())
        for base, n in ((dst, rd), (s0, wr0), (s1, wr1)):
            if base.startswith("r"):
                b = int(base[1:]); [ranged.add(b + k) for k in range(n)]
    for m in re.finditer(r"\br(\d+):(\d+)\b", code):  # explicit ranges rN:k
        b, n = int(m.group(1)), int(m.group(2)); [ranged.add(b + k) for k in range(n)]
allr = set(used) | ranged
free = [r for r in range(1, 127) if r not in allr]
print("used:", sorted(allr)); print("ranged (send ranges):", sorted(ranged)); print("free:", free)
