# loop.py ASM [--all]: print the main loop (label .. backward jmpi with the most mads) of an IGA .asm, compactly.
import re, sys
def parse(path):
    L = open(path).read().splitlines()
    labels = {l.rstrip(":").strip(): i for i, l in enumerate(L) if re.match(r"^\w+:\s*$", l)}
    loops = []
    for i, l in enumerate(L):
        m = re.search(r"jmpi\s+(\w+)", l.split("//")[0])
        if m and m.group(1) in labels and labels[m.group(1)] < i:
            a = labels[m.group(1)]; loops.append((sum(" mad " in x for x in L[a:i]), a, i))
    n, a, b = max(loops)
    return L, a, b
OP = re.compile(r"\b(r\d+|acc\d+)\.(\d+)(<[^>]*>)?:(\w+)")
def ops(line):
    return [(o[0], int(o[1]), o[2] or "", o[3]) for o in OP.findall(line.split("//")[0])]
if __name__ == "__main__":
    L, a, b = parse(sys.argv[1])
    for l in L[a:b + 1]:
        code = l.split("//")[0].rstrip()
        if " mad " in code:
            o = ops(code); sw = re.search(r"\{[^}]*\}", code)
            print("  mad  " + "  ".join(f"{r}.{s}" for r, s, _, _ in o) + "   " + (sw.group(0) if sw else ""))
        else:
            print("  " + re.sub(r"\s+", " ", code.strip()))
