# Rename GRF registers in an IGA .asm (whole kernel): rename.py in.asm out.asm OLD:NEW [OLD:NEW ...]
import re, sys
src, dst = sys.argv[1], sys.argv[2]
m = {int(a): int(b) for a, b in (x.split(":") for x in sys.argv[3:])}
out = []
for l in open(src).read().splitlines():
    code, sep, com = l.partition("//")
    code = re.sub(r"\br(\d+)\b", lambda g: "r%d" % m.get(int(g.group(1)), int(g.group(1))), code)
    out.append(code + sep + com)
open(dst, "w").write("\n".join(out) + "\n")
