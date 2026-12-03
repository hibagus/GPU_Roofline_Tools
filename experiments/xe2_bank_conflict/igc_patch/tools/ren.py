# Whole-kernel GRF rename of one kernel in a zebin, keeping instructions, SWSB and size.
# ren.py <in.zebin> <kernel> <out.zebin> MAP...   MAP: "A:B" renames GRF rA to rB everywhere;
# "A.x:B.y" renames only the sub-register token rA.x (any type) to rB.y. All maps apply simultaneously.
# Checks: every target GRF is unused in the original (unless it is itself renamed away), IGA assembles the
# result, and the new .text has the same size. Writes <out>.asm next to the zebin.
import os, re, subprocess, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))  # ../../zebin.py
import zebin
IGA = os.environ.get("IGA", "iga64")
TS = {"b": 1, "ub": 1, "w": 2, "uw": 2, "hf": 2, "bf": 2, "d": 4, "ud": 4, "f": 4, "q": 8, "uq": 8, "df": 8}
OPND = re.compile(r"\br(\d+)(?:\.(\d+))?(<[0-9;,]+>)?(?::(\w+))?")

MULTI = set()
def footprint(asm):
    """GRFs touched by each line (approximate: contiguous span from region and exec size; send lengths from comment)."""
    used = set()
    for l in asm.splitlines():
        code, _, com = l.partition("//")
        m = re.search(r"\((\d+)\|M\d+\)", code); E = int(m.group(1)) if m else 1
        if re.search(r"\bsend", code):
            toks = code.split()
            regs = [t for t in toks if re.fullmatch(r"r\d+(:\d+)?", t) or t.startswith("null")]
            lens = re.search(r"wr:(\d+)\+(\d+), rd:(\d+)", com)
            if lens:
                w0, w1, rd = map(int, lens.groups())
                for t, n in zip(regs[:3], (rd, w0, w1)):
                    if t.startswith("r"):
                        b = int(t[1:].split(":")[0]); used.update(range(b, b + max(n, 1)))
                        if n > 1: MULTI.update(range(b, b + n))
            continue
        for mo in OPND.finditer(code):
            r, sub, reg, ty = int(mo.group(1)), int(mo.group(2) or 0), mo.group(3), mo.group(4)
            ts = TS.get(ty, 4)
            nums = [int(x) for x in re.findall(r"\d+", reg)] if reg else [1]
            if len(nums) == 3: v, w, h = nums; stride = 0 if (v == 0 and h == 0) else (v // max(w, 1) if w else h) or h
            elif len(nums) == 2: stride = max(nums)
            else: stride = nums[0]
            nel = 1 if stride == 0 else E
            span = sub * ts + ((nel - 1) * max(stride, 1) + 1) * ts
            used.update(range(r, r + (span + 63) // 64))
            if (span + 63) // 64 > 1: MULTI.update(range(r, r + (span + 63) // 64))
    return used

def main():
    src, kern, out = sys.argv[1], sys.argv[2], sys.argv[3]
    whole, subm = {}, {}
    for m in sys.argv[4:]:
        a, b = m.split(":")
        if "." in a:
            b, _, tf = b.partition("/")  # optional type filter, e.g. 3.0:114.0/d,ud
            subm[a] = (b, set(tf.split(",")) if tf else None)
        else: whole[int(a)] = int(b)
    b = bytearray(open(src, "rb").read()); secs = zebin.sections(b); off, sz = secs[".text." + kern]
    base = out[:-4] if out.endswith(".bin") else out
    open(base + ".orig.text", "wb").write(b[off:off + sz])
    subprocess.run([IGA, "-d", "-p=xe2", base + ".orig.text", "-o", base + ".orig.asm"], check=True)
    asm = open(base + ".orig.asm").read()
    used = footprint(asm)
    gone = set(whole)  # registers renamed away entirely
    for a, t in whole.items():
        if (a in MULTI or t in MULTI) and not os.environ.get("ALLOW_MULTI"):
            sys.exit(f"r{a} or r{t} is part of a multi-GRF operand; whole-register map {a}:{t} refused")
    for a, t in whole.items():
        if t in used and t not in gone: sys.exit(f"target r{t} is used in the original")
    for a, (t, tf) in subm.items():
        tys = {mo.group(4) for mo in OPND.finditer("\n".join(l.partition("//")[0] for l in asm.splitlines()))
               if f"{mo.group(1)}.{mo.group(2)}" == a}
        if tf is None and len({TS.get(x, 4) for x in tys}) > 1: sys.exit(f"sub-register {a} is used with several types {tys}; give a type filter")
        tr = int(t.split(".")[0])
        if tr in used and tr not in gone and not os.environ.get("FORCE_SUB"): sys.exit(f"target r{tr} (sub-register map {a}) is used in the original")
    def rep(mo):
        r, sub = mo.group(1), mo.group(2)
        key = f"{r}.{sub}" if sub is not None else None
        if key in subm and (subm[key][1] is None or mo.group(4) in subm[key][1]):
            return "r" + subm[key][0] + mo.group(0)[len("r" + key):]
        n = whole.get(int(r), int(r))
        return "r%d" % n + mo.group(0)[len("r" + r):]
    lines = []
    for l in asm.splitlines():
        code, sep, com = l.partition("//")
        lines.append(OPND.sub(rep, code) + sep + com)
    open(base + ".asm", "w").write("\n".join(lines) + "\n")
    subprocess.run([IGA, "-a", "-p=xe2", base + ".asm", "-o", base + ".text"], check=True)
    nt = open(base + ".text", "rb").read()
    if len(nt) != sz: sys.exit(f"size changed {len(nt)} != {sz}")
    b[off:off + sz] = nt; open(out, "wb").write(b)
    nd = sum(1 for x, y in zip(asm.splitlines(), lines) if x != y)
    print(f"{out}: {nd} lines changed, size {sz}")
main()
