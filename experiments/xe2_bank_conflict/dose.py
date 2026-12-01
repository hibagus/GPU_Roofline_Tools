# From v1.asm (src0 = r49 odd, src2 = r3 odd), rename loop src1 GRFs to set how many mads have 3 same-bank sources.
import re, subprocess, sys
SRC = sys.argv[1] if len(sys.argv) > 1 else "v1.asm"  # specific to bin/fma2_bmg.bin (register sets below)
L = open(SRC).read().splitlines()
a = next(i for i, l in enumerate(L) if l.startswith("L720:")); b = next(i for i in range(a, len(L)) if "jmpi" in L[i] and "L720" in L[i])
src1 = []
for l in L[a:b]:
    if " mad " not in l: continue
    ops = re.findall(r"(r\d+|acc\d)\.\d+<", l.split("//")[0])
    if ops[2].startswith("r"): src1.append(int(ops[2][1:]))
ranged = {1, 3, 4, 5, 6, 7, 8, 9, 18, 19, 33, 34, 35, 36, 127}
used = set(int(x) for x in re.findall(r"\br(\d+)\b", "\n".join(l.split("//")[0] for l in L)))
free = [r for r in range(10, 127) if r not in used and r not in ranged]
odd_free = [r for r in free if r % 2]; even_free = [r for r in free if r % 2 == 0]
odd_src = sorted({r for r in src1 if r % 2 and r not in ranged}); even_src = sorted({r for r in src1 if r % 2 == 0 and r not in ranged})
cnt = {r: src1.count(r) for r in set(src1)}
print("src1 GRF uses:", len(src1), "odd regs", odd_src, "even regs", even_src, "free odd", odd_free, "free even", even_free)
variants = {}
# fewer conflicts: move odd src1 regs to even free regs, one by one
m = {}; fe = list(even_free)
for r in odd_src:
    if not fe: break
    m[r] = fe.pop(0); variants[f"dn{len(m)}"] = dict(m)
# more conflicts: move even src1 regs to odd free regs
m = {}; fo = list(odd_free)
for r in even_src:
    if not fo: break
    m[r] = fo.pop(0); variants[f"up{len(m)}"] = dict(m)
for name, mp in variants.items():
    args = ["python3", "rename.py", SRC, f"d_{name}.asm"] + [f"{k}:{v}" for k, v in mp.items()]
    subprocess.run(args, check=True)
    out = subprocess.run(["python3", "all3.py", f"d_{name}.asm"], capture_output=True, text=True).stdout.strip()
    print(name, out.split(": ")[1])
