# Xe2 IGA asm helpers: operand GRF footprints, main-loop extraction, per-pass GRF reads of 3-src instructions.
import re, sys
TS = {"hf": 2, "bf": 2, "f": 4, "df": 8, "w": 2, "uw": 2, "d": 4, "ud": 4, "q": 8, "uq": 8, "b": 1, "ub": 1}
GRF = 64
OPRE = re.compile(r"(-?\(abs\)|-|~)?\b(r\d+|acc\d+|null)(?:\.(\d+))?(<[^>]*>)?(?::([a-z]+))?")
INS = re.compile(r"^\s*(\([^)]*\))?\s*([a-z][a-z0-9.]*)\s+\((\d+)\|M(\d+)\)\s*(\([a-z]+\)f\d+\.\d+)?\s*(.*)$")

def parse(line):
    code = line.split("//")[0].rstrip()
    m = INS.match(code)
    if not m: return None
    pred, op, es, mo, cond, rest = m.groups()
    rest = re.sub(r"\{[^}]*\}\s*$", "", rest).strip()
    toks = rest.split()
    ops = []
    for t in toks:
        mm = re.match(r"^(-|~|\(abs\))?(r\d+|acc\d+|null)(?:\.(\d+))?(<[^>]*>)?(?::([a-z]+))?$", t)
        if mm:
            neg, reg, sub, rgn, ty = mm.groups()
            ops.append(dict(reg=reg, sub=int(sub or 0), rgn=rgn or "", ty=ty or "", tok=t))
        else:
            ops.append(dict(reg=None, tok=t))
    return dict(op=op, es=int(es), mo=int(mo), pred=pred, ops=ops, line=line)

def span_bytes(o, es, isdst):
    ts = TS.get(o["ty"], 4); r = o["rgn"].strip("<>")
    if isdst:
        h = int(r or 1); return (es - 1) * h * ts + ts
    p = [x for x in re.split(r"[;,]", r) if x != ""]
    if not p: return es * ts
    p = list(map(int, p))
    if len(p) == 1:  # <V>  (scalar <0> or 3-src src2 <V>?)
        v = p[0]; return ts if v == 0 else (es - 1) * v * ts + ts
    if len(p) == 2:  # 3-src <V;H>
        v, h = p
        if v == 0 and h == 0: return ts
        if h == 0: return (es - 1) * v * ts + ts
        return (es - 1) * h * ts + ts
    v, w, h = p
    rows = max(1, es // max(w, 1))
    return ((rows - 1) * v + (w - 1) * h) * ts + ts

def grfs(o, es, isdst=False):
    """list of GRF numbers touched by operand o (None for acc/null)"""
    if not o.get("reg") or not o["reg"].startswith("r"): return []
    n = int(o["reg"][1:]); ts = TS.get(o["ty"], 4)
    b0 = n * GRF + o["sub"] * ts; b1 = b0 + span_bytes(o, es, isdst) - 1
    return list(range(b0 // GRF, b1 // GRF + 1))

def passes(o, es, nps):
    """GRFs read in each SIMD pass (nps passes): returns list of sets"""
    if not o.get("reg") or not o["reg"].startswith("r"): return [None] * nps
    ts = TS.get(o["ty"], 4); n = int(o["reg"][1:]); b0 = n * GRF + o["sub"] * ts
    r = o["rgn"].strip("<>"); p = [int(x) for x in re.split(r"[;,]", r) if x != ""] if r else [1]
    if p and all(x == 0 for x in p): return [{b0 // GRF}] * nps   # scalar broadcast
    sub = es // nps; out = []
    for k in range(nps):
        out.append(set(grfs(dict(o, sub=(b0 - n * GRF) // ts + k * sub * (p[0] if len(p) <= 2 and p[-1] == 0 else (p[-1] if len(p) == 3 else 1)), reg=o["reg"]), sub)))
    return out

def main_loop(lines):
    """(start, end) line indices of the backward-branch loop with most mads"""
    labels = {l.split(":")[0]: i for i, l in enumerate(lines) if re.match(r"^L\d+:", l)}
    best = None
    for i, l in enumerate(lines):
        m = re.search(r"jmpi\s+(L\d+)", l)
        if m and m.group(1) in labels and labels[m.group(1)] < i:
            a = labels[m.group(1)]; n = sum(1 for x in lines[a:i] if re.search(r"\bmad\b", x))
            if best is None or n > best[0]: best = (n, a, i)
    return (best[1], best[2]) if best else (0, len(lines))

def loop_mads(path):
    L = open(path).read().splitlines(); a, b = main_loop(L); out = []
    for l in L[a:b]:
        p = parse(l)
        if p and p["op"] == "mad": out.append(p)
    return out

def regs_used(path):
    """all GRFs touched (accurate footprints incl. send ranges)"""
    used = set()
    for l in open(path).read().splitlines():
        p = parse(l)
        if not p: continue
        if p["op"].startswith("send"):
            c = re.search(r"wr:(\d+)\+(\d+), rd:(\d+)", l); rr = [o for o in p["ops"] if o.get("reg") is not None]
            if c and len(rr) >= 3:
                wr0, wr1, rd = map(int, c.groups())
                for o, k in zip(rr[:3], (rd, wr0, wr1)):
                    if o["reg"].startswith("r"): used |= set(range(int(o["reg"][1:]), int(o["reg"][1:]) + max(k, 1)))
            continue
        regops = [o for o in p["ops"] if o.get("reg")]
        for j, o in enumerate(regops):
            used |= set(grfs(o, p["es"], isdst=(j == 0)))
        for m in re.finditer(r"\br(\d+)\b", l.split("//")[0]): used.add(int(m.group(1)))
    return used

if __name__ == "__main__":
    u = regs_used(sys.argv[1]); print("used:", sorted(u)); print("free:", [r for r in range(1, 127) if r not in u])
