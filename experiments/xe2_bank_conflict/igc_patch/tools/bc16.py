#!/usr/bin/env python3
# bc16.py ASM... : Xe2 GRF read-conflict counter for the main loop of an IGA .asm (generalizes an earlier three-source counter).
# Model (from causal IGA-rename experiments on B70, see the per-test comments in ../results/rename/specs_half16/spec*.txt and ../results/rename/half_simd16.log):
#  * GRF r has bank r%2 and bundle (r%16)//2, i.e. (bank,bundle) <=> r%16 (128-GRF mode).
#  * A 3-source FPU instruction stalls +1 issue cycle when the GRFs it physically READS contain
#      (a) two distinct GRFs with equal r%16 (same bank and bundle), or
#      (b) three distinct GRFs with equal r%2 (same bank).
#    The destination does not take part.
#  * An operand is physically read unless the previous FPU instruction issued on the XVE came from the same thread and
#    had the same GRF in the same source slot (read suppression). Loop-carried values (chain) are always read;
#    loop-invariant operands are only re-read after a thread switch. Thread switches ("re-read points") happen at:
#      - the first mad of the loop body and the first mad after any non-FPU instruction (int op / branch),
#      - every d-th mad when mads carry an SWSB F@d wait with d < 8 (dependency stall ends the burst),
#      - for loops without SWSB waits on the mads, the 11th mad after the loop head (fetch refill after the taken branch).
#    After a point the re-read probability decays: single-slot operand 1, .25, .15, .05; an invariant GRF used in two slots of
#    the same instruction (e.g. mad r3.10 x r3.8) is re-read again at the next mad: 1, 1, .42, .2.
#  * Loop-control int ops (add/cmp on a GRF) lose co-issue with the FPU when (almost) every loop mad touches the same bank:
#      E1 = max(0, 2.85 - 2*n_free) cycles per iteration, n_free = loop-carried mad GRFs NOT in the induction GRF's bank.
#    For the three probe loop shapes (16 mads/F@4, 32 mads/F@7, 64 mads/no SWSB) the per-position re-read probability is the
#    measured table TABLES (one same-r%16 pair placed at each loop position); BC16_TABLES=0 uses the generic heuristic above.
# Output per file: loop mads; 'potential' = mads whose distinct source GRFs contain a same-r%16 pair or 3 same-bank GRFs
# (position-independent, what RA should drive to 0 for loop-carried values); expected conflict cycles per iteration; E1;
# predicted fraction of peak = mads / (mads + conflicts + E1).
# NOT modelled: a dynamic slow mode ("resonance", 17.3-21 TF at ILP>=8) that appears in some loops with potential == 0 and
# E1 == 0; validate.py flags those as RESONANCE-RISK.  Usage: bc16.py [-v] file.asm ...
import re, sys, os
USE_TABLES = os.environ.get("BC16_TABLES", "1") == "1"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loop import parse, ops
DEC1 = [1.0, 0.25, 0.15, 0.05]; DEC2 = [1.0, 1.0, 0.42, 0.20]
# Measured single-slot re-read probability per loop position (extra cycles caused by one invariant/chain same-r%16 pair
# placed at that position), for the probe loop shapes: key (mads per iteration, SWSB F@d of the mads or 0 if none).
TABLES = {
 (16, 4): [1.0, .25, .15, .05] * 4,
 (32, 7): [1.11, .11, 0, 0, 0, .41, .14, .99, .99, 0, 0, 0, .32, .31, .71, .66, .99, 0, 0, .20, .24, .66, .47, .63, 0, 0, .21, .13, .51, .31, .71, 0],
 (64, 0): [.99, .39] + [0] * 8 + [.99] + [0] * 5 + [.99] + [0] * 15 + [.99] + [0] * 31,
}
def analyze(path, verbose=False):
    L, a, b = parse(path)
    body = [l.split("//")[0] for l in L[a + 1:b + 1]]
    insts = []
    for l in body:
        s = l.strip()
        if not s: continue
        is_mad = re.search(r"\bmad\b", s) is not None
        sw = re.search(r"\{([^}]*)\}", s); d = None
        if sw:
            m = re.search(r"\bF@(\d)", sw.group(1)); d = int(m.group(1)) if m else None
        insts.append((is_mad, s, d))
    written = set()
    for is_mad, s, d in insts:
        o = ops(s)
        if o and not re.search(r"\b(cmp)\b", s.split()[0] if s.split() else ""):
            if o[0][0].startswith("r"): written.add(int(o[0][0][1:]))
    mads = [(s, d) for is_mad, s, d in insts if is_mad]
    n = len(mads)
    # re-read points
    point = [False] * n; mi = -1; after_non = True
    any_sw = any(d is not None and d < 8 for s, d in mads)
    for is_mad, s, d in insts:
        if is_mad:
            mi += 1
            if after_non: point[mi] = True
            after_non = False
        else: after_non = True
    point[0] = True
    if any_sw:
        ds = [d for s, d in mads if d is not None and d < 8]; D = max(set(ds), key=ds.count)
        last = 0
        for i in range(n):
            if point[i]: last = i
            elif i - last >= D: point[i] = True; last = i
    elif n > 10: point[10] = True
    ds = [d for s, d in mads if d is not None and d < 8]
    key = (n, max(set(ds), key=ds.count) if ds else 0)
    table = TABLES.get(key) if USE_TABLES else None
    dist = []; last = 0
    for i in range(n):
        if point[i]: last = i
        dist.append(i - last)
    regs = []
    for s, d in mads:
        o = ops(s)
        src = [(int(r[1:]) if r.startswith("r") else None) for r, sub, _, _ in o[1:4]]
        dst = int(o[0][0][1:]) if o[0][0].startswith("r") else None
        regs.append((dst, src))
    total = 0.0; detail = []; potential = 0
    for i, (dst, src) in enumerate(regs):
        prev = regs[i - 1][1] if i > 0 else regs[-1][1]
        g = [r for r in src if r is not None]
        w = {}
        for slot, r in enumerate(src):
            if r is None: continue
            inv = (r not in written) or (prev[slot] == r)
            if not inv: w[r] = 1.0; continue
            two = src.count(r) >= 2
            if table is not None:
                p = min(1.0, table[i]); p = 1 - (1 - p) * (1 - min(1.0, table[i - 1])) if two else p
            else:
                dec = DEC2 if two else DEC1
                p = dec[dist[i]] if dist[i] < len(dec) else 0.0
            w[r] = max(w.get(r, 0.0), p) if r in w and w[r] < 1.0 else (p if r not in w else w[r])
        distinct = sorted(set(g)); ev = []
        for x in range(len(distinct)):
            for y in range(x + 1, len(distinct)):
                p_, q_ = distinct[x], distinct[y]
                if p_ % 16 == q_ % 16: ev.append(min(w[p_], w[q_]))
        for par in (0, 1):
            same = [r for r in distinct if r % 2 == par]
            if len(same) >= 3: ev.append(min(w[r] for r in same))
        c = max(ev) if ev else 0.0
        potential += 1 if ev else 0
        total += c
        if verbose and c > 0: detail.append((i, dist[i], src, round(c, 2)))
    # E1
    e1 = 0.0
    ind = None
    for is_mad, s, d in insts:
        if not is_mad and re.match(r"^(\(W\)\s*)?add\b", s.replace("(W)", "").strip()):
            o = ops(s)
            if o and o[0][0].startswith("r"): ind = int(o[0][0][1:])
    if ind is not None:
        chain = {r for r, _ in regs if r is not None}
        nfree = sum(1 for r in chain if r % 2 != ind % 2)
        e1 = max(0.0, 2.85 - 2 * nfree)
    frac = n / (n + total + e1)
    return dict(n=n, conf=total, e1=e1, frac=frac, detail=detail, potential=potential, points=[i for i in range(n) if point[i]])
if __name__ == "__main__":
    v = "-v" in sys.argv
    for p in [x for x in sys.argv[1:] if x != "-v"]:
        r = analyze(p, v)
        print(f"{p}: loop mads {r['n']}, mads with a potential read conflict {r['potential']}, expected conflict cycles {r['conf']:.2f}, E1 {r['e1']:.2f}, predicted {r['frac']*100:.1f}% of peak, re-read points {r['points']}")
        for d in r["detail"]: print("   mad", d)
