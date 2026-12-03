#!/usr/bin/env python3
"""Xe2 GRF read-conflict counter for the hottest loop of an IGA .asm (generalizes an earlier three-source counter).

Hardware model (Xe2/BMG, 128-GRF mode; matches IGC visa/G4_BB.cpp emitBankConflictXe + GraphColor.h get_bundle/get_bank,
confirmed on B70 by IGA-rename and synthetic-loop timing):
  * bank = r % 2, bundle = (r % 16) // 2   ->  two GRFs collide in a bundle iff r % 16 is equal.
  * A 3-source instruction reads its sources per pass. Compressed (2-GRF, e.g. SIMD32 f32) = 2 passes:
    pass 1 reads GRF n of every source, pass 2 reads n+1 (a 1-GRF/scalar source is the same GRF in both passes).
  * Per-pass conflict: two distinct GRFs read in the same bundle (BUNDLE), else >= 3 distinct GRFs in one bank (BANK3).
  * Read suppression: per source slot a cache of the last GRF read (src0/src2: 1 GRF; src1 of compressed F/DF: 2 GRFs).
    A source equal to the cached GRF is not read. A 2-GRF src0/src2 alternates n, n+1 so it is never suppressed;
    a scalar src2 (region <0>) or a loop-invariant 1-GRF source is. Same GRF in two sources of one pass = one read.
    Cache entry killed when its GRF is written as dst; flushed by send/math/sync; 2-src instructions overwrite the slots.
  * Suppression is LEAKY on hardware (8 threads interleave), so a conflict that exists only among suppressed reads still
    costs a fraction of a cycle.
Counts per loop iteration (steady state, loop simulated twice):
  FULL  = pass-conflicts that remain with suppression       (~1.0-1.3 cycles each)
  LAT   = pass-conflicts hidden by suppression ("latent")   (~0.16 cycles synthetic, ~0.22 in the probe loops, ~0.28 fma2 half)
  all3  = the original all3.py statistic (mads with 3 distinct same-bank first-GRF sources)
usage: bc.py file.asm [-v]
"""
import re, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import fx

def info(p):
    """-> (is_flush, dst GRFs per pass, sources [(slot, [g_pass1, g_pass2], span_grfs, ty)], npass)"""
    ro = [o for o in p["ops"] if o.get("reg") is not None]
    if p["op"].startswith(("send", "math", "sync", "wait")): return True, None, None, 0
    if not ro: return False, [], [], 1
    dst, srcs = ro[0], ro[1:]
    dg = fx.grfs(dst, p["es"], isdst=True)
    sg = [fx.grfs(s, p["es"]) for s in srcs]
    npass = 2 if (len(dg) > 1 or any(len(g) > 1 for g in sg)) else 1
    out = []
    for i, (s, g) in enumerate(zip(srcs, sg)):
        if not g: out.append((i, [None] * npass, 0, s.get("ty"))); continue
        out.append((i, [g[0], g[min(1, len(g) - 1)]][:npass], len(g), s.get("ty")))
    dpp = [dg[0], dg[min(1, len(dg) - 1)]][:npass] if dg else [None] * npass
    return False, dpp, out, npass

def conflicts(regs):
    """regs: list of distinct GRFs read in one pass -> 'BUNDLE' / 'BANK3' / None"""
    seen = {}
    for r in regs:
        if r % 16 in seen: return "BUNDLE"
        seen[r % 16] = r
    for b in (0, 1):
        if sum(1 for r in regs if r % 2 == b) >= 3: return "BANK3"
    return None

FLUSH_BACKEDGE = os.environ.get("BC_BACKEDGE", "1") == "1"   # taken loop branch flushes the slot caches
TWO_SRC_UPDATES = os.environ.get("BC_2SRC", "1") == "1"       # non-3-src instructions overwrite the slot caches (IGC model)

def analyse3(path):
    """HARD = conflicts that survive ideal suppression (no seams); SEAM = extra FULL conflicts created by suppression-breaking
    seams (loop back-edge, non-3-src instructions); LAT = conflicts hidden by suppression."""
    global FLUSH_BACKEDGE, TWO_SRC_UPDATES
    fb, ts = FLUSH_BACKEDGE, TWO_SRC_UPDATES
    FLUSH_BACKEDGE, TWO_SRC_UPDATES = True, True; r1, _ = analyse(path)
    FLUSH_BACKEDGE, TWO_SRC_UPDATES = False, False; r0, _ = analyse(path)
    FLUSH_BACKEDGE, TWO_SRC_UPDATES = fb, ts
    r1["HARD"] = r0["FULL"]; r1["SEAM"] = r1["FULL"] - r0["FULL"]
    return r1

def analyse(path, verbose=False):
    L = open(path).read().splitlines(); a, b = fx.main_loop(L)
    body = [fx.parse(l) for l in L[a:b]]; body = [p for p in body if p]
    cache = [None, None, None]; c1pair = None; lastcomp = False
    res = dict(mads=0, FULL=0, LAT=0, BUNDLE_F=0, BANK3_F=0, BUNDLE_L=0, BANK3_L=0, all3=0, sameS=0)
    rows = []
    for it in range(2):
        if FLUSH_BACKEDGE: cache = [None, None, None]; c1pair = None; lastcomp = False
        for p in body:
            fl, dpp, srcs, npass = info(p)
            if fl or p["op"] in ("jmpi", "brc", "brd", "if", "else", "endif", "while", "goto", "join", "call", "ret"):
                cache = [None, None, None]; c1pair = None; lastcomp = False; continue
            is3 = p["op"] in ("mad", "add3", "bfn", "csel", "dp4a", "madm", "lrp") and len(srcs) == 3
            if not is3 and not TWO_SRC_UPDATES:
                if dpp: cache = [None if c in dpp else c for c in cache]
                continue
            comp = npass == 2
            # inter-instruction suppression
            reads_sup = [[], []]; reads_all = [[], []]
            supp1 = False
            if comp and lastcomp and len(srcs) > 1 and srcs[1][2] == 2 and srcs[1][3] in ("f", "df") and c1pair == srcs[1][1][0]:
                supp1 = True
            newcache = list(cache)
            for k in range(npass):
                for (i, gp, span, ty) in srcs:
                    g = gp[k]
                    if g is None: continue
                    if k == 1 and span < 2: continue   # 1-GRF/scalar source: read once per instruction (pass 1 only)
                    reads_all[k].append(g)
                    if i == 1 and supp1: continue
                    if i < 3 and newcache[i] == g: continue
                    if i < 3: newcache[i] = g
                    reads_sup[k].append(g)
                # dst kills cache entries (pass k writes dpp[k])
                if dpp and dpp[k] is not None:
                    newcache = [None if c == dpp[k] else c for c in newcache]
            for i in range(len(srcs), 3): newcache[i] = None
            cache = newcache
            if comp and len(srcs) > 1 and srcs[1][2] == 2 and srcs[1][3] in ("f", "df"):
                c1pair = srcs[1][1][0] if not (dpp and srcs[1][1][0] in dpp) else None
            else:
                c1pair = None
            lastcomp = comp
            if not is3 or it == 0: continue
            res["mads"] += 1
            nf = nl = 0; kinds = []
            for k in range(npass):
                rs = sorted(set(reads_sup[k])); ra = sorted(set(reads_all[k]))
                cs = conflicts(rs); ca = conflicts(ra)
                if cs: res["FULL"] += 1; res[cs + "_F"] += 1; nf += 1; kinds.append(f"p{k+1}:{cs}:F")
                elif ca: res["LAT"] += 1; res[ca + "_L"] += 1; nl += 1; kinds.append(f"p{k+1}:{ca}:L")
            r0 = [gp[0] for (i, gp, span, ty) in srcs if gp[0] is not None]
            if len(r0) == 3 and len(set(r0)) == 3 and len({x % 2 for x in r0}) == 1: res["all3"] += 1
            if verbose: rows.append(p["line"].split("//")[0].strip()[:110] + "   " + " ".join(kinds))
    return res, rows

if __name__ == "__main__":
    for f in [x for x in sys.argv[1:] if not x.startswith("-")]:
        r, rows = analyse(f, "-v" in sys.argv)
        for x in rows: print("   ", x)
        h = analyse3(f)
        print(f"{f}: mads {r['mads']} FULL {r['FULL']} (bundle {r['BUNDLE_F']}, bank3 {r['BANK3_F']}; hard {h['HARD']}, seam {h['SEAM']}) "
              f"LAT {r['LAT']} (bundle {r['BUNDLE_L']}, bank3 {r['BANK3_L']}) all3 {r['all3']}")
