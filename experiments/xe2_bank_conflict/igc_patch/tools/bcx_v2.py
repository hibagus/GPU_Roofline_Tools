#!/usr/bin/env python3
"""bcx_v2.py - Xe2 (B70) GRF read-conflict counter for the hottest loop of an IGA .asm, with the two rules found by the
2026-12-02 rename diagnosis (results/rename_loop_control) added to the v1 model (bcx.py, kept unchanged next to it).

v1 (bcx.py): extra issue cycles per loop iteration from per-pass read conflicts (same r%16 pair = BUNDLE, three
distinct GRFs in one bank = BANK3), read suppression, E1; predicted TF = peak * ideal / (ideal + extra).

v2 changes
  R1 (loop control, latency-bound loops). When the loop is latency-bound (ILP = mads / longest mad dependence chain in one
     iteration <= 2) and the loop counter GRF (a GRF read by a loop cmp and written by a loop add) is in the bank of the
     loop-invariant GRFs the mads read (all of them in one bank; a scalar read as src2 does not count), the loop runs
     about 20% slower (measured with renames: ILP1 -21%; ILP2 -13% with c moved into the counter's bank and -21% with
     the counter moved into c's bank; counter or invariant moved back = recovered).
     -> flag LC, TF *= LC_FACTOR (0.80). E1 is not used for latency-bound loops (the renames contradict it there).
  R2 (same r%16 pairs, throughput-bound loops). A pair costs about 1 cycle per iteration only where read suppression is
     broken around the loop control: hf SIMD32 (h32) and other 1-pass mads within 2 mads of the loop add or cmp, or between
     them when they are at most 8 mads apart (ILP96: mads 95, 96, 1 cost, 75/76 free; fma2: mad 118 costs); FP32 SIMD16
     (f16): 0.3 cycles per pair before the loop cmp (ILP64 SV float: 6 pairs at mads 22-59 = 1.6 cycles, 6 pairs after the
     cmp = 0). Elsewhere a pair is free. For h32 and f16 the v1 BUNDLE terms are replaced by this; the v1 BANK3 terms stay.
     h16 (bc16, measured position tables) and f32 (2-pass) keep the v1 model.
  Not modelled: the chain-order dependence of BANK3 cost (ILP96: 48 three-odd mads cost 0 in stock and ~6 cycles with B8's
  chain order), the bimodal FP16 SIMD16 ILP>=8 mode, FMA3 counter behaviour (counter bank did not matter there).

usage: bcx_v2.py FILE.asm ...    one line per file:
  FILE cls n=.. ilp=.. LC=0|1 lat=0|1 pairsW=.. | v1 extra .. TF .. | extra E (detail) TF T
"""
import os, re, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import bc16, bc, fx  # noqa: E402

LC_FACTOR = 0.80
BR = re.compile(r"\b(jmpi|goto|while|brc|brd)\b[^L]*((?:L\d+\s*)+)")
COEF = {"h32": (1.0, 0.313, 0.313), "f16": (1.0, 1.55, 0.028), "f32": (1.017, 1.835, 0.015)}


def find_loop(L):
    labels = {l.split(":")[0].strip(): i for i, l in enumerate(L) if re.match(r"^\w+:\s*$", l)}
    best = None
    for i, l in enumerate(L):
        m = BR.search(l.split("//")[0])
        if not m:
            continue
        for lab in m.group(2).split():
            if lab in labels and labels[lab] < i:
                a = labels[lab]
                n = sum(1 for x in L[a:i] if re.search(r"\bmad\b", x.split("//")[0]))
                if n and (best is None or n > best[0]):
                    best = (n, a, i)
    return (best[1], best[2]) if best else None


def _bc16_parse(path):
    L = open(path).read().splitlines()
    lp = find_loop(L)
    if lp is None:
        raise ValueError("no loop")
    return L, lp[0], lp[1]


bc16.parse = _bc16_parse
def _fx_main_loop(L):
    lp = find_loop(L)
    if lp is None:
        raise ValueError("no loop")
    return lp


fx.main_loop = _fx_main_loop


def classify(L, lp):
    cls = collections.Counter()
    npass = 1
    for l in L[lp[0]:lp[1]]:
        p = fx.parse(l)
        if not p or p["op"] != "mad":
            continue
        ro = [o for o in p["ops"] if o.get("reg")]
        ty = ro[0]["ty"] if ro else ""
        _, _, _, np_ = bc.info(p)
        npass = max(npass, np_)
        if ty == "hf" and p["es"] == 16:
            cls["h16"] += 1
        elif ty == "hf" and p["es"] == 32:
            cls["h32"] += 1
        elif ty == "f" and np_ == 1:
            cls["f16"] += 1
        elif ty == "f" and np_ == 2:
            cls["f32"] += 1
        else:
            cls["other2" if np_ == 2 else "other1"] += 1
    if not cls:
        return None, 0, npass
    return cls.most_common(1)[0][0], sum(cls.values()), npass


def _is_scalar(o):
    r = o.get("rgn", "").strip("<>")
    nums = [int(x) for x in re.split(r"[;,]", r) if x != ""] if r else []
    return bool(nums) and all(x == 0 for x in nums)


def _locs(o, es, isdst=False):
    if not o.get("reg"):
        return set()
    if o["reg"].startswith("acc"):
        return {o["reg"]}
    return set(fx.grfs(o, es, isdst))


def structure(L, lp):
    """loop facts: mads (list of (src operand list, es)), ILP, counter GRF, add/cmp mad positions, invariant banks."""
    a, b = lp
    body = [(l, fx.parse(l)) for l in L[a:b + 1]]
    written = set()
    for l, p in body:
        if p and p["ops"] and p["ops"][0].get("reg") and not p["op"].startswith(("send", "cmp")):
            written |= _locs(p["ops"][0], p["es"], True)
        if p and p["op"].startswith("send"):  # send dst footprint: rd count
            c = re.search(r"rd:(\d+)", l)
            ro = [o for o in p["ops"] if o.get("reg")]
            if c and ro and ro[0]["reg"].startswith("r"):
                written |= set(range(int(ro[0]["reg"][1:]), int(ro[0]["reg"][1:]) + max(int(c.group(1)), 1)))
    mads = []
    depth = {}
    lastw = {}
    nmad = 0
    add_pos = cmp_pos = None
    counter = None
    adds = {}
    cmps = []
    for l, p in body:
        if not p:
            continue
        ro = [o for o in p["ops"] if o.get("reg")]
        if p["op"] == "mad" and len(ro) == 4:
            dst, srcs = ro[0], ro[1:]
            d = 1
            for s in srcs:
                for g in _locs(s, p["es"]):
                    if g in lastw:
                        d = max(d, depth[lastw[g]] + 1)
            depth[nmad] = d
            for g in _locs(dst, p["es"], True):
                lastw[g] = nmad
            mads.append((srcs, p["es"], nmad))
            nmad += 1
        elif p["op"] == "add" and ro and ro[0]["reg"].startswith("r") and p["es"] == 1:
            adds[int(ro[0]["reg"][1:])] = nmad
        elif p["op"] == "cmp":
            cmps.append((nmad, [o for o in ro[1:] if o["reg"].startswith("r")]))
    for pos, srcs in cmps:
        for o in srcs:
            g = int(o["reg"][1:])
            if g in adds:
                counter, add_pos, cmp_pos = g, adds[g], pos
    chain = max(depth.values()) if depth else 1
    ilp = nmad / chain if chain else 0
    inv_banks = set()
    for srcs, es, _ in mads:
        for slot, o in enumerate(srcs):
            if not o["reg"].startswith("r"):
                continue
            gs = set(fx.grfs(o, es))
            if gs & written:
                continue
            if slot == 2 and _is_scalar(o):
                continue
            inv_banks |= {g % 2 for g in gs}
    return dict(mads=mads, n=nmad, chain=chain, ilp=ilp, counter=counter, add_pos=add_pos, cmp_pos=cmp_pos,
                inv_banks=inv_banks)


def pair_mads(path):
    """per loop mad (in order): number of passes with a same-r%16 pair among the distinct GRFs read (no suppression).
    A one-GRF source of a 2-pass mad is read in the first pass only."""
    L = open(path).read().splitlines()
    lp = find_loop(L)
    out = []
    for l in L[lp[0]:lp[1]]:
        p = fx.parse(l)
        if not p or p["op"] != "mad":
            continue
        _, _, srcs, npass = bc.info(p)
        k = 0
        for ps in range(npass):
            regs = sorted({gp[ps] for (i, gp, span, ty) in srcs if gp[ps] is not None and (ps == 0 or span >= 2)})
            if len({r % 16 for r in regs}) < len(regs):
                k += 1
        out.append(k)
    return out


def window(n, add_pos, cmp_pos):
    """mad indices (0-based) where read suppression is broken by the loop add/cmp (R2, h32)."""
    w = set()
    for x in (add_pos, cmp_pos):
        if x is None:
            continue
        for d in (-2, -1, 0, 1):
            w.add((x + d) % n)
    if add_pos is not None and cmp_pos is not None and 0 <= cmp_pos - add_pos <= 8:
        w |= set(range(add_pos, cmp_pos))
    return w


def bank3_only(path):
    orig = bc.conflicts

    def c3(regs):
        for b_ in (0, 1):
            if sum(1 for r in regs if r % 2 == b_) >= 3:
                return "BANK3"
        return None
    bc.conflicts = c3
    try:
        return bc.analyse3(path)
    finally:
        bc.conflicts = orig


def analyse(path):
    L = open(path).read().splitlines()
    lp = find_loop(L)
    if lp is None:
        return None
    cls, n, npass = classify(L, lp)
    if cls is None:
        return None
    st = structure(L, lp)
    lat = st["ilp"] <= 2.0
    lc = bool(lat and st["counter"] is not None and len(st["inv_banks"]) == 1 and
              st["counter"] % 2 in st["inv_banks"])
    r16 = bc16.analyze(path)
    e1 = r16["e1"]
    # ---- v1 prediction
    if cls == "h16":
        v1_extra = r16["conf"] + e1
        ideal = r16["n"]
    else:
        h = bc.analyse3(path)
        k = cls if cls in COEF else ("f32" if cls == "other2" else "f16")
        a_, b_, c_ = COEF[k]
        v1_extra = a_ * h["HARD"] + b_ * h["SEAM"] + c_ * h["LAT"]
        ideal = h["mads"] * (2 if k == "f32" else 1)
    peak = 45.87 if cls == "h32" else 22.93
    v1_tf = peak * ideal / (ideal + v1_extra) if ideal else 0.0
    # ---- v2 prediction
    pairsW = 0.0
    if cls in ("h32", "other1", "f16"):
        h3 = bank3_only(path)
        k = "h32" if cls in ("h32", "other1") else "f16"
        a_, b_, c_ = COEF[k]
        extra = a_ * h3["HARD"] + b_ * h3["SEAM"] + c_ * h3["LAT"]
        pm = pair_mads(path)
        if k == "h32":
            w = window(len(pm), st["add_pos"], st["cmp_pos"])
            pairsW = float(sum(c for i, c in enumerate(pm) if i in w))
        else:
            lim = st["cmp_pos"] if st["cmp_pos"] is not None else len(pm)
            pairsW = 0.3 * sum(c for i, c in enumerate(pm) if i < lim)
        extra += pairsW
        det = f"BANK3 H {h3['HARD']} S {h3['SEAM']} L {h3['LAT']} + pairs@ctl {pairsW:.2f}"
    elif cls == "h16":
        extra = r16["conf"] + (0.0 if lat else e1)
        det = f"bc16 conf {r16['conf']:.2f} E1 {0.0 if lat else e1:.2f}"
    else:
        extra = v1_extra
        det = "v1"
    tf = peak * ideal / (ideal + extra) if ideal else 0.0
    if lc:
        tf *= LC_FACTOR
        det += f" LC x{LC_FACTOR}"
    return dict(cls=cls, n=n, ilp=st["ilp"], lc=lc, lat=lat, pairsW=pairsW, v1_extra=v1_extra, v1_tf=v1_tf,
                extra=extra, tf=tf, det=det, counter=st["counter"], inv=sorted(st["inv_banks"]))


if __name__ == "__main__":
    for p in sys.argv[1:]:
        x = analyse(p)
        if not x:
            print(p, None)
            continue
        print(f"{p} {x['cls']} n={x['n']} ilp={x['ilp']:.1f} LC={int(x['lc'])} lat={int(x['lat'])} "
              f"ctr=r{x['counter']} inv={x['inv']} pairsW={x['pairsW']:.2f} | v1 extra {x['v1_extra']:.2f} TF "
              f"{x['v1_tf']:.2f} | extra {x['extra']:.2f} ({x['det']}) TF {x['tf']:.2f}")
