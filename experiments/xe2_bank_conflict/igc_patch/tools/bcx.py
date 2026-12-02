#!/usr/bin/env python3
"""bcx.py - combined Xe2 (B70) GRF read-conflict counter for the hottest loop of an IGA .asm.

It joins the two GPU-validated counters of phase 2:
  * half16/tools/bc16.py (SIMD16 half, sub-GRF operands; R1 same-r%16 pair, R2 three same-bank, re-read tables, E1)
  * float32/bc.py        (1-pass and compressed 2-pass mads; per-pass BUNDLE/BANK3 with slot read suppression ->
                          HARD / SEAM / LAT counts)
and turns them into one number, the predicted extra issue cycles per loop iteration, per kernel class:
  h16 (hf, SIMD16)         : bc16 expected conflict cycles + E1                      (r=0.95 on 325 IGA renames)
  h32 (hf, SIMD32)         : 1.0*HARD + 0.313*SEAM + 0.313*LAT                       (fithalf.py, R^2 0.989)
  f16 (f, SIMD16)          : 1.0*HARD + 1.55*SEAM + 0.028*LAT                        (fit.py float_sg16, R^2 0.95)
  f32 (f, SIMD32 2-pass)   : 1.017*HARD + 1.835*SEAM + 0.015*LAT                     (fit.py, R^2 0.968, n=145)
  other (df/int/mixed)     : f32 coefficients if the mads are 2-pass, else f16 ones
HARD coefficients that the fits could not see (no HARD rows) are set to 1.0 (about 1 cycle per pass); the h32 SEAM
coefficient is floored at the LAT one. E1 (bc16: loop add's GRF bank vs the loop-carried mad GRFs) is in the
prediction for h16 only; it is reported for every class.
Predicted TF = peak * ideal / (ideal + extra), ideal = mads * passes, peak 45.87 for h32 and 22.93 otherwise.

usage:
  bcx.py FILE.asm ...                                 per-file report
  bcx.py cmp SET VAR0 VAR1 ...                        table over $BCX_WORK/p2/v2/runs/<VAR>/<SET>/<b>/<b>.iga.asm
  bcx.py validate VAR_STOCK VAR_V1                    predicted vs measured TF (probe kernels, phase-1/2 GPU logs)
"""
import os, re, sys, glob, statistics, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
# cmp/validate read a local work tree of GenX_IR runs and GPU logs; set BCX_WORK to its root.
H = os.environ.get("BCX_WORK", ".")
import bc16, bc, fx  # noqa: E402

BR = re.compile(r"\b(jmpi|goto|while|brc|brd)\b[^L]*((?:L\d+\s*)+)")


def find_loop(L):
    """(label line, branch line) of the backward-branch loop with the most mads, or None."""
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


def _fx_main_loop(L):
    lp = find_loop(L)
    if lp is None:
        raise ValueError("no loop")
    return lp


bc16.parse = _bc16_parse
fx.main_loop = _fx_main_loop

COEF = {"h32": (1.0, 0.313, 0.313), "f16": (1.0, 1.55, 0.028), "f32": (1.017, 1.835, 0.015)}


def classify(path):
    L = open(path).read().splitlines()
    lp = find_loop(L)
    if lp is None:
        return None, 0, 1
    cls = collections.Counter()
    npass = 1
    for l in L[lp[0]:lp[1]]:
        p = fx.parse(l)
        if not p or p["op"] != "mad":
            continue
        ro = [o for o in p["ops"] if o.get("reg")]
        ty = ro[0]["ty"] if ro else ""
        _, dpp, srcs, np_ = bc.info(p)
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


def analyse(path):
    """-> dict(cls, n, extra, tf, e1, detail...) or None if the kernel has no loop with mads."""
    cls, n, npass = classify(path)
    if cls is None:
        return None
    r16 = bc16.analyze(path)
    e1 = r16["e1"]
    out = dict(cls=cls, n=n, e1=e1)
    if cls == "h16":
        extra = r16["conf"] + e1
        ideal = r16["n"]
        out.update(pot=r16["potential"], conf=r16["conf"], HARD=None, SEAM=None, LAT=None)
        h = bc.analyse3(path)
        out.update(bcF=h["FULL"], bcL=h["LAT"])
        det = f"pot {r16['potential']} conf {r16['conf']:.2f} E1 {e1:.2f}"
    else:
        h = bc.analyse3(path)
        k = cls if cls in COEF else ("f32" if cls == "other2" else "f16")
        a, b, c = COEF[k]
        extra = a * h["HARD"] + b * h["SEAM"] + c * h["LAT"]
        ideal = h["mads"] * (2 if k == "f32" else 1)
        out.update(pot=r16["potential"], conf=None, HARD=h["HARD"], SEAM=h["SEAM"], LAT=h["LAT"], all3=h["all3"])
        det = f"H {h['HARD']} S {h['SEAM']} L {h['LAT']} E1 {e1:.2f}"
    peak = 45.87 if cls == "h32" else 22.93
    out.update(extra=extra, ideal=ideal, tf=peak * ideal / (ideal + extra) if ideal else 0.0, det=det, peak=peak)
    return out


def hdr(path):
    L = open(path, errors="replace").read().splitlines()
    g = lambda pat, d="-": next((m.group(1) for l in L for m in [re.match(pat, l)] if m), d)
    return dict(name=g(r"//\.kernel (\S+)"), ra=g(r"//\.RA type\s+(\S+)").replace("_RA", ""),
                inst=g(r"//\.instCount (\d+)"), spill=g(r"//\.spill size (\d+)", "0"))


RUNS = H + "/p2/v2/runs"


def cmp(S, V, eps=0.05):
    base = f"{RUNS}/{V[0]}/{S}"
    tot = collections.Counter()
    rows = []
    for d in sorted(glob.glob(base + "/*/")):
        b = os.path.basename(d.rstrip("/"))
        info = {}
        for v in V:
            p = f"{RUNS}/{v}/{S}/{b}/{b}"
            if not os.path.exists(p + ".dat"):
                info[v] = None
                continue
            r = hdr(p + ".asm")
            r["dat"] = open(p + ".dat", "rb").read()
            try:
                r["bc"] = analyse(p + ".iga.asm")
            except Exception as e:  # noqa: BLE001
                r["bc"] = None
                r["err"] = str(e)
            info[v] = r
        r0 = info[V[0]]
        if r0 is None:
            continue
        tot["kernels"] += 1
        line = f"{r0['name'][:34]:34s}"
        flags = []
        for v in V:
            r = info[v]
            if r is None:
                line += f" | {v}: MISSING"
                flags.append(v + ":missing")
                continue
            same = "=" if (v != V[0] and r["dat"] == r0["dat"]) else (" " if v == V[0] else "*")
            x = r["bc"]
            s = f" | {v[:6]:6s}{same} {r['ra'][:20]:20s} i={r['inst']:>5s} sp={r['spill']}"
            if x:
                s += f" {x['cls']} n={x['n']:3d} +{x['extra']:5.2f} ({x['det']}) TF {x['tf']:5.2f}"
            line += s
            if v == V[0]:
                continue
            if same == "*":
                tot[v + ".changed"] += 1
            for k in ("ra", "inst", "spill"):
                if r[k] != r0[k]:
                    tot[f"{v}.{k}-changed"] += 1
                    flags.append(f"{v}:{k}")
            if r["inst"] != "-" and r0["inst"] != "-" and int(r["inst"]) > int(r0["inst"]):
                tot[v + ".inst-up"] += 1
                flags.append(f"{v}:INST-UP")
            if int(r["spill"]) > int(r0["spill"]):
                tot[v + ".spill-up"] += 1
                flags.append(f"{v}:SPILL-UP")
            x0 = r0["bc"]
            if x and x0:
                tot[v + ".extra"] += x["extra"]
                tot[V[0] + ".extra@" + v] += x0["extra"]
                if x["extra"] > x0["extra"] + eps:
                    tot[v + ".WORSE"] += 1
                    flags.append(f"{v}:WORSE({x0['extra']:.2f}->{x['extra']:.2f})")
                elif x["extra"] < x0["extra"] - eps:
                    tot[v + ".better"] += 1
                if x["e1"] > x0["e1"] + 1e-9:
                    tot[v + ".E1-up"] += 1
                    flags.append(f"{v}:E1-up")
        rows.append(line + ("   <<" + " ".join(flags) if flags else ""))
    print("\n".join(rows))
    print("TOTALS", S, {k: (round(v, 2) if isinstance(v, float) else v) for k, v in sorted(tot.items())})


def measured():
    """kernel -> {'stock': median TF, 'v1': median TF} from the phase-1/2 GPU logs."""
    t = collections.defaultdict(lambda: collections.defaultdict(list))
    for l in open(H + "/gpu/timing.log"):
        m = re.search(r"^(stock|patch) r\d+ \S+ (k_\w+) .* med ([\d.]+)", l)
        if m:
            t[m.group(2)]["stock" if m.group(1) == "stock" else "v1"].append(float(m.group(3)))
    for l in open(H + "/p2/float32/results.log"):
        m = re.search(r" r\d+ ([SP])_(k_\w+) \S+ TF ([\d.]+)", l)
        if m:
            t[m.group(2)]["stock" if m.group(1) == "S" else "v1"].append(float(m.group(3)))
    for l in open(H + "/p2/half16/all_base.log"):
        m = re.search(r" (st|pa)_\S+\s+(k_\w+)\s+med\s+([\d.]+)", l)
        if m:
            t[m.group(2)]["stock" if m.group(1) == "st" else "v1"].append(float(m.group(3)))
    return {k: {v: statistics.median(x) for v, x in d.items()} for k, d in t.items()}


def validate(vs, v1):
    M = measured()
    pts = collections.defaultdict(list)
    for var, key in ((vs, "stock"), (v1, "v1")):
        for d in sorted(glob.glob(f"{RUNS}/{var}/probe/*/")):
            b = os.path.basename(d.rstrip("/"))
            name = hdr(f"{d}/{b}.asm")["name"]
            if name not in M or key not in M[name]:
                continue
            x = analyse(f"{d}/{b}.iga.asm")
            if not x:
                continue
            res = "RES" if (x["cls"] == "h16" and x["n"] >= 32 and x["pot"] == 0 and x["e1"] == 0) else ""
            if "float_sg16_ilp4" in name:
                res = "LATENCY"  # latency-bound at 19.05/19.69 TF with 0 conflicts (float32 finding F)
            pts[x["cls"]].append((name, key, M[name][key], x["tf"], res))
    allp = []
    for c, P in sorted(pts.items()):
        for name, key, m, p, res in P:
            print(f"{c} {key:5s} {name:28s} meas {m:6.2f} pred {p:6.2f} {res}")
        Q = [(m / (45.87 if c == "h32" else 22.93), p / (45.87 if c == "h32" else 22.93)) for _, _, m, p, res in P if not res]
        allp += Q
        if len(Q) > 2:
            print(f"== {c}: n={len(Q)} r={pear(Q):.3f} MAE={statistics.mean(abs(a - b) for a, b in Q) * 100:.2f}% of peak")
    print(f"== all (fraction of peak, excluding h16 resonance-risk and latency-bound f16 ilp4): n={len(allp)} r={pear(allp):.3f} "
          f"MAE={statistics.mean(abs(a - b) for a, b in allp) * 100:.2f}% of peak")


def pear(Q):
    xs, ys = zip(*Q)
    mx, my = statistics.mean(xs), statistics.mean(ys)
    sx = sum((x - mx) ** 2 for x in xs) ** .5
    sy = sum((y - my) ** 2 for y in ys) ** .5
    return sum((x - mx) * (y - my) for x, y in Q) / (sx * sy) if sx and sy else float("nan")


if __name__ == "__main__":
    a = sys.argv[1:]
    if a and a[0] == "cmp":
        cmp(a[1], a[2:])
    elif a and a[0] == "validate":
        validate(a[1], a[2])
    else:
        for p in a:
            x = analyse(p)
            print(p, x and f"{x['cls']} n={x['n']} extra {x['extra']:.2f} ({x['det']}) TF {x['tf']:.2f}")
