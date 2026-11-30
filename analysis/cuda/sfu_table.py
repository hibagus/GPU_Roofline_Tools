#!/usr/bin/env python3
"""SFU / math-function table from the micro `sfu` step, side by side per GPU, with FLOP equivalents.

Usage: sfu_table.py LABEL=RESULT_DIR[:SASS_MIX.txt] ...
  RESULT_DIR: a run dir containing stdout.txt (e.g. results/B200/sfu-native/<ts>), or the step
  dir (newest timestamp is used). SASS_MIX.txt: output of sass_mix.py for the same binary and arch (optional).
Columns per GPU: element ops per clock per SM and chip Gops/s (1024 threads/block), single-warp latency (cycles).
FLOP equivalents per GPU:
  time-eq  = FFMA FLOP/s (measured, same run) / op rate: FP32 FLOPs the FMA pipe does in the time of one op.
  work-eq  = FP32 FLOPs (FFMA = 2) of the FMA-only software version at matched accuracy (sw_* counterpart, from SASS),
             plus its measured rate: how many software evaluations replace one hardware op.
  For math-library calls the SASS FLOP content (FP32 / FP64) of the call is shown instead.
"""
import glob, json, os, re, sys

SW = {"ex2.approx.ftz.f32": "sw_ex2_deg6", "ex2.approx.f32": "sw_ex2_deg6", "ex2.approx.ftz.bf16x2": "sw_ex2_deg3",
      "ex2.approx.f16x2": "sw_ex2_deg3", "rcp.approx.ftz.f32(+1)": "sw_rcp_nr3", "rsqrt.approx.ftz.f32": "sw_rsqrt_nr3",
      "sin.approx.ftz.f32": "sw_sin_deg7", "cos.approx.ftz.f32": "sw_sin_deg7"}

def load(d):
    if not os.path.exists(os.path.join(d, "stdout.txt")):
        d = sorted(glob.glob(os.path.join(d, "*/")))[-1]
    rate, lat, acc, ffma, meta = {}, {}, {}, None, {}
    for l in open(os.path.join(d, "stdout.txt")):
        try: r = json.loads(l)
        except ValueError: continue
        t = r.get("test"); meta = r
        if t == "sfu" and r["threads_per_block"] == 1024: rate[r["op"]] = r
        elif t == "sfu_lat": lat[r["op"]] = r["cycles_per_step"]
        elif t == "sfu_acc": acc[r["op"]] = r
        elif t == "ffma": ffma = r["tflops"] * 1e3
    return dict(rate=rate, lat=lat, acc=acc, ffma=ffma, gpu=meta.get("gpu"), sms=meta.get("sms"))

def mix(path):
    m = {}
    if not path: return m
    for l in open(path):
        f = l.split()
        if len(f) >= 8 and f[0] != "op":
            try:
                # columns: op unroll inst/step MUFU/step [kinds] FP32 FP64 other
                nums = [x for x in f[1:] if re.fullmatch(r"-?\d+(\.\d+)?", x)]
                m[f[0]] = dict(inst=float(nums[1]), mufu=float(nums[2]), f32=float(nums[3]), f64=float(nums[4]))
            except (IndexError, ValueError): pass
    return m

MD = "--md" in sys.argv
cols = []
for spec in [a for a in sys.argv[1:] if a != "--md"]:
    lab, rest = spec.split("=", 1); d, _, mp = rest.partition(":")
    cols.append((lab, load(d), mix(mp)))
ops = list(cols[0][1]["rate"])
if MD:
    # Markdown output: first two columns are compared (e.g. B200, B300); an optional third column adds its
    # ops/clk/SM only (e.g. B300 running sm_100 code). FLOP content from the last column's SASS mix as in the text table.
    (la, a, ma), (lb, b, mb) = cols[0], cols[1]
    lc = cols[2][0] if len(cols) > 2 else None
    h = (f"| op | {la} ops/clk/SM | {lb} ops/clk/SM |" + (f" {lc} ops/clk/SM |" if lc else "") +
         f" {la} Gop/s | {lb} Gop/s | {lb}/{la} | latency, cycles {la} / {lb} | time-eq. FLOP {la} / {lb} |"
         f" software FLOP: hw speedup {la} / {lb} | FP32 / FP64 FLOP per call | accuracy (bits) |")
    print(h); print("|" + "---|" * (h.count("|") - 1))
    ncol = h.count("|") - 1; seen = set()
    def group(op):
        if op.startswith("sw_"): return "FMA-only software versions (no SFU)"
        if op.endswith("_f64"): return "FP64 math-library calls"
        if "." in op: return "SFU instructions (PTX approx)"
        return "FP32 math-library calls"
    for op in ops:
        ra, rb = a["rate"].get(op), b["rate"].get(op)
        if not (ra and rb): continue
        g = group(op)
        if g not in seen: seen.add(g); print(f"| **{g}** |" + " |" * (ncol - 1))
        sw = SW.get(op); weq = ""
        if sw and sw in a["rate"] and sw in b["rate"] and sw in mb:
            weq = (f"{mb[sw]['f32']:.0f}: {ra['chip_gops']/a['rate'][sw]['chip_gops']:.1f}x / "
                   f"{rb['chip_gops']/b['rate'][sw]['chip_gops']:.1f}x")
        m0 = mb.get(op)  # FLOP content of the second column's own SASS
        fl = f"{m0['f32']:.1f} / {m0['f64']:.1f}" if m0 else ""
        k = op.replace("(+1)", ""); xa, xb = a["acc"].get(k), b["acc"].get(k)
        acc = "" if not xa else (f"{xa['bits']:.1f}" if not xb or abs(xa['bits'] - xb['bits']) < 0.05
                                 else f"{xa['bits']:.1f} / {xb['bits']:.1f}")
        rc = cols[2][1]["rate"].get(op) if lc else None
        print(f"| `{op}` | {ra['elem_ops_per_cycle_per_sm']:.2f} | {rb['elem_ops_per_cycle_per_sm']:.2f} |" +
              (f" {rc['elem_ops_per_cycle_per_sm']:.2f} |" if lc else "") +
              f" {ra['chip_gops']:.0f} | {rb['chip_gops']:.0f} | {rb['chip_gops']/ra['chip_gops']:.2f} |"
              f" {a['lat'].get(op, float('nan')):.0f} / {b['lat'].get(op, float('nan')):.0f} |"
              f" {a['ffma']/ra['chip_gops']:.1f} / {b['ffma']/rb['chip_gops']:.1f} | {weq} | {fl} | {acc} |")
    for lab, c, _ in cols: print(f"\n{lab}: {c['gpu']}, {c['sms']} SMs, measured FFMA {c['ffma']/1e3:.1f} TFLOP/s.", end="")
    print(); sys.exit(0)
for lab, c, _ in cols: print(f"# {lab}: {c['gpu']}, {c['sms']} SMs, FFMA {c['ffma']:.0f} GFLOP/s")
h = f"{'op':24s}"
for lab, _, _ in cols: h += f" | {lab+' /clk/SM':>13s} {'Gops/s':>8s} {'lat':>5s} {'t-eq':>5s} {'w-eq':>11s}"
h += " | FP32 FLOP  FP64 FLOP (SASS)  | accuracy (bits)"
print(h)
for op in ops:
    s = f"{op:24s}"
    for lab, c, m in cols:
        r = c["rate"].get(op)
        if not r: s += f" | {'-':>13s} {'':8s} {'':5s} {'':5s} {'':11s}"; continue
        teq = c["ffma"] / r["chip_gops"]
        weq = ""
        sw = SW.get(op)
        if sw and sw in c["rate"] and sw in m:
            weq = f"{m[sw]['f32']:.0f}F x{r['chip_gops']/c['rate'][sw]['chip_gops']:.1f}"
        s += f" | {r['elem_ops_per_cycle_per_sm']:13.2f} {r['chip_gops']:8.0f} {c['lat'].get(op, float('nan')):5.0f} {teq:5.1f} {weq:>11s}"
    m0 = cols[-1][2].get(op)
    s += f" | {m0['f32']:6.1f} {m0['f64']:9.1f}" if m0 else " |" + " " * 17
    a = cols[0][1]["acc"].get(op.replace("(+1)", ""))
    s += f"                  | {a['bits']:.1f}" if a else ""
    print(s)
