#!/usr/bin/env python3
"""Accuracy-vs-speed table for the pilot emulation steps (emu, emufull, solver) from one or more result roots.

Each ROOT is a pilot results dir for one GPU config (e.g. results/B200);
label it with LABEL=ROOT. Reads ROOT/<step>/<timestamp>/stdout.txt (JSON lines from gemm_bench / solver_bench) and
prints, per (case, n, dist/phi, mantissa mode): TFLOP/s, max and median relative error, max scaled error for every
label side by side. Uses the newest timestamp dir per step.
Usage: emu_sweep.py LABEL=ROOT [LABEL=ROOT ...] [--n 8192] [--gemm-only|--solver-only]
"""
import argparse, glob, json, os
from collections import defaultdict

ap = argparse.ArgumentParser()
ap.add_argument("roots", nargs="+")
ap.add_argument("--n", type=int, default=None, help="only this size (GEMM)")
g = ap.add_mutually_exclusive_group()
g.add_argument("--gemm-only", action="store_true"); g.add_argument("--solver-only", action="store_true")
a = ap.parse_args()

def rows(root):
    for step in sorted(os.listdir(root)):
        if not (step.startswith("emu") or step.startswith("solver")): continue
        ts = sorted(glob.glob(os.path.join(root, step, "*/stdout.txt")))
        if not ts: continue
        for line in open(ts[-1]):
            try: r = json.loads(line)
            except ValueError: continue
            if "case" in r: r["_step"] = step; yield r

def mode(r):
    if not r["case"].endswith("-emu") and r.get("mode") != "emu": return "native"
    if r.get("mantissa") == "fixed": return f"fix{r.get('max_bits')}"
    return "dyn"

labels, gem, sol = [], defaultdict(dict), defaultdict(dict)
for spec in a.roots:
    lab, root = spec.split("=", 1); labels.append(lab)
    for r in rows(root):
        if r.get("tool") == "solver_bench":
            sol[(r["case"], r["n"], r["kappa"], mode(r))][lab] = r
        else:
            full = r["_step"].startswith("emufull")
            dist = f"{r['dist']}{r['phi']:g}" if r["dist"] == "phi" else r["dist"]
            gem[(r["case"].replace("-emu", ""), r["m"], dist, mode(r), "full" if full else "sampled")][lab] = r

def order(m):
    return (0, 0) if m == "native" else (1, 0) if m == "dyn" else (2, int(m[3:]))

if not a.solver_only:
    hdr = f"{'case':6s} {'n':>5s} {'dist':8s} {'mode':7s} {'check':7s}"
    for lab in labels: hdr += f" | {lab+' TF':>10s} {'maxrel':>8s} {'medrel':>8s} {'maxscl':>8s} {'bits':>4s}"
    print(hdr)
    for k in sorted(gem, key=lambda k: (k[0], k[1], k[2], order(k[3]), k[4])):
        if a.n and k[1] != a.n: continue
        s = f"{k[0]:6s} {k[1]:5d} {k[2]:8s} {k[3]:7s} {k[4]:7s}"
        for lab in labels:
            r = gem[k].get(lab)
            if r is None or not r.get("supported", True): s += f" | {'-':>10s} {'':8s} {'':8s} {'':8s} {'':4s}"; continue
            s += (f" | {r['tflops']:10.2f} {r.get('max_rel_err', float('nan')):8.1e} {r.get('median_rel_err', float('nan')):8.1e}"
                  f" {r.get('max_scaled_err', float('nan')):8.1e} {str(r.get('mantissa_bits_reported', '')):>4s}")
        print(s)

if not a.gemm_only:
    print()
    hdr = f"{'solver':6s} {'n':>5s} {'kappa':>7s} {'mode':7s}"
    for lab in labels: hdr += f" | {lab+' TF':>10s} {'bwd err':>8s} {'fwd err':>8s}"
    print(hdr)
    for k in sorted(sol, key=lambda k: (k[0], k[1], k[2], order(k[3]))):
        s = f"{k[0]:6s} {k[1]:5d} {k[2]:7.0e} {k[3]:7s}"
        for lab in labels:
            r = sol[k].get(lab)
            if r is None: s += f" | {'-':>10s} {'':8s} {'':8s}"; continue
            s += f" | {r.get('tflops', float('nan')):10.2f} {r.get('backward_err', float('nan')):8.1e} {r.get('forward_err', float('nan')):8.1e}"
        print(s)
