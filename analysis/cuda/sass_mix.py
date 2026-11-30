#!/usr/bin/env python3
"""Static instruction mix per chain step of the micro `sfu` kernels (k_sfu<OP>), from `cuobjdump -sass` output.

For each k_sfu<OP> function it finds the hot loop (the backward branch whose body holds the most instructions),
counts instructions by class, and divides by the steps per loop body (CH chains x unroll; unroll is read from the
loop-counter decrement). FLOPs: FFMA/FFMA2 = 2/4, FMUL/FADD = 1 (x2 for the packed *2 forms), HFMA2 = 4, HMUL2/HADD2 = 2,
DFMA = 2, DMUL/DADD = 1. MUFU counted per sub-op. Everything else (integer, logic, select, convert, compare, min/max,
branch) is "other". This is the fast-path mix inside the loop; out-of-line slow paths (e.g. huge sin arguments) are
not counted.
Usage: sass_mix.py SASS.txt [--ch 8]
"""
import argparse, re, sys
from collections import Counter, defaultdict

NAMES = {0: "ex2.approx.ftz.f32", 1: "ex2.approx.f32", 2: "ex2.approx.f16x2", 3: "ex2.approx.ftz.bf16x2", 4: "lg2.approx.ftz.f32",
         5: "sin.approx.ftz.f32", 6: "cos.approx.ftz.f32", 7: "rsqrt.approx.ftz.f32", 8: "rcp.approx.ftz.f32(+1)", 9: "sqrt.approx.ftz.f32",
         10: "tanh.approx.f32", 11: "rcp.approx.ftz.f64", 12: "rsqrt.approx.ftz.f64", 20: "expf", 21: "__expf", 22: "sinf", 23: "__sinf",
         24: "logf", 25: "fdiv_f32", 26: "exp_f64", 27: "sin_f64", 28: "log_f64", 29: "sqrt_f64", 30: "ddiv_f64", 31: "rsqrt_f64",
         40: "sw_ex2_deg6", 41: "sw_ex2_deg3", 42: "sw_rcp_nr3", 43: "sw_rsqrt_nr3", 44: "sw_sin_deg7"}
FP32 = {"FFMA": 2, "FMUL": 1, "FADD": 1, "FFMA2": 4, "FMUL2": 2, "FADD2": 2, "HFMA2": 4, "HMUL2": 2, "HADD2": 2}
FP64 = {"DFMA": 2, "DMUL": 1, "DADD": 1}

ap = argparse.ArgumentParser(); ap.add_argument("sass"); ap.add_argument("--ch", type=int, default=8); a = ap.parse_args()

funcs, cur = {}, None
for line in open(a.sass):
    m = re.search(r"Function : (\S+)", line)
    if m:
        k = re.match(r"_Z5k_sfuILi(\d+)EE", m.group(1)); cur = int(k.group(1)) if k else None
        if cur is not None: funcs[cur] = []
        continue
    if cur is None: continue
    m = re.match(r"\s+/\*([0-9a-f]{4,})\*/\s+(.*?)\s*;", line)
    if m: funcs[cur].append((int(m.group(1), 16), m.group(2)))

def opcode(ins):
    ins = re.sub(r"^@!?U?P\w+\s+", "", ins)
    return ins.split()[0] if ins else ""

print(f"{'op':22s} {'unroll':>6s} {'inst/step':>9s} {'MUFU/step':>9s} {'MUFU kinds':22s} {'FP32 FLOP':>9s} {'FP64 FLOP':>9s} {'other':>6s}  top other")
for op in sorted(funcs):
    ins = funcs[op]; addr = {ad: i for i, (ad, _) in enumerate(ins)}
    best = None
    for i, (ad, t) in enumerate(ins):
        m = re.match(r"(?:@!?U?P\w+\s+)?BRA\S*\s+(?:!?U?P\w+\s*,\s*)?0x([0-9a-f]+)", t)
        tgt = int(m.group(1), 16) if m else None
        if tgt is not None and tgt < ad and tgt in addr:
            body = ins[addr[tgt]:i + 1]
            if best is None or len(body) > len(best): best = body
    if not best: print(f"{NAMES.get(op, op):22s} no loop found"); continue
    unroll = 1
    for _, t in best:
        m = re.search(r"(?:UIADD3|IADD3)\S*\s+.*,\s*-0x([0-9a-f]+)\s*,", t)
        if m and int(m.group(1), 16) in (1, 2, 4): unroll = int(m.group(1), 16); break
    steps = a.ch * unroll
    c, mufu, other = Counter(), Counter(), Counter()
    f32 = f64 = 0
    for _, t in best:
        o = opcode(t); base = o.split(".")[0]
        if base == "MUFU": mufu[o[5:]] += 1
        elif base in FP32: f32 += FP32[base]
        elif base in FP64: f64 += FP64[base]
        else: other[base] += 1
    # loop control on the uniform datapath is not per-step work
    ctrl = sum(v for k, v in other.items() if k.startswith("U")) + other.get("BRA", 0)
    oth = sum(other.values()) - ctrl
    n_inst = len(best) - ctrl
    top = ",".join(f"{k}:{v/steps:.2g}" for k, v in other.most_common(6) if not k.startswith("U") and k != "BRA")
    kinds = ",".join(f"{k}:{v/steps:.2g}" for k, v in mufu.items())
    print(f"{NAMES.get(op, op):22s} {unroll:6d} {n_inst/steps:9.2f} {sum(mufu.values())/steps:9.2f} {kinds:22s} {f32/steps:9.2f} {f64/steps:9.2f} {oth/steps:6.2f}  {top}")
