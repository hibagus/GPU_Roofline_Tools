#!/usr/bin/env python3
"""ren_summary.py LOG [BASE_LABEL] : per label median / min / max of the per-process median rate over rounds, checksum set,
act_freq check (inside busy stretches, ramps excluded, as compare.py), delta vs BASE_LABEL (default: first label).
BASE_LABEL "-": each label is compared with "<prefix>_B5" of its own kernel (prefix = the label up to the first "_"),
so that no delta is computed across different kernels or units; labels without such a base get no delta."""
import sys, re, statistics as st
runs, order, last = {}, [], None
for l in open(sys.argv[1], errors='replace'):
    m = re.match(r'REN (\S+) r(\d+) (.*)', l.rstrip())
    if not m: continue
    lab, rest = m[1], m[3]
    if rest.startswith('FREQS'):
        if last is not None:
            fr = [int(x) for x in rest.split()[1:]]; bad, cur = [], []
            for x in fr + [0]:
                if x: cur.append(x); continue
                if len(cur) > 2: bad += [y for y in cur[1:-1] if y != 2800]
                cur = []
            last['bad'] = bad
        continue
    mm = re.search(r'med ([\d.]+) .*checksum ([0-9a-f]+)', rest)
    if not mm: continue
    if lab not in runs: runs[lab] = []; order.append(lab)
    last = dict(rate=float(mm[1]), ck=mm[2], bad=[]); runs[lab].append(last)
base = sys.argv[2] if len(sys.argv) > 2 else order[0]
med = {lab: st.median(x['rate'] for x in runs[lab]) for lab in order}
def base_of(lab):
    if base != '-': return base
    b = lab.split('_')[0] + '_B5'
    return b if b in runs else None
print(f'{"label":14s} {"n":>2s} {"median":>9s} {"min":>9s} {"max":>9s} {"vs " + ("<kernel>_B5" if base == "-" else base):>9s}  checksum(s)  freq')
for lab in order:
    v = runs[lab]; m = med[lab]; b = base_of(lab)
    d = f'{(m - med[b]) / med[b] * 100:+8.2f}%' if b else f'{"-":>9s}'
    bad = sum(1 for x in v if x['bad'])
    print(f'{lab:14s} {len(v):2d} {m:9.3f} {min(x["rate"] for x in v):9.3f} {max(x["rate"] for x in v):9.3f} {d}  '
          f'{",".join(sorted({x["ck"] for x in v}))[:40]}  {"ok" if not bad else f"{bad} procs off-2800"}')
