#!/usr/bin/env python3
"""Summarize results/earlier_revision/gpu_stock_vs_patched.log: median TFLOP/s per kernel, stock vs patched."""
import re, sys, collections, statistics as st
d = collections.defaultdict(list); ck = collections.defaultdict(set)
for l in open(sys.argv[1] if len(sys.argv) > 1 else 'results/earlier_revision/gpu_stock_vs_patched.log'):
    m = re.match(r'(FMA2VS|FMA2|PRB|REG|VAR) (stock|final) r\d (\S+)?', l)
    if not m: continue
    src = {'PRB': 'probe.cl', 'VAR': 'variants*.cl', 'REG': 'regress.cl'}.get(m[1], 'fma2_vs.cl' if m[1] == 'FMA2VS' else 'fma2.cl')
    k = (src, m[3] if m[1] in ('PRB', 'REG', 'VAR') else 'fma2')
    t = re.search(r'med ([\d.]+)', l); c = re.search(r'checksum (\w+)', l)
    if t: d[(k, m[2])].append(float(t[1]))
    if c: ck[k].add(c[1])
rows = []
for k in sorted({k for k, _ in d}):
    s, f = d.get((k, 'stock')), d.get((k, 'final'))
    if s and f: rows.append((100 * (st.median(f) / st.median(s) - 1), k, st.median(s), st.median(f), len(ck[k]) == 1))
rows.sort(key=lambda r: r[0])
for dd, (src, k), a, b, ok in rows:
    print(f'{src:13s} {k:28s} stock {a:6.2f}  patched {b:6.2f}  {dd:+6.1f}%  {"same output" if ok else "OUTPUT DIFFERS"}')
print(f'{len(rows)} kernels: {sum(r[0] > 0.5 for r in rows)} faster by >0.5%, {sum(r[0] < -0.5 for r in rows)} slower by >0.5%, '
      f'{sum(not r[4] for r in rows)} with different output')
