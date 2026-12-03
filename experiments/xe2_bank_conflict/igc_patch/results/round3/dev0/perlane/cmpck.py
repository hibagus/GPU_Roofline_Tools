#!/usr/bin/env python3
"""cmpck.py CHANGEDLIST REF INST... : compare ck/<INST>.txt result lines against ck/<REF>.txt.
Per (set, kernel, mode, iters): checksum must be equal. Reports mismatches, missing rows, nonzero rc, and coverage of the
kernels listed in CHANGEDLIST (lines "set kernel ..."), plus the minimum number of distinct output values per kernel."""
import sys, collections
def load(fn):
    rows, rcs = {}, {}
    for l in open(fn):
        f = l.split()
        if len(f) >= 2 and f[1].startswith('rc='): rcs[f[0]] = f[1]; continue
        if len(f) < 10 or f[1] != 'CK2': continue
        s, _, k, mode, it, _, ck, _, dist, _, chg = f[:11]
        rows[(s, k, mode, int(it))] = (ck, int(dist), int(chg))
    return rows, rcs
chl = [tuple(l.split()[:2]) for l in open(sys.argv[1]) if l.strip() and not l.startswith('#')]
ref = sys.argv[2]; R, rr = load(f'ck/{ref}.txt')
print(f'# reference {ref}: {len(R)} result rows, {len({(s, k) for s, k, _, _ in R})} kernels, rc {sorted(set(rr.values()))}')
for inst in sys.argv[3:]:
    X, xr = load(f'ck/{inst}.txt'); bad = [k for k in R if k in X and X[k][0] != R[k][0]]; miss = [k for k in R if k not in X]
    ch = set(chl); chrows = [k for k in X if (k[0], k[1]) in ch]
    chk = {(k[0], k[1]) for k in chrows}
    mind = collections.defaultdict(lambda: 10**9)
    for k in chrows:
        if k[2] == 'conv': mind[(k[0], k[1])] = min(mind[(k[0], k[1])], X[k][1])
    zero = [k for k in chrows if X[k][2] == 0]
    print(f'{inst} vs {ref}: {len(X)} rows, rc {sorted(set(xr.values()))}, checksum mismatches {len(bad)}, missing {len(miss)}; '
          f'changed-code kernels covered {len(chk)}/{len(ch)} ({len(chrows)} rows); rows with output unchanged from start {len(zero)}')
    for k in bad[:40]: print('  MISMATCH', *k, R[k], X[k])
    for k in miss[:10]: print('  MISSING', *k)
    lo = sorted(mind.items(), key=lambda x: x[1])[:6]
    print('  fewest distinct output values (conv mode, over 65536 lanes): ' + ', '.join(f'{s}:{k} {v}' for (s, k), v in lo))
