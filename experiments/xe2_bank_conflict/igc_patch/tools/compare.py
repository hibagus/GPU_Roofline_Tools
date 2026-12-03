#!/usr/bin/env python3
"""compare.py DIR_A DIR_B [--grtcmp FILE] [--thr PCT] [--all]
Summarise two result directories of one build each (A = reference, e.g. stock; B = candidate): the *.log files of
results/master/{opencl,jit}/<build>/ (and the zebins in DIR/zb when present).
Per kernel: median over rounds of the per-process median rate, min-max of those, delta B vs A, and a verdict:
  faster / slower : |delta| > thr (default 0.5%) and the two round ranges do not overlap
  ~               : otherwise
Output check: every process of a kernel must print the same checksum in A and in B ("ok"). The GRT bench prints none;
its rows use the grtck set (GRTCK lines, GRT's kernel source run on one sub-group) when present, else "n/a".
Code change: OpenCL/ILP kernels compare the kernel's .text section in DIR/zb (zebins); GRT configs use --grtcmp
(a per-configuration same/DIFF list, e.g. results/master/jit/grt_changed_B5_C2.txt); SYCL probe kernels show "-".
Frequency: act_freq samples of each process are split into busy stretches (non-zero runs); stretches of >= 0.5 s are
the timed kernels and, apart from their first and last sample (ramps), must read 2800. The per-set share of 2800
samples is printed; a process with more than one and more than 2% other samples marks its kernel "freq!".
With --all every kernel is printed; otherwise only changed-code, non-~ or output-mismatch rows plus the totals."""
import sys, re, os, glob, statistics as st, struct
args = [a for a in sys.argv[1:]]
def opt(name, default=None):
    if name in args: i = args.index(name); v = args[i + 1]; del args[i:i + 2]; return v
    return default
grtcmp = opt('--grtcmp'); thr = float(opt('--thr', '0.5')); show_all = '--all' in args
args = [a for a in args if a != '--all']
A, B = args[0], args[1]

def parse(d):
    runs = {}; grtck = {}; CK[d] = grtck   # key -> list of dict(rate, ck, round, freqs, lib)
    for fn in sorted(glob.glob(os.path.join(d, '*.log'))):
        if os.path.basename(fn) in ('compile.log',): continue
        last = {}
        for l in open(fn, errors='replace'):
            l = l.rstrip('\n')
            if not l or l[0] == '#' or l.startswith('WAIT'): continue
            f = l.split(' ', 4)
            if len(f) < 5: continue
            kind, name, inst, rnd, rest = f
            if kind in ('OCL', 'ILP'):
                key = (kind, name)
                if rest.startswith('FREQS'):
                    if key in last: last[key]['freqs'] = [int(x) for x in rest.split()[1:]]
                    continue
                if rest.startswith('RC '):
                    if key in last: last[key]['rc'] = rest; continue
                m = re.search(r'med ([\d.]+) .*checksum ([0-9a-f]+)', rest)
                if not m: continue
                r = dict(rate=float(m[1]), ck=m[2], round=rnd, freqs=[], lib='')
                runs.setdefault(key, []).append(r); last[key] = r
            elif kind == 'SYCL':
                if rest.startswith('FREQS'):
                    fr = [int(x) for x in rest.split()[1:]]
                    for k in last.get('sycl', []): k['freqs'] = fr
                    continue
                if rest.startswith('LIBIGC'):
                    for k in last.get('sycl', []): k['lib'] = rest.split()[1]
                    continue
                m = re.match(r'(half|float)\s+SG(\d+)\s+ILP(\d+)\s+SS\(FMA1\)\s+([\d.]+)\s+SV\(FMA2\)\s+([\d.]+)\s+VV\(FMA3\)\s+([\d.]+)\s+VS\s+([\d.]+) TF\s+ck (\S+) (\S+) (\S+) (\S+)', rest)
                if not m: continue
                if rest.startswith('warmup'): continue
                if last.get('sycl_round') != rnd: last['sycl'] = []; last['sycl_round'] = rnd
                for j, v in enumerate(('SS', 'SV', 'VV', 'VS')):
                    key = ('SYCL', f'{m[1]}_sg{m[2]}_ilp{m[3]}_{v}')
                    r = dict(rate=float(m[4 + j]), ck=m[8 + j], round=rnd, freqs=[], lib='')
                    runs.setdefault(key, []).append(r); last['sycl'].append(r)
            elif kind == 'GRTCK':
                m = re.match(r'checksum ([0-9a-f]+)', rest)
                if m: grtck.setdefault(name, []).append(m[1])
            elif kind == 'GRT':
                key = ('GRT', name)
                if rest.startswith('FREQS'):
                    if key in last: last[key]['freqs'] = [int(x) for x in rest.split()[1:]]
                    continue
                if rest.startswith('LIBIGC'):
                    if key in last: last[key]['lib'] = rest.split()[1]
                    continue
                if rest.startswith('RC '):
                    if key in last: last[key]['rc'] = rest
                    continue
                c = [x.strip() for x in rest.split(',')]
                if len(c) >= 10 and c[0].isdigit():
                    r = dict(rate=float(c[9]) / 1000.0, ck=None, round=rnd, freqs=[], lib='')
                    runs.setdefault(key, []).append(r); last[key] = r
    return runs

def zsections(path):
    try: b = open(path, 'rb').read()
    except OSError: return {}
    shoff, = struct.unpack_from('<Q', b, 0x28); shentsize, shnum, shstrndx = struct.unpack_from('<HHH', b, 0x3A)
    hdrs = [struct.unpack_from('<IIQQQQIIQQ', b, shoff + i * shentsize) for i in range(shnum)]
    stro = hdrs[shstrndx][4]
    def nm(o): e = b.index(b'\0', stro + o); return b[stro + o:e].decode()
    return {nm(h[0]): b[h[4]:h[4] + h[5]] for h in hdrs}

def code_changed(key):
    kind, name = key
    if kind in ('OCL', 'ILP'):
        s, k = name.split(':', 1)
        za = zsections(os.path.join(A, 'zb', s, f'{s}_bmg.bin')); zb = zsections(os.path.join(B, 'zb', s, f'{s}_bmg.bin'))
        t = '.text.' + k
        if t not in za or t not in zb: return '?'
        return 'DIFF' if za[t] != zb[t] else 'same'
    if kind == 'GRT' and grt:
        m = re.match(r'(ADD|MUL|FMA)(\d)_(\w+?)_sg(\d+)_ilp(\d+)', name)
        if m: return grt.get((f'V_{m[1]}{m[2]}', m[3], int(m[4]), int(m[5])), '?')
    return '-'

CK = {}
grt = {}
if grtcmp:
    for l in open(grtcmp):
        m = re.match(r'(V_\w+)\s+(\w+)\s+sg(\d+)\s+ilp(\d+)\s+(DIFF|same)', l)
        if m: grt[(m[1], m[2], int(m[3]), int(m[4]))] = m[5]

def freq_stats(fr):
    # busy stretches = runs of non-zero samples (0 = GPU idle: JIT, host setup, gaps between launches). Stretches of
    # >= 10 samples (0.5 s) are the timed kernels; their first and last sample are clock ramps and are skipped.
    n = bad = 0; cur = []; vals = []
    for x in fr + [0]:
        if x: cur.append(x); continue
        if len(cur) >= 10:
            inner = cur[1:-1]; n += len(inner); b = [y for y in inner if y != 2800]; bad += len(b); vals += b
        cur = []
    return n, bad, vals
def freq_bad(fr):
    n, bad, vals = freq_stats(fr)
    return vals if n and bad > 1 and bad / n > 0.02 else []
FS = {}
ra, rb = parse(A), parse(B)
keys = sorted(set(ra) | set(rb), key=lambda k: (['OCL', 'ILP', 'SYCL', 'GRT'].index(k[0]), k[1]))
tot = dict(n=0, faster=0, slower=0, same=0, ckbad=0, changed=0, freqbad=0)
lines, freqnotes, slower, faster = [], [], [], []
hdr = f'{"set":4s} {"kernel":44s} {"code":5s} {"n":>5s} {"A med":>9s} {"B med":>9s} {"delta":>7s}  {"A range":>17s}  {"B range":>17s}  {"out":4s} verdict'
for k in keys:
    a, b = ra.get(k, []), rb.get(k, [])
    if not a or not b:
        lines.append((True, f'{k[0]:4s} {k[1]:44s} missing in {"A" if not a else "B"}')); continue
    ma, mb = st.median(x['rate'] for x in a), st.median(x['rate'] for x in b)
    la, ha = min(x['rate'] for x in a), max(x['rate'] for x in a)
    lb, hb = min(x['rate'] for x in b), max(x['rate'] for x in b)
    d = (mb - ma) / ma * 100 if ma else 0.0
    cks = {x['ck'] for x in a + b}
    if k[0] == 'GRT' and (k[1] in CK.get(A, {}) or k[1] in CK.get(B, {})):
        ca, cb = CK.get(A, {}).get(k[1], []), CK.get(B, {}).get(k[1], [])
        cks = set(ca + cb) if ca and cb else {'missing'} | set(ca + cb)
    out = 'n/a' if cks == {None} else ('ok' if len(cks) == 1 else 'DIFF')
    overlap = not (hb < la or lb > ha)
    v = '~' if abs(d) <= thr or overlap else ('faster' if d > 0 else 'slower')
    cc = code_changed(k)
    fb = [(x['round'], freq_bad(x['freqs'])) for x in a + b if freq_bad(x['freqs'])]
    rcs = [x.get('rc') for x in a + b if x.get('rc')]
    tot['n'] += 1; tot[v if v != '~' else 'same'] += 1; tot['ckbad'] += out == 'DIFF'; tot['changed'] += cc == 'DIFF'
    for x in a + b:
        n_, b_, _ = freq_stats(x['freqs']); t = FS.setdefault(k[0], [0, 0]); t[0] += n_; t[1] += b_
    if fb: tot['freqbad'] += 1; freqnotes.append(f'  {k[0]} {k[1]}: ' + ' '.join(f'{r}:{s[:6]}' for r, s in fb[:4]))
    if v == 'slower': slower.append((d, k))
    if v == 'faster': faster.append((d, k))
    show = show_all or cc == 'DIFF' or v != '~' or out == 'DIFF' or rcs
    lines.append((show, f'{k[0]:4s} {k[1]:44s} {cc:5s} {len(a):>2d}/{len(b):<2d} {ma:9.3f} {mb:9.3f} {d:+6.2f}%  {la:8.3f}-{ha:8.3f}  {lb:8.3f}-{hb:8.3f}  {out:4s} {v}'
                  + (' freq!' if fb else '') + (' ' + ','.join(rcs) if rcs else '')))
libs = {}
for d, rr in (('A', ra), ('B', rb)):
    for k, v in rr.items():
        for x in v:
            if x['lib']: libs.setdefault(d, set()).add(x['lib'])
print(f'# compare.py A={A} B={B} (rates in TFLOP/s; ILP ilp1k is 32x the real rate; delta = B vs A; thr {thr}%)')
for d in ('A', 'B'): print(f'# libigc mapped by JIT processes in {d}: {sorted(libs.get(d, []))}')
print(hdr)
for s, l in lines:
    if s: print(l)
print(f'\n# {tot["n"]} kernels/configs: {tot["faster"]} faster, {tot["slower"]} slower (>{thr}% and non-overlapping ranges), '
      f'{tot["same"]} ~; {tot["changed"]} with changed code (OpenCL/ILP/GRT); output mismatches: {tot["ckbad"]}; '
      f'kernels with >2% off-2800 samples in a process: {tot["freqbad"]}')
for nm, lst in (('slower', sorted(slower)), ('faster', sorted(faster, reverse=True))):
    if lst: print(f'# {nm}: ' + ', '.join(f'{k[0]}:{k[1]} {d:+.2f}%' for d, k in lst))
per = {}
for k in keys:
    if k in ra and k in rb: per.setdefault(k[0], []).append(k)
print('# per set: ' + ', '.join(f'{s} {len(v)}' for s, v in per.items()))
print('# act_freq in timed busy stretches: ' + ', '.join(f'{s} {v[0] - v[1]}/{v[0]} samples at 2800 ({(v[0] - v[1]) / max(v[0], 1) * 100:.2f}%)' for s, v in FS.items()))
if freqnotes: print('# act_freq off 2800 inside the busy span (round:samples):'); print('\n'.join(freqnotes[:60]))
