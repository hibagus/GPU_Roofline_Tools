# summ.py LOG [scale] [ref_label]: median TFLOP/s per label over rounds (scale divides runner output), freq check, checksums.
import re, sys, statistics as st, collections
log, scale = sys.argv[1], float(sys.argv[2]) if len(sys.argv) > 2 else 1.0
ref = sys.argv[3] if len(sys.argv) > 3 else None
med, cks, fq, order = collections.defaultdict(list), collections.defaultdict(set), collections.defaultdict(list), []
for l in open(log):
    m = re.match(r"RUN (\S+) r(\d+) (.*)", l)
    if not m: continue
    lab, rest = m.group(1), m.group(3)
    if lab not in order: order.append(lab)
    if rest.startswith("FREQS"):
        f = [int(x) for x in rest.split()[1:]]
        busy = f[2:-1] if len(f) > 4 else f
        fq[lab].append(sum(1 for x in busy if x == 2800) / max(len(busy), 1))
        continue
    t = re.search(r"med ([\d.]+)", rest); c = re.search(r"checksum (\w+)", rest)
    if t: med[lab].append(float(t.group(1)) / scale)
    if c: cks[lab].add(c.group(1))
r0 = st.median(med[ref]) if ref in med else None
for lab in (sorted(order) if "--sort" in sys.argv else order):
    v = med[lab]
    if not v: print(lab, "NO DATA"); continue
    m = st.median(v); d = f"{(m / r0 - 1) * 100:+6.1f}%" if r0 else ""
    print(f"{lab:28s} n={len(v)} med {m:7.2f} min {min(v):7.2f} max {max(v):7.2f} {d}  f2800 {min(fq[lab]):.2f}  ck {','.join(sorted(cks[lab]))[:20]}")
