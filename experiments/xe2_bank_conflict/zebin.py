# Minimal ELF64 section extract / same-size replace for Intel zebin files.
import struct, sys
def sections(b):
    shoff, = struct.unpack_from("<Q", b, 0x28); shentsize, shnum, shstrndx = struct.unpack_from("<HHH", b, 0x3A)
    hdrs = [struct.unpack_from("<IIQQQQIIQQ", b, shoff + i * shentsize) for i in range(shnum)]
    stro = hdrs[shstrndx][4]
    def name(o): e = b.index(b"\0", stro + o); return b[stro + o:e].decode()
    return {name(h[0]): (h[4], h[5]) for h in hdrs}
if __name__ == "__main__":
    cmd, f = sys.argv[1], sys.argv[2]
    b = bytearray(open(f, "rb").read())
    s = sections(b)
    if cmd == "list": [print(k, hex(v[0]), v[1]) for k, v in s.items()]
    elif cmd == "get": off, sz = s[sys.argv[3]]; open(sys.argv[4], "wb").write(b[off:off + sz])
    elif cmd == "put":  # put SECTION NEWBYTES OUT : same size required (shorter is padded with the tail of the original)
        off, sz = s[sys.argv[3]]; nb = open(sys.argv[4], "rb").read()
        if len(nb) > sz: sys.exit(f"new section {len(nb)} > {sz}")
        if len(nb) < sz: print(f"note: new {len(nb)} < {sz}; padding with zeros"); nb = nb + b"\0" * (sz - len(nb))
        b[off:off + sz] = nb; open(sys.argv[5], "wb").write(b)
