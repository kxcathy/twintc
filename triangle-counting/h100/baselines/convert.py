#!/usr/bin/env python3
"""Convert a GAP .sg (symmetric CSR) into the inputs of the CPU baselines (Python 3.6, stdlib only).

  convert.py gbbs  IN.sg OUT.bin     GBBS binary adjacency graph (read with -s -b): three int64
                                     (n, m, unused), n+1 int64 offsets, m uint32 destinations
  convert.py metis IN.sg OUT.graph   METIS graph for GKTc: header "n m/2", one 1-based row per vertex

.sg layout: 1 byte 'directed' (0), int64 arcs, int64 n, int64 offsets[n+1], int32 columns[arcs].
"""
import struct, sys
from array import array

def read_sg(path):
    with open(path, "rb") as f:
        directed = f.read(1)
        arcs, n = struct.unpack("<qq", f.read(16))
        off = array("q"); off.fromfile(f, n + 1)
        col = array("i"); col.fromfile(f, arcs)
    assert directed == b"\x00" and off[-1] == arcs and sys.byteorder == "little"
    return n, arcs, off, col

def main():
    mode, src, dst = sys.argv[1:4]
    n, arcs, off, col = read_sg(src)
    if mode == "gbbs":
        with open(dst, "wb") as f:
            f.write(struct.pack("<qqq", n, arcs, 0))
            off.tofile(f)
            col.tofile(f)  # int32 and uint32 share the bit pattern for non-negative IDs
    elif mode == "metis":
        with open(dst, "w") as f:
            f.write("%d %d\n" % (n, arcs // 2))
            for u in range(n):
                f.write(" ".join(str(col[i] + 1) for i in range(off[u], off[u + 1])))
                f.write("\n")
    else:
        sys.exit(__doc__)

if __name__ == "__main__":
    main()
