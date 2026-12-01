#!/bin/bash
# End-to-end register-swap reproducer. Env: IGA (path to iga64), DEVICE (Level Zero device index, default 0),
# ITERS (default 1048576), REBUILD=1 to recompile fma2.cl with the local ocloc instead of using bin/fma2_bmg.bin.
set -euo pipefail
cd "$(dirname "$0")"
IGA=${IGA:?set IGA=/path/to/iga64}; DEV=${DEVICE:-0}; ITERS=${ITERS:-1048576}
W=work; mkdir -p $W
if [ "${REBUILD:-0}" = 1 ]; then ocloc compile -file fma2.cl -device bmg-g31 -options "-cl-std=CL2.0" -output $W/fma2 >/dev/null; BIN=$W/fma2_bmg.bin; else BIN=bin/fma2_bmg.bin; fi
python3 zebin.py get $BIN .text.fma2 $W/orig.text
$IGA -d -p=xe2 $W/orig.text -o $W/orig.asm
$IGA -a -p=xe2 $W/orig.asm -o $W/re.text && cmp $W/orig.text $W/re.text && echo "IGA round trip: byte-identical"
python3 regs.py $W/orig.asm | tail -1
cp $W/orig.asm $W/v0.asm
python3 rename.py $W/orig.asm $W/v1.asm 50:49    # src0 into the odd bank of src2 (r3.4)
python3 rename.py $W/orig.asm $W/v2.asm 50:52    # control: stays in the even bank
for v in v0 v1 v2; do
  python3 all3.py $W/$v.asm
  $IGA -a -p=xe2 $W/$v.asm -o $W/$v.text
  python3 zebin.py put $BIN .text.fma2 $W/$v.text $W/fma2_$v.bin
done
g++ -O2 -o $W/runbin runbin.cpp -lze_loader
for round in 1 2; do for v in v0 v1 v2; do $W/runbin $W/fma2_$v.bin $DEV $ITERS 3; done; done
