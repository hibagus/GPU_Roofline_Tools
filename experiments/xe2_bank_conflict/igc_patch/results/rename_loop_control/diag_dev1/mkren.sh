#!/bin/bash
# mkren.sh ZEBIN KERNEL OUT.bin OLD:NEW... : IGA-rename GRFs of one kernel in a zebin (whole kernel, simultaneous mapping),
# reassemble with iga64 (xe2) and write a copy of the zebin with only that kernel .text section replaced.
set -eu; Z=$1; K=$2; O=$3; shift 3; T=$(dirname "$0")/../../../..; IGA=${IGA:-iga64}; w=${O%.bin}
python3 $T/zebin.py get $Z .text.$K $w.orig.text; $IGA -d -p=xe2 $w.orig.text -o $w.orig.asm
python3 $T/rename.py $w.orig.asm $w.asm "$@"; $IGA -a -p=xe2 $w.asm -o $w.text
python3 $T/zebin.py put $Z .text.$K $w.text $O
echo "$O: $K $* ($(stat -c %s $w.text) bytes, orig $(stat -c %s $w.orig.text))"
