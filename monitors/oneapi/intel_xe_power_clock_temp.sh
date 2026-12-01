#!/bin/bash
# Sample every Intel Xe GPU (xe driver sysfs) once per INTERVAL seconds (default 1) until killed.
# Per card: board power and package power (W, from the hwmon energy counters), GT0 (compute) actual frequency (MHz),
# the two hwmon temperatures (C) and the GT0 throttle status. Output: CSV on stdout.
INTERVAL=${INTERVAL:-1}
cards=()
for c in /sys/class/drm/card*; do
    [ "$(cat $c/device/vendor 2>/dev/null)" = "0x8086" ] && [ -d $c/device/tile0/gt0 ] && cards+=("$c")
done
hw() { ls -d $1/device/hwmon/hwmon* 2>/dev/null | head -1; }
declare -A e1 e2
hdr="epoch_s"
for c in "${cards[@]}"; do
    b=$(basename $(readlink -f $c/device)); h=$(hw $c)
    hdr+=",${b}_card_W,${b}_pkg_W,${b}_gt0_MHz,${b}_temp2_C,${b}_temp3_C,${b}_throttle"
    e1[$c]=$(cat $h/energy1_input); e2[$c]=$(cat $h/energy2_input)
done
echo "$hdr"
t0=$(date +%s.%N)
while sleep "$INTERVAL"; do
    t1=$(date +%s.%N); dt=$(echo "$t1 - $t0" | bc -l); t0=$t1
    line=$(printf "%.3f" "$t1")
    for c in "${cards[@]}"; do
        h=$(hw $c)
        n1=$(cat $h/energy1_input); n2=$(cat $h/energy2_input)
        p1=$(echo "($n1 - ${e1[$c]}) / $dt / 1000000" | bc -l); p2=$(echo "($n2 - ${e2[$c]}) / $dt / 1000000" | bc -l)
        e1[$c]=$n1; e2[$c]=$n2
        f=$(cat $c/device/tile0/gt0/freq0/act_freq)
        thr=$(cat $c/device/tile0/gt0/freq0/throttle/status 2>/dev/null || echo NA)
        line+=$(printf ",%.1f,%.1f,%s,%s,%s,%s" "$p1" "$p2" "$f" \
                $(( $(cat $h/temp2_input) / 1000 )) $(( $(cat $h/temp3_input) / 1000 )) "$thr")
    done
    echo "$line"
done
