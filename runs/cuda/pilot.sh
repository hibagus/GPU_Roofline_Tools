#!/usr/bin/env bash
# Measurement steps (each <= ~30 min). Every benchmark process runs through run_step.sh (lock, power guard,
# telemetry, manifest). Results land in RESULTS_ROOT/CONFIG/<run name>/<UTC timestamp>/.
#
# Usage: pilot.sh STEP --gpu IDX --config CFG --root RESULTS_ROOT --bin BUILD_DIR [--lock FILE] [--expect-power W]
# Steps:
#   e0       platform probe (read-only) + dd self-test
#   smoke    seconds-long sanity run of every tool (catches crashes before the long steps)
#   micro    FP64/FP32/tensor pipes, latency, lane count, SM scaling, threads-per-block, memory sweep
#   lanes    FP64/FP32 execution-units-per-SM count (issued-instructions-per-cycle, clock-independent), latency vs
#            active lanes, isolated-op latency and recovery after a result (lat1)
#   gemm     per-precision GEMM throughput, sizes 4096/8192/16384, one case family per process
#   emu      DGEMM/ZGEMM native vs emulated: input range (uniform, phi 0.5/1/2/4) x mantissa settings, sampled accuracy
#   emufull  full-matrix accuracy at n=4096 (every entry checked), native vs emulated, phi 1 and 4
#   solver   cuSOLVER LU/Cholesky/syevd, native vs emulated, kappa 1e2/1e8/1e14
#   fp64x    FP64 instruction survey and lanes/lat1, with native code and with B200 (sm_100) code (~4 min)
#   burst    single-SM FP64 burst-length sweep (1-8 warps), native and B200 (sm_100) code, plus tpb (~3 min)
#   mmacheck DMMA correctness (exact integers, random-input hash), native and B200 code (<1 min)
#   apps1    tier-1 HPC apps: CloverLeaf, TeaLeaf, XSBench, RSBench (native arch build)
#   ncu-fp64 Nsight Compute per-kernel FP64-pipe counts (LAMMPS single/double, GROMACS STMV)
#   nsys-lammps per-kernel GPU times (Nsight Systems) LAMMPS LJ/rhodo single+double (~3 min)
#   sfu      SFU/MUFU and math-library function rates, latency, accuracy; software (FMA-only) equivalents (~4 min)
#   cvtrate  sustained FP64 conversion / min / compare rate per SM (~1 min)
#   lammps   LAMMPS KOKKOS LJ/EAM/rhodo in double, mixed, single precision (native arch build)
#   gromacs  GROMACS GPU-resident benchMEM, benchRIB, STMV (~4 min)
#   gromacs2 GROMACS NUMA-bound + pinned, fixed steps with -resetstep (host-fair)
#   quda     QUDA clover BiCGStab + staggered CG, 32^4, double vs double-single vs double-half
#   appslong XSBench/RSBench large/event lengthened to seconds on B200 (x50 / x10 lookups), 3 reps (~6 min B300)
#   hpl      NVIDIA HPL (HPC-Benchmarks 26.02.04 tarball, 1 GPU): native vs Ozaki-I vs Ozaki-II emulation, moduli sweep
#   qudalong QUDA as in quda but 48^4 and 4 sources per run, host verify on the timed run only (~5 min B300 (u))
#   rtx      ~30 min reference-GPU step (lanes, latmask, pipes, memory, GEMM, emulation) for an RTX PRO 6000 (sm_120)
set -euo pipefail
step=${1:?step}; shift
gpu= cfg= root= bin= lock= expect=
while [[ $# -gt 0 ]]; do case $1 in
  --gpu) gpu=$2; shift 2;; --config) cfg=$2; shift 2;; --root) root=$2; shift 2;; --bin) bin=$2; shift 2;;
  --lock) lock=$2; shift 2;; --expect-power) expect=$2; shift 2;; *) echo "unknown arg $1" >&2; exit 1;; esac; done
[[ -n $gpu && -n $cfg && -n $root && -n $bin ]] || { echo "need --gpu --config --root --bin" >&2; exit 1; }
here=$(cd "$(dirname "$0")" && pwd)
rs() { local name=$1; shift; "$here/run_step.sh" --name "$name" --gpu "$gpu" --config "$cfg" --out "$root" \
        ${lock:+--lock "$lock"} ${expect:+--expect-power "$expect"} -- "$@" || echo "STEP $name exited $?"; }

case $step in
  e0)
    mkdir -p "$root/$cfg/e0"; "$here/e0_probe.sh" "$root/$cfg/e0/$(date -u +%Y%m%dT%H%M%SZ)"
    [[ -x $bin/test_dd ]] && "$bin/test_dd" ;;
  smoke)
    rs smoke-micro "$bin/micro" --tests dfma,dmma,imma,lat,lanes --reps 2 --rep-ms 50 --warmup-s 0.2
    rs smoke-micro-mem "$bin/micro" --tests mem --reps 2 --mem-max-mb 256
    rs smoke-gemm-fp64 "$bin/gemm_bench" --cases dgemm,dgemm-emu,zgemm,zgemm-emu --sizes 1024 --reps 2 --warmup-s 0.2 --target-ms 50 --samples 16
    rs smoke-gemm-lt "$bin/gemm_bench" --cases sgemm,tf32,bf16,fp16,fp8,nvfp4,int8 --sizes 2048 --reps 2 --warmup-s 0.2 --target-ms 50
    rs smoke-solver "$bin/solver_bench" --cases getrf,potrf,syevd --sizes 1024 --reps 1 --mode native
    rs smoke-solver-emu "$bin/solver_bench" --cases getrf,potrf --sizes 1024 --reps 1 --mode emu ;;
  micro)
    rs micro-pipes "$bin/micro" --tests dfma,dadd,dmul,ffma,dmma,imma,lat
    rs micro-lanes "$bin/micro" --tests lanes,latmask,lat1,survey
    rs micro-scale "$bin/micro" --tests scale
    rs micro-tpb   "$bin/micro" --tests tpb
    rs micro-mem   "$bin/micro" --tests mem --mem-max-mb 16384 ;;
  lanes)
    rs micro-lanes "$bin/micro" --tests lanes,latmask,lat1,survey ;;
  gemm)
    for c in dgemm zgemm sgemm sgemm-pedantic tf32 bf16 fp16 fp8 nvfp4 int8; do
      rs "gemm-$c" "$bin/gemm_bench" --cases "$c" --sizes 4096,8192,16384
    done ;;
  emu)
    for d in "uniform 0" "phi 0.5" "phi 1" "phi 2" "phi 4"; do
      set -- $d; dist=$1; phi=$2
      # EMU_SKIP_NATIVE=1: native DGEMM/ZGEMM do not depend on the CUDA version (bit-identical, same speed); skip on reruns
      [[ ${EMU_SKIP_NATIVE:-0} == 1 ]] || rs "emu-native-$dist$phi" "$bin/gemm_bench" --cases dgemm,zgemm --sizes 8192,16384 --dist "$dist" --phi "$phi"
      rs "emu-dyn-$dist$phi" "$bin/gemm_bench" --cases dgemm-emu,zgemm-emu --sizes 8192,16384 --dist "$dist" --phi "$phi" --mantissa dynamic
      for bits in 32 40 48 56 64 72; do
        rs "emu-fix$bits-$dist$phi" "$bin/gemm_bench" --cases dgemm-emu --sizes 8192,16384 --dist "$dist" --phi "$phi" --mantissa fixed --max-bits "$bits"
      done
    done ;;
  emufull)
    for phi in 1 4; do
      rs "emufull-native-phi$phi" "$bin/gemm_bench" --cases dgemm --sizes 4096 --dist phi --phi "$phi" --samples 0
      rs "emufull-dyn-phi$phi" "$bin/gemm_bench" --cases dgemm-emu --sizes 4096 --dist phi --phi "$phi" --samples 0
      rs "emufull-fix48-phi$phi" "$bin/gemm_bench" --cases dgemm-emu --sizes 4096 --dist phi --phi "$phi" --samples 0 --mantissa fixed --max-bits 48
    done ;;
  solver)
    for mode in native emu; do
      rs "solver-$mode" "$bin/solver_bench" --cases getrf,potrf --sizes 8192,16384 --kappas 1e2,1e8,1e14 --mode "$mode"
      rs "solver-eig-$mode" "$bin/solver_bench" --cases syevd --sizes 8192 --kappas 1e2,1e14 --mode "$mode" --reps 2
    done ;;
  fp64x)
    # FP64 instruction survey + lane count + isolated latency, with B300's own code and with B200 (sm_100) code
    rs fp64x-native "$bin/micro" --tests survey,lat1,lanes
    rs fp64x-sm100code "$bin/micro_sm100" --tests survey,lat1,lanes ;;
  apps1)
    # Tier-1 HPC apps (build with apps/build_tier1.sh; APPS_ROOT, default ~/gpu-apps), native arch
    # for this GPU. CloverLeaf bm256_short (15360^2, 87 steps), TeaLeaf bm_5 (4000^2 CG, checked against tea.problems),
    # XSBench and RSBench large/event (verification hash). ~10 min on B200 (u).
    apps=${APPS_ROOT:-$HOME/gpu-apps}
    cc=$(nvidia-smi -i "$gpu" --query-gpu=compute_cap --format=csv,noheader | tr -d ' .')
    ab=$apps/build/sm_$cc; [[ -d $ab ]] || { echo "no app build for sm_$cc in $apps/build" >&2; exit 1; }
    rs app-cloverleaf-bm256s "$ab/cloverleaf" --file "$apps/src/cloverleaf/InputDecks/clover_bm256_short.in"
    rs app-tealeaf-bm5-cg "$ab/tealeaf" --file "$apps/src/tealeaf/Benchmarks/tea_bm_5.in" --problems "$apps/src/tealeaf/tea.problems"
    rs app-xsbench-large-event "$ab/XSBench" -m event -s large
    rs app-rsbench-large-event "$ab/RSBench" -m event -s large ;;
  lammps)
    # LAMMPS KOKKOS (apps/build_lammps.sh), native arch build; LJ and EAM at 16.4M atoms, rhodopsin+PPPM at 2.1M atoms,
    # each in double / mixed / single precision builds. FOM: loop time and atom-steps/s from the LAMMPS log.
    apps=${APPS_ROOT:-$HOME/gpu-apps}
    cc=$(nvidia-smi -i "$gpu" --query-gpu=compute_cap --format=csv,noheader | tr -d ' .')
    ab=$apps/build/sm_$cc; lb=$apps/src/lammps/bench
    for p in double mixed single; do
      [[ -x $ab/lmp-$p ]] || { echo "missing $ab/lmp-$p" >&2; continue; }
      kk=("$ab/lmp-$p" -k on g 1 -sf kk -log none)
      rs "lammps-$p-lj-16m" bash -c 'cd "$1" && shift && exec "$@"' _ "$lb" "${kk[@]}" -in in.lj -var x 8 -var y 8 -var z 8
      rs "lammps-$p-eam-16m" bash -c 'cd "$1" && shift && exec "$@"' _ "$lb" "${kk[@]}" -in in.eam -var x 8 -var y 8 -var z 8
      rs "lammps-$p-rhodo-2m" bash -c 'cd "$1" && shift && exec "$@"' _ "$lb" "${kk[@]}" -in in.rhodo.scaled -var x 4 -var y 4 -var z 4 \
        -pk kokkos neigh half newton on   # CHARMM dihedrals need a half list
    done ;;
  lammps-rhodo)
    apps=${APPS_ROOT:-$HOME/gpu-apps}
    cc=$(nvidia-smi -i "$gpu" --query-gpu=compute_cap --format=csv,noheader | tr -d ' .')
    ab=$apps/build/sm_$cc; lb=$apps/src/lammps/bench
    for p in double mixed single; do
      rs "lammps-$p-rhodo-2m" bash -c 'cd "$1" && shift && exec "$@"' _ "$lb" "$ab/lmp-$p" -k on g 1 -sf kk -log none \
        -in in.rhodo.scaled -var x 4 -var y 4 -var z 4 -pk kokkos neigh half newton on
    done ;;
  ncu-*)
    # Per-kernel FP64-pipe instruction counts (Nsight Compute, all kernels, raw CSV) for the "where is the remaining
    # FP64" question. Step ncu-fp64 = all cases; ncu-CASE[,CASE...] = a subset, CASE in lammps-{single,double}-{lj,eam,rhodo}
    # (2.05M atoms, 100 steps), gromacs-stmv (100 steps), app-{cloverleaf,tealeaf,xsbench,rsbench} (tier 1). CSV per case in $root/ncu-$cfg/. Each case is capped at
    # NCU_LAUNCHES launches (default 1500) after skipping NCU_SKIP (default 0; set it to skip setup kernels) and killed after NCU_TIMEOUT s (default 900; timeout kills ncu AND its target).
    # Profiling serialises kernels: timings here are not FOMs.
    apps=${APPS_ROOT:-$HOME/gpu-apps}
    cc=$(nvidia-smi -i "$gpu" --query-gpu=compute_cap --format=csv,noheader | tr -d ' .')
    ab=$apps/build/sm_$cc; lb=$apps/src/lammps/bench; nd=$(cd "$root" && pwd)/ncu-$cfg; mkdir -p "$nd"
    met=gpu__time_duration.sum,sm__cycles_elapsed.avg,sm__inst_executed.sum,sm__inst_executed_pipe_fp64.sum
    met+=,sm__inst_executed_pipe_fma.sum,sm__inst_executed_pipe_alu.sum,sm__thread_inst_executed_pipe_fp64_pred_on.sum
    met+=,sm__sass_thread_inst_executed_op_dfma_pred_on.sum,sm__sass_thread_inst_executed_op_dadd_pred_on.sum
    met+=,sm__sass_thread_inst_executed_op_dmul_pred_on.sum,dram__bytes.sum
    met+=${NCU_EXTRA:+,$NCU_EXTRA}   # e.g. stall reasons / occupancy / pipe-active (more replay passes)
    nc=(timeout -k 20 "${NCU_TIMEOUT:-900}" ncu --csv --page raw --metrics "$met" --launch-skip "${NCU_SKIP:-0}" --launch-count "${NCU_LAUNCHES:-1500}" ${NCU_KFILTER:+--kernel-name-base "${NCU_KBASE:-demangled}" --kernel-name "regex:$NCU_KFILTER"})
    cases=${step#ncu-}; [[ $cases == fp64 ]] && cases=lammps-single-lj,lammps-single-eam,lammps-single-rhodo,lammps-double-lj,lammps-double-eam,lammps-double-rhodo,gromacs-stmv
    for c in ${cases//,/ }; do
      case $c in
        lammps-*)
          p=${c#lammps-}; n=${p#*-}; p=${p%%-*}; f=in.$n; extra=()
          [[ $n == rhodo ]] && { f=in.rhodo.scaled; extra=(-pk kokkos neigh half newton on); }
          rs "ncu-$c-2m" bash -c 'cd "$1" && shift && exec "$@"' _ "$lb" "${nc[@]}" --log-file "$nd/$c.csv" \
            "$ab/lmp-$p" -k on g 1 -sf kk -log none -in "$f" -var x 4 -var y 4 -var z 4 "${extra[@]}" ;;
        gromacs-stmv)
          gmx=$apps/build/sm_$cc/gromacs/bin/gmx; w=$(mktemp -d "$apps/work-gmx-XXXX")
          rs "ncu-gromacs-stmv" bash -c 'cd "$1" && shift && exec "$@"' _ "$w" "${nc[@]}" --log-file "$nd/gromacs-stmv.csv" \
            "$gmx" mdrun -s "$apps/inputs/gromacs/GROMACS_heterogeneous_parallelization_benchmark_info_and_systems_JCP/stmv/topol.tpr" \
            -nb gpu -pme gpu -bonded gpu -update auto -ntmpi 1 -ntomp 8 -nsteps 100 -noconfout -dlb no -g md.log
          rm -rf "$w" ;;
        app-cloverleaf) ab1=$apps/build/sm_$cc   # bm16_short (3840^2): same kernels as bm256, cheaper replay
          rs "ncu-app-cloverleaf-bm16s" "${nc[@]}" --log-file "$nd/$c.csv" "$ab1/cloverleaf" --file "$apps/src/cloverleaf/InputDecks/clover_bm16_short.in" ;;
        app-tealeaf) ab1=$apps/build/sm_$cc
          rs "ncu-app-tealeaf-bm5" "${nc[@]}" --log-file "$nd/$c.csv" "$ab1/tealeaf" --file "$apps/src/tealeaf/Benchmarks/tea_bm_5.in" --problems "$apps/src/tealeaf/tea.problems" ;;
        app-xsbench) rs "ncu-app-xsbench" "${nc[@]}" --log-file "$nd/$c.csv" "$apps/build/sm_$cc/XSBench" -m event -s large ;;
        app-rsbench) rs "ncu-app-rsbench" "${nc[@]}" --log-file "$nd/$c.csv" "$apps/build/sm_$cc/RSBench" -m event -s large ;;
        *) echo "unknown ncu case $c" >&2 ;;
      esac
    done ;;
  gromacs2)
    # GROMACS as step gromacs, but host-fair: CPU threads and memory bound to the GPU's NUMA node (numactl; GROMACS then
    # sees a non-default affinity mask and leaves its threads unpinned inside that node; core numbering differs between
    # the hosts, so no -pin on/-pinoffset), fixed step counts with counters reset after PME tuning (-resetstep), so no -maxh/-resethway failures.
    # MEM 60k steps (reset 20k), RIB 8k (reset 4k), STMV 20k (reset 8k): ~1-2 min each on B200.
    apps=${APPS_ROOT:-$HOME/gpu-apps}
    cc=$(nvidia-smi -i "$gpu" --query-gpu=compute_cap --format=csv,noheader | tr -d ' .')
    gmx=$apps/build/sm_$cc/gromacs/bin/gmx; in=$apps/inputs/gromacs
    bus=$(nvidia-smi -i "$gpu" --query-gpu=pci.bus_id --format=csv,noheader | tr 'A-Z' 'a-z'); bus=${bus: -12}
    node=$(cat "/sys/bus/pci/devices/$bus/numa_node" 2>/dev/null || echo -1); bind=()
    if command -v numactl >/dev/null && [[ $node -ge 0 ]]; then bind=(numactl --cpunodebind="$node" --membind="$node"); fi
    echo "gromacs2: GPU $gpu bus $bus NUMA node $node bind=${bind[*]:-none}"
    for sys in benchMEM:$in/benchMEM.tpr:60000:20000 benchRIB:$in/benchRIB.tpr:8000:4000 \
               stmv:$in/GROMACS_heterogeneous_parallelization_benchmark_info_and_systems_JCP/stmv/topol.tpr:20000:8000; do
      IFS=: read -r n tpr ns rst <<< "$sys"; w=$(mktemp -d "$apps/work-gmx-XXXX")
      rs "gromacs2-$n" bash -c 'cd "$1" && shift && exec "$@"' _ "$w" "${bind[@]}" "$gmx" mdrun -s "$tpr" -nb gpu -pme gpu \
        -bonded gpu -update auto -ntmpi 1 -ntomp 8 -nsteps "$ns" -resetstep "$rst" -noconfout -dlb no -g md.log
      mkdir -p "$root/gmxlog-$cfg"; cp "$w/md.log" "$root/gmxlog-$cfg/gromacs2-$n-$(date -u +%Y%m%dT%H%M%SZ).log" 2>/dev/null || true
      rm -rf "$w"
    done ;;
  gromacs)
    # GROMACS 2026.4 (apps/build_gromacs.sh), nb, pme, bonded on GPU, update auto (MEM/RIB constrain all bonds: CPU update), 1 rank x 8 threads,
    # ~72 s per system with timers reset halfway. benchMEM (82k atoms), benchRIB (2.1M), STMV (1.07M). FOM: ns/day.
    apps=${APPS_ROOT:-$HOME/gpu-apps}
    cc=$(nvidia-smi -i "$gpu" --query-gpu=compute_cap --format=csv,noheader | tr -d ' .')
    gmx=$apps/build/sm_$cc/gromacs/bin/gmx; in=$apps/inputs/gromacs
    for sys in benchMEM:$in/benchMEM.tpr benchRIB:$in/benchRIB.tpr \
               stmv:$in/GROMACS_heterogeneous_parallelization_benchmark_info_and_systems_JCP/stmv/topol.tpr; do
      n=${sys%%:*} tpr=${sys#*:}; w=$(mktemp -d "$apps/work-gmx-XXXX")
      rs "gromacs-$n" bash -c 'cd "$1" && shift && exec "$@"' _ "$w" "$gmx" mdrun -s "$tpr" -nb gpu -pme gpu -bonded gpu \
        -update auto -ntmpi 1 -ntomp 8 -nsteps -1 -maxh 0.02 -resethway -noconfout -dlb no -g md.log
      mkdir -p "$root/gmxlog-$cfg"; cp "$w/md.log" "$root/gmxlog-$cfg/$n-$(date -u +%Y%m%dT%H%M%SZ).log" 2>/dev/null || true
      rm -rf "$w"
    done ;;
  appslong)
    # The default large/event runs last 0.04 s (XSBench) and 0.43 s (RSBench) on B200, too short to time well. Here XSBench
    # does 50x and RSBench 10x the default lookups (17M / 10.2M): so each run lasts seconds, not milliseconds.
    # Event mode allocates per-lookup sample arrays (12 B per lookup, ~10 GB for XSBench). The built-in reference
    # checksum only exists for the default lookup count, so these runs exit 1 with "INVALID CHECKSUM": compare the
    # checksum across GPUs instead (it is deterministic for a given input).
    apps=${APPS_ROOT:-$HOME/gpu-apps}
    cc=$(nvidia-smi -i "$gpu" --query-gpu=compute_cap --format=csv,noheader | tr -d ' .')
    ab=$apps/build/sm_$cc; [[ -d $ab ]] || { echo "no app build for sm_$cc in $apps/build" >&2; exit 1; }
    for r in 1 2 3; do
      rs "app-xsbench-large-event-l850M-run$r" "$ab/XSBench" -m event -s large -l 850000000
      rs "app-rsbench-large-event-l102M-run$r" "$ab/RSBench" -m event -s large -l 102000000
    done ;;
  hpl)
    # NVIDIA HPC-Benchmarks HPL on one GPU, launched as one MPI rank (mpirun -np 1; CUDA_VISIBLE_DEVICES from run_step).
    # HPL's emulation is its own (GEMMul8 Ozaki kernels inside xhpl), not cuBLAS's: HPL_EMULATE_DOUBLE_PRECISION
    # 0 = native, 1 = Ozaki-I (MANTISSA_BIT_COUNT, default 53), 2 = Ozaki-II (NUM_MODULI, default 15; sm_103 since 26.02.01).
    # Inputs: NVIDIA's HPL-B200-1GPU.dat (NB 1024, native) and -FP64EMU-1GPU.dat (NB 4096) with N replaced.
    # FOM: GFLOPS and time from the WR line; check: scaled residual PASSED. HPL_BIG_NATIVE=1 adds native at the
    # sample N (146432); on GPUs with reduced FP64 throughput that takes far longer: use HPL_SMALL there.
    hr=${HPL_ROOT:-$HOME/hpc-benchmarks/cuda13}; hd=$hr/hpl-linux-x86_64
    [[ -x $hd/xhpl ]] || { echo "no xhpl under $hd" >&2; exit 1; }
    cl=${HPL_CUDA_LIB:-/usr/local/cuda-13.4/lib64}
    export LD_LIBRARY_PATH=$hr/lib/nccl:$hr/lib/nvshmem:$hr/lib/omp:$cl:${LD_LIBRARY_PATH:-}
    export OMPI_MCA_coll_hcoll_enable=0 NVSHMEM_REMOTE_TRANSPORT=none HPL_USE_NVSHMEM=0
    wd=$root/$cfg/hpl-dat; mkdir -p "$wd"
    mkdat() { # N NB -> path
      local src=$hd/sample-dat/HPL-B200-1GPU.dat; [[ $2 == 4096 ]] && src=$hd/sample-dat/HPL-B200-FP64EMU-1GPU.dat
      sed -e "6s/^[0-9]*/$1/" -e "8s/^[0-9]*/$2/" "$src" >"$wd/HPL-N$1-NB$2.dat"; echo "$wd/HPL-N$1-NB$2.dat"; }
    hpl() { # name N NB [VAR=value ...]
      local name=$1 n=$2 nb=$3; shift 3; local dat; dat=$(mkdat "$n" "$nb")
      rs "$name" timeout -k 20 "${HPL_TIMEOUT:-600}" env "$@" "${MPIRUN:-mpirun}" -np 1 --bind-to none stdbuf -oL "$hd/xhpl" "$dat"; }
    # stdbuf: line-buffered stdout, so a run killed by the timeout keeps its progress lines (block buffering lost them)
    # HPL_SMALL=N: only native / Ozaki-II / Ozaki-I at that N (for GPUs with reduced FP64 throughput,
    # where xhpl's own component pretest alone takes minutes).
    if [[ -n ${HPL_SMALL:-} ]]; then
      n=$HPL_SMALL
      for c in ${HPL_SMALL_CASES:-native oz2 oz1}; do
        case $c in native) hpl hpl-native-N$n "$n" 1024 HPL_EMULATE_DOUBLE_PRECISION=0 ;;
                   oz2) hpl hpl-oz2-N$n "$n" 4096 HPL_EMULATE_DOUBLE_PRECISION=2 ;;
                   oz1) hpl hpl-oz1-N$n "$n" 4096 HPL_EMULATE_DOUBLE_PRECISION=1 ;; esac
      done
      true; exit 0
    fi
    hpl hpl-native-N65536 65536 1024 HPL_EMULATE_DOUBLE_PRECISION=0
    hpl hpl-oz2-N65536 65536 4096 HPL_EMULATE_DOUBLE_PRECISION=2
    hpl hpl-oz2-N139264 139264 4096 HPL_EMULATE_DOUBLE_PRECISION=2
    hpl hpl-oz1-N139264 139264 4096 HPL_EMULATE_DOUBLE_PRECISION=1
    for m in ${HPL_MODULI:-12 14 16 18}; do
      hpl "hpl-oz2-m$m-N65536" 65536 4096 HPL_EMULATE_DOUBLE_PRECISION=2 HPL_DOUBLE_PRECISION_EMULATION_NUM_MODULI=$m
    done
    [[ ${HPL_BIG_NATIVE:-0} == 1 ]] && hpl hpl-native-N146432 146432 1024 HPL_EMULATE_DOUBLE_PRECISION=0
    true ;;
  qudalong)
    # Same solvers as the quda step, but on a 48^4 lattice (5x the volume) with 4 sources solved one after another,
    # so per-kernel work fills the GPU and solves are not launch-bound. Run 1 fills the autotune cache (no host
    # verify), run 2 is timed and checked on the host.
    apps=${APPS_ROOT:-$HOME/gpu-apps}
    cc=$(nvidia-smi -i "$gpu" --query-gpu=compute_cap --format=csv,noheader | tr -d ' .')
    qt=$apps/build/sm_$cc/quda-cmake/tests; export LD_LIBRARY_PATH=$qt:$qt/../lib:${LD_LIBRARY_PATH:-}; export QUDA_RESOURCE_PATH=$apps/quda-tune-sm_$cc; mkdir -p "$QUDA_RESOURCE_PATH"
    for sl in double single half; do
      for r in 1 2; do
        v=$([[ $r == 2 ]] && echo true || echo false)
        rs "quda48-clover-bicgstab-d$sl-run$r" "$qt/invert_test" --dslash-type clover --compute-clover true --inv-type bicgstab \
          --dim 48 48 48 48 --nsrc 4 --verify $v --prec double --prec-sloppy $sl --tol 1e-10 --niter 20000 --recon 18 --recon-sloppy 18
        rs "quda48-staggered-cg-d$sl-run$r" "$qt/staggered_invert_test" --dslash-type staggered --inv-type cg \
          --dim 48 48 48 48 --nsrc 4 --verify $v --prec double --prec-sloppy $sl --tol 1e-10 --niter 20000 --recon 18 --recon-sloppy 18
      done
    done ;;
  quda)
    # QUDA (apps/build_quda.sh) invert_test on a 32^4 random gauge field, tol 1e-10: clover-Wilson BiCGStab and
    # staggered CG, solver precision double with sloppy double / single / half (reliable updates). Each case runs
    # twice: run 1 fills the autotune cache (QUDA_RESOURCE_PATH per arch), run 2 is the timed one. FOM: solver GFLOPS,
    # time, iterations; check: true residual vs tol (host verify).
    apps=${APPS_ROOT:-$HOME/gpu-apps}
    cc=$(nvidia-smi -i "$gpu" --query-gpu=compute_cap --format=csv,noheader | tr -d ' .')
    qt=$apps/build/sm_$cc/quda-cmake/tests; export LD_LIBRARY_PATH=$qt:$qt/../lib:${LD_LIBRARY_PATH:-}; export QUDA_RESOURCE_PATH=$apps/quda-tune-sm_$cc; mkdir -p "$QUDA_RESOURCE_PATH"
    for sl in double single half; do
      for r in 1 2; do
        rs "quda-clover-bicgstab-d$sl-run$r" "$qt/invert_test" --dslash-type clover --compute-clover true --inv-type bicgstab \
          --dim 32 32 32 32 --prec double --prec-sloppy $sl --tol 1e-10 --niter 20000 --recon 18 --recon-sloppy 18
        rs "quda-staggered-cg-d$sl-run$r" "$qt/staggered_invert_test" --dslash-type staggered --inv-type cg \
          --dim 32 32 32 32 --prec double --prec-sloppy $sl --tol 1e-10 --niter 20000 --recon 18 --recon-sloppy 18
      done
    done ;;
  rtxburst)
    # RTX PRO 6000 only (no sm_100 binary there): native burst sweep + threads-per-block on one SM (~2 min)
    rs rtx-burst "$bin/micro" --tests burst,tpb ;;
  nsys-lammps)
    # Per-kernel GPU time (Nsight Systems CUDA trace; needs no profiling permission, unlike ncu) for LAMMPS LJ and rhodo,
    # single and double, 2.05M atoms, 100 steps. Same nsys on both hosts. Report: cuda_gpu_kern_sum CSV in $root/nsys-$cfg/.
    # Per-kernel timings for comparison across GPUs. ~3 min.
    apps=${APPS_ROOT:-$HOME/gpu-apps}
    cc=$(nvidia-smi -i "$gpu" --query-gpu=compute_cap --format=csv,noheader | tr -d ' .')
    ab=$apps/build/sm_$cc; lb=$apps/src/lammps/bench; nd=$(cd "$root" && pwd)/nsys-$cfg; mkdir -p "$nd"
    ns=${NSYS:-/opt/nvidia/nsight-systems/2026.1.3/bin/nsys}
    for c in lammps-double-rhodo lammps-single-rhodo lammps-double-lj lammps-single-lj; do
      p=${c#lammps-}; n=${p#*-}; p=${p%%-*}; f=in.$n; extra=()
      [[ $n == rhodo ]] && { f=in.rhodo.scaled; extra=(-pk kokkos neigh half newton on); }
      rs "nsys-$c-2m" bash -c 'cd "$1" && shift && exec "$@"' _ "$lb" timeout -k 20 300 "$ns" profile -t cuda -s none --cpuctxsw=none \
        -f true -o "$nd/$c" "$ab/lmp-$p" -k on g 1 -sf kk -log none -in "$f" -var x 4 -var y 4 -var z 4 "${extra[@]}"
      "$ns" stats -q -r cuda_gpu_kern_sum -f csv -o "$nd/$c" "$nd/$c.nsys-rep" >/dev/null 2>&1 || echo "nsys stats failed for $c" >&2
    done ;;
  sfu)
    # SFU (MUFU) and math-library rates, latency and accuracy, plus FFMA as the FLOP yardstick (~2 min per binary).
    # The sm_100 binary on B300 shows whether legacy (B200) code gets the B300 SFU rate. FLOPs per op: run
    # analysis/cuda/sass_mix.py on `cuobjdump -sass` of the same binary.
    rs sfu-native "$bin/micro" --tests ffma,sfu --rep-ms 200
    rs sfu-sm100code "$bin/micro_sm100" --tests ffma,sfu --rep-ms 200 ;;
  cvtrate)
    # sustained per-SM rate of FP64 conversions (F2F, I2F/F2I), min.f64 and setp.f64 vs DFMA/DADD (~1 min). Feeds the
    # per-instruction-class CPI of the ncu app model (experiments/apps-pilot.md 4.2).
    rs cvtrate-native "$bin/micro" --tests cvtrate
    rs cvtrate-sm100code "$bin/micro_sm100" --tests cvtrate ;;
  burst)
    # shared-SM FP64 pipe vs burst-then-limit: cycles per op as the burst grows, 1/2/4/8 warps on one SM
    rs burst-native "$bin/micro" --tests burst,mmacheck,tpb
    rs burst-sm100code "$bin/micro_sm100" --tests burst,mmacheck,tpb ;;
  mmacheck)
    # DMMA correctness: exact-integer results bit-exact, random-input error and output hash (compare GPUs); seconds
    rs mmacheck-native "$bin/micro" --tests mmacheck
    rs mmacheck-sm100code "$bin/micro_sm100" --tests mmacheck ;;
  rtx)
    # ~30 min single-card kit for a 2-FP64-units/SM reference GPU (e.g. RTX PRO 6000, sm_120): lane count and
    # latency-vs-active-lanes (the resolving test), plus the core throughput, GEMM and emulation points for context.
    rs rtx-lanes "$bin/micro" --tests lanes,latmask,lat1,survey,burst,tpb
    rs rtx-pipes "$bin/micro" --tests dfma,dadd,ffma,dmma,imma,lat
    rs rtx-mem   "$bin/micro" --tests mem --mem-max-mb 16384
    for c in dgemm sgemm bf16 fp8 nvfp4 int8; do rs "rtx-gemm-$c" "$bin/gemm_bench" --cases "$c" --sizes 4096,8192; done
    rs rtx-emu-uniform "$bin/gemm_bench" --cases dgemm,dgemm-emu --sizes 8192 --dist uniform
    rs rtx-emu-phi1 "$bin/gemm_bench" --cases dgemm,dgemm-emu --sizes 8192 --dist phi --phi 1 ;;
  *) echo "unknown step $step" >&2; exit 1;;
esac
