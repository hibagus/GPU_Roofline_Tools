// micro: FP64 pipe, tensor-core and memory microbenchmarks (E1.1, E1.3 and B300-safe memory ceilings).
//
// Tests (--tests, comma list):
//   dfma, dadd, dmul, ffma   throughput (independent chains; one block of 1024 threads per active SM)
//   dmma                     FP64 tensor core via mma.sync m8n8k4 f64 (512 flop per warp instruction)
//   imma                     INT8 tensor core via mma.sync m16n8k32 s8 (8192 op per warp instruction); cuBLAS-independent
//                            evidence of whether INT8 MMA exists on the part
//   lat                      dependent-issue latency (cycles) for dfma, dadd, ffma, dmma: (T(32) - T(8)) / (24 * iters)
//   scale                    dfma and dmma throughput vs number of active SMs (1, 2, 4 ... all)
//   tpb                      dfma and dmma throughput on ONE SM vs threads per block (32 ... 1024): separates
//                            "fewer FP64 units" from "slower units"
//   sfu                      SFU (MUFU ex2/lg2/sin/cos/rsqrt/rcp/sqrt/tanh, f16x2/bf16x2 ex2, f64 rcp/rsqrt seeds) and
//                            math-library functions (expf, sinf, logf, fdiv, exp/sin/log/sqrt/div/rsqrt in f64):
//                            ops per cycle per SM, chip rate, single-warp dependent latency
//   mem                      copy / read / write bandwidth over a size sweep. Reads reduce with integer XOR, never FP64,
//                            so B300's FP64 rate cannot cap them. Sizes up to 2x L2 are tagged l2_resident.
// Each throughput rep is calibrated to last >= --rep-ms (default 500 ms) after a --warmup-s warm-up.
// Output: JSON lines on stdout and --out.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <set>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)

static FILE* g_out = nullptr;
static std::string g_meta;
static void emit(const std::string& body) {
  std::string line = "{" + g_meta + "," + body + "}\n";
  fputs(line.c_str(), stdout); fflush(stdout); if (g_out) { fputs(line.c_str(), g_out); fflush(g_out); }
}
static std::string jn(double v) { char b[64]; snprintf(b, sizeof b, "%.6g", v); return b; }
static double median(std::vector<double> v) { if (v.empty()) return 0; std::sort(v.begin(), v.end()); size_t n = v.size(); return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]); }

__device__ __forceinline__ unsigned smid() { unsigned id; asm volatile("mov.u32 %0, %%smid;" : "=r"(id)); return id; }

// ---------------------------------------------------------------- throughput kernels
// CH independent chains per thread, explicitly unrolled. The result is stored only if it hits an impossible value,
// so the compiler must compute it. Each block records the SM it ran on (placement proof).
constexpr int CH = 8;

template <int OP>  // 0 dfma, 1 dadd, 2 dmul
__global__ void k_f64(double* sink, unsigned* sm_of_block, long iters, double s) {
  if (threadIdx.x == 0) sm_of_block[blockIdx.x] = smid();
  double x[CH];
#pragma unroll
  for (int c = 0; c < CH; c++) x[c] = 1.0 + 1e-3 * (threadIdx.x + c);
  const double m = 1.0 - 1e-12 * s, a = 1e-9 * s;
#pragma unroll 4
  for (long i = 0; i < iters; i++) {
#pragma unroll
    for (int c = 0; c < CH; c++) {
      if (OP == 0) x[c] = fma(x[c], m, a);
      else if (OP == 1) x[c] = x[c] + a;
      else x[c] = x[c] * m;
    }
  }
  double r = 0;
#pragma unroll
  for (int c = 0; c < CH; c++) r += x[c];
  if (r == -12345.678) sink[threadIdx.x] = r;
}
__global__ void k_ffma(float* sink, unsigned* sm_of_block, long iters, float s) {
  if (threadIdx.x == 0) sm_of_block[blockIdx.x] = smid();
  float x[CH];
#pragma unroll
  for (int c = 0; c < CH; c++) x[c] = 1.0f + 1e-3f * (threadIdx.x + c);
  const float m = 1.0f - 1e-7f * s, a = 1e-6f * s;
#pragma unroll 4
  for (long i = 0; i < iters; i++) {
#pragma unroll
    for (int c = 0; c < CH; c++) x[c] = fmaf(x[c], m, a);
  }
  float r = 0;
#pragma unroll
  for (int c = 0; c < CH; c++) r += x[c];
  if (r == -12345.678f) sink[threadIdx.x] = r;
}
// FP64 tensor core: mma.sync m8n8k4, row.col, f64 (sm_80+).
__device__ __forceinline__ void dmma(double& d0, double& d1, double a, double b, double c0, double c1) {
  asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1}, {%2}, {%3}, {%4,%5};\n"
               : "=d"(d0), "=d"(d1) : "d"(a), "d"(b), "d"(c0), "d"(c1));
}
// INT8 tensor core: mma.sync m16n8k32, row.col, s32 += s8 * s8 (sm_80+). A: 4 regs, B: 2 regs, C/D: 4 regs per thread.
__device__ __forceinline__ void imma(int* d, const unsigned* a, const unsigned* b) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
constexpr int MCH = 4;
__global__ void k_dmma(double* sink, unsigned* sm_of_block, long iters, double s) {
  if (threadIdx.x == 0) sm_of_block[blockIdx.x] = smid();
  double c0[MCH], c1[MCH];
  double a = 1e-6 * s * (threadIdx.x % 7), b = 1e-6 * (threadIdx.x % 5);
#pragma unroll
  for (int c = 0; c < MCH; c++) { c0[c] = c; c1[c] = -c; }
#pragma unroll 4
  for (long i = 0; i < iters; i++) {
#pragma unroll
    for (int c = 0; c < MCH; c++) dmma(c0[c], c1[c], a, b, c0[c], c1[c]);
  }
  double r = 0;
#pragma unroll
  for (int c = 0; c < MCH; c++) r += c0[c] + c1[c];
  if (r == -12345.678) sink[threadIdx.x] = r;
}
__global__ void k_imma(int* sink, unsigned* sm_of_block, long iters, unsigned s) {
  if (threadIdx.x == 0) sm_of_block[blockIdx.x] = smid();
  int d[MCH][4] = {};
  unsigned a[4] = {s * 0x01010101u, s ^ threadIdx.x, 0x02030405u, s + 7u}, b[2] = {0x01020304u ^ s, threadIdx.x};
#pragma unroll 4
  for (long i = 0; i < iters; i++) {
#pragma unroll
    for (int c = 0; c < MCH; c++) imma(d[c], a, b);
  }
  int r = 0;
#pragma unroll
  for (int c = 0; c < MCH; c++) r += d[c][0] + d[c][1] + d[c][2] + d[c][3];
  if (r == 0x7fff1234) sink[threadIdx.x] = r;
}

// ---------------------------------------------------------------- latency kernels
// DEPTH dependent ops per loop iteration, written out explicitly; the (DEPTH=32) - (DEPTH=8) difference cancels loop
// overhead: latency = (T32 - T8) / (24 * iters).
template <int DEPTH>
__global__ void k_lat(long long* out, long iters, double s) {
  double x = 1.0 + s * 1e-9, m = 1.0 - 1e-15 * s, a = 1e-12 * s;
  float y = 1.0f + (float)s * 1e-6f, my = 1.0f - 1e-7f, ay = 1e-6f;
  double c0 = 0, c1 = 0, ma = 1e-3 * s, mb = 1e-3;
  long long t0, t1;
  __syncwarp();
  t0 = clock64();
  for (long i = 0; i < iters; i++) {
#pragma unroll
    for (int d = 0; d < DEPTH; d++) x = fma(x, m, a);
  }
  t1 = clock64(); if (threadIdx.x == 0) out[0] = t1 - t0;
  t0 = clock64();
  for (long i = 0; i < iters; i++) {
#pragma unroll
    for (int d = 0; d < DEPTH; d++) x = x + a;
  }
  t1 = clock64(); if (threadIdx.x == 0) out[1] = t1 - t0;
  t0 = clock64();
  for (long i = 0; i < iters; i++) {
#pragma unroll
    for (int d = 0; d < DEPTH; d++) y = fmaf(y, my, ay);
  }
  t1 = clock64(); if (threadIdx.x == 0) out[2] = t1 - t0;
  __syncwarp();
  t0 = clock64();
  for (long i = 0; i < iters; i++) {
#pragma unroll
    for (int d = 0; d < DEPTH; d++) dmma(c0, c1, ma, mb, c0, c1);
  }
  t1 = clock64(); if (threadIdx.x == 0) out[3] = t1 - t0;
  if (x + y + c0 + c1 == -1.0) out[4] = 1;
}

// Dependent-op latency with only k of the 32 warp lanes active (others branch around the chain). A narrow datapath
// that streams a warp's threads through few units shows latency growing with k; full-width units (or an issue-rate
// throttle at warp-instruction granularity) show latency independent of k. Two depths cancel loop overhead.
template <int DEPTH>
__global__ void k_latmask(long long* out, long iters, int k, double s) {
  int lane = threadIdx.x & 31;
  double x = 1.0 + s * 1e-9 + lane, m = 1.0 - 1e-15 * s, a = 1e-12 * s;
  float y = 1.0f + lane, my = 1.0f - 1e-7f, ay = 1e-6f;
  if (lane < k) {
    long long t0 = clock64();
    for (long i = 0; i < iters; i++) {
#pragma unroll
      for (int d = 0; d < DEPTH; d++) x = fma(x, m, a);
    }
    long long t1 = clock64(); if (lane == 0) out[0] = t1 - t0;
    t0 = clock64();
    for (long i = 0; i < iters; i++) {
#pragma unroll
      for (int d = 0; d < DEPTH; d++) y = fmaf(y, my, ay);
    }
    t1 = clock64(); if (lane == 0) out[1] = t1 - t0;
  }
  if (x + y == -1.0) out[2] = 1;
}

// Isolated-op latency. After the warp has idled (nanosleep), issue N independent ops (N = 0, 1, 2, 4) and time until
// a dependent integer instruction can issue. Warp issue is in order, so the second clock read cannot issue before the
// integer consumer, which waits on the op results. N = 0 is the clock/consumer overhead and is subtracted on the host.
// Rationale: a dependent chain (k_lat, k_latmask) is bounded below by the issue interval, so it cannot tell a slow
// unit from a rate or in-flight cap on a fast one. A single isolated op can: a cap on a fast pipelined unit still
// returns the result at the fast unit's latency; a slow (sequenced) unit does not. The slope over N is the interval.
// OP 0 dfma, 1 ffma, 2 dmma (m8n8k4). Lanes >= k skip the timed region. For sm_103 the compiler inserts ~50 never-
// executed padding instructions after each DMMA, so for dmma with N > 1 the slope is an upper bound on the interval;
// N = 1 has no padding inside the timed region (checked in the SASS).
constexpr int LAT1_TRIALS = 16;
template <int OP, int N>
__global__ void k_lat1(long long* out, int k, double s) {
  int lane = threadIdx.x & 31;
  double x[4], m = 1.0 - 1e-15 * s, a = 1e-12 * s;
  float xf[4], mf = 1.0f - 1e-7f * (float)s, af = 1e-6f * (float)s;
  double d1[4];
#pragma unroll
  for (int i = 0; i < 4; i++) { x[i] = 1.0 + 1e-3 * (lane + i) * s; xf[i] = 1.0f + 1e-3f * (lane + i); d1[i] = 0; }
  unsigned acc = lane;
  if (lane < k) {
#pragma unroll 1
    for (int t = 0; t < LAT1_TRIALS; t++) {
      __nanosleep(4000);
      unsigned v;
      long long t0 = clock64();
#pragma unroll
      for (int i = 0; i < N; i++) {
        if (OP == 0) asm volatile("fma.rn.f64 %0, %0, %1, %2;" : "+d"(x[i]) : "d"(m), "d"(a));
        else if (OP == 1) asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(xf[i]) : "f"(mf), "f"(af));
        else asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1}, {%2}, {%3}, {%0,%1};" : "+d"(x[i]), "+d"(d1[i]) : "d"(m), "d"(a));
      }
      if (OP == 1) {
        unsigned w = acc;
#pragma unroll
        for (int i = 0; i < N; i++) w ^= __float_as_uint(xf[i]);
        asm volatile("xor.b32 %0, %1, %2;" : "=r"(v) : "r"(w), "r"(acc));
      } else {
        unsigned w = acc;
#pragma unroll
        for (int i = 0; i < N; i++) w ^= (unsigned)__double2hiint(x[i]) ^ (OP == 2 ? (unsigned)__double2hiint(d1[i]) : 0u);  // dmma: both halves
        asm volatile("xor.b32 %0, %1, %2;" : "=r"(v) : "r"(w), "r"(acc));
      }
      long long t1 = clock64();
      acc += v;
      if (lane == 0) out[t] = t1 - t0;
    }
  }
  if (acc == 0x9E3779B9u) out[LAT1_TRIALS] = acc;
}

// Recovery after a result. Issue op A, wait for its result (integer consumer), spin G cycles on the clock, then time op B
// (independent of A) from issue to its result. On a pipelined unit B's latency equals the isolated latency for every
// G. If the unit stays occupied after delivering A's result, B's latency falls with G until G covers the hidden busy
// time. OP 0 dfma, 2 dmma; whole warp. out[g * LAT1_TRIALS + t].
__constant__ int d_GAPS[] = {0, 16, 32, 64, 128, 256, 384, 512, 768, 1024};
static const int GAPS[] = {0, 16, 32, 64, 128, 256, 384, 512, 768, 1024};
constexpr int NGAPS = 10;
template <int OP>
__global__ void k_lat1gap(long long* out, double s) {
  int lane = threadIdx.x & 31;
  double xa = 1.0 + 1e-3 * lane * s, xb = 2.0 + 1e-3 * lane * s, ya = 0, yb = 0, m = 1.0 - 1e-15 * s, a = 1e-12 * s;
  unsigned acc = lane;
#pragma unroll 1
  for (int g = 0; g < NGAPS; g++) {
    long long gap = d_GAPS[g];
#pragma unroll 1
    for (int t = 0; t < LAT1_TRIALS; t++) {
      __nanosleep(4000);
      unsigned v;
      if (OP == 0) asm volatile("fma.rn.f64 %0, %0, %1, %2;" : "+d"(xa) : "d"(m), "d"(a));
      else asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1}, {%2}, {%3}, {%0,%1};" : "+d"(xa), "+d"(ya) : "d"(m), "d"(a));
      asm volatile("xor.b32 %0, %1, %2;" : "=r"(v) : "r"((unsigned)__double2hiint(xa) ^ (unsigned)__double2hiint(ya)), "r"(acc));
      acc += v;
      long long ts = clock64();
      while (clock64() - ts < gap) { }
      long long t0 = clock64();
      if (OP == 0) asm volatile("fma.rn.f64 %0, %0, %1, %2;" : "+d"(xb) : "d"(m), "d"(a));
      else asm volatile("mma.sync.aligned.m8n8k4.row.col.f64.f64.f64.f64 {%0,%1}, {%2}, {%3}, {%0,%1};" : "+d"(xb), "+d"(yb) : "d"(m), "d"(a));
      asm volatile("xor.b32 %0, %1, %2;" : "=r"(v) : "r"((unsigned)__double2hiint(xb) ^ (unsigned)__double2hiint(yb)), "r"(acc));
      long long t1 = clock64();
      acc += v;
      if (lane == 0) out[g * LAT1_TRIALS + t] = t1 - t0;
    }
  }
  if (acc == 0x9E3779B9u) out[0] = acc;
}

// FP64-pipe instruction survey (one warp, one scheduler). For each op: N = 0, 1, 2, 4, 8 independent instances after
// the warp idled, then one integer consumer of all results. N = 1 gives the isolated latency, the slope over N the
// issue interval. Shows which FP64 instructions are cut on a GPU, and whether all share one cadence.
// OP: 0 DFMA, 1 DADD, 2 DMUL, 3 min.f64 (DSETP.MIN + selects on Blackwell), 4 F2F.F64.F32, 5 F2F.F32.F64, 6 I2F.F64, 7 F2I.F64, 8 FFMA (reference)
template <int OP>
__device__ __forceinline__ void survey_op(double& x, float& f, int& n, double m, double a, float mf, float af) {
  if (OP == 0) asm volatile("fma.rn.f64 %0, %0, %1, %2;" : "+d"(x) : "d"(m), "d"(a));
  else if (OP == 1) asm volatile("add.rn.f64 %0, %0, %1;" : "+d"(x) : "d"(a));
  else if (OP == 2) asm volatile("mul.rn.f64 %0, %0, %1;" : "+d"(x) : "d"(m));
  else if (OP == 3) asm volatile("min.f64 %0, %0, %1;" : "+d"(x) : "d"(m));
  else if (OP == 4) asm volatile("cvt.f64.f32 %0, %1;" : "=d"(x) : "f"(f));
  else if (OP == 5) asm volatile("cvt.rn.f32.f64 %0, %1;" : "=f"(f) : "d"(x));
  else if (OP == 6) asm volatile("cvt.rn.f64.s32 %0, %1;" : "=d"(x) : "r"(n));
  else if (OP == 7) asm volatile("cvt.rzi.s32.f64 %0, %1;" : "=r"(n) : "d"(x));
  else asm volatile("fma.rn.f32 %0, %0, %1, %2;" : "+f"(f) : "f"(mf), "f"(af));
}
template <int OP, int N>
__global__ void k_survey(long long* out, double s) {
  int lane = threadIdx.x & 31;
  double x[8], m = 1.0 - 1e-15 * s, a = 1e-12 * s; float f[8], mf = 1.0f - 1e-7f * (float)s, af = 1e-6f * (float)s; int n[8];
#pragma unroll
  for (int i = 0; i < 8; i++) { x[i] = 1.5 + 1e-3 * (lane + i) * s; f[i] = 1.25f + 1e-3f * (lane + i); n[i] = lane + 3 * i; }
  unsigned acc = lane;
#pragma unroll 1
  for (int t = 0; t < LAT1_TRIALS; t++) {
    __nanosleep(4000);
    unsigned v, w = acc;
    long long t0 = clock64();
#pragma unroll
    for (int i = 0; i < N; i++) survey_op<OP>(x[i], f[i], n[i], m, a, mf, af);
#pragma unroll
    for (int i = 0; i < N; i++) {
      if (OP == 5 || OP == 8) w ^= __float_as_uint(f[i]);
      else if (OP == 7) w ^= (unsigned)n[i];
      else w ^= (unsigned)__double2hiint(x[i]);
    }
    asm volatile("xor.b32 %0, %1, %2;" : "=r"(v) : "r"(w), "r"(acc));
    long long t1 = clock64();
    acc += v;
    if (lane == 0) out[t] = t1 - t0;
    // conversions overwrite their output, so vary their inputs between trials (outside the timed region);
    // otherwise the compiler hoists them out of the loop
    if (OP >= 4 && OP <= 7) {
      unsigned b = (v >> 3) & 1u;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        if (OP == 4) f[i] = __uint_as_float(__float_as_uint(f[i]) ^ b);
        else if (OP == 6) n[i] ^= (int)b;
        else x[i] = __hiloint2double(__double2hiint(x[i]), __double2loint(x[i]) ^ (int)b);
      }
    }
  }
  if (acc == 0x9E3779B9u) out[LAT1_TRIALS] = acc;
}

// Burst-length sweep (k_burst): W warps in one block (warp w normally lands on SMSP w % 4), each issuing R rounds of
// BCH independent FP64 chains (DFMA, OP 0) or 8 DMMA accumulator chains (OP 1). Cycles from first issue to the
// last result consumed, per warp. Separates "one narrow FP64 pipe shared by the SM" (the cycles per op stay at the
// single-warp burst spacing for any R, and grow with W) from "a burst allowance, then a lower sustained rate" (the
// spacing jumps after some R even at W = 1). R is a runtime loop so long bursts do not blow up the code.
constexpr int BCH = 16;
template <int OP>
__global__ void k_burst(long long* out, int rounds, double s) {
  int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  double x[BCH], m = 1.0 - 1e-15 * s, a = 1e-12 * s, ma = 1e-6 * (lane % 7) * s, mb = 1e-6 * (lane % 5);
#pragma unroll
  for (int i = 0; i < BCH; i++) x[i] = 1.5 + 1e-3 * (lane + i) * s;
  __syncthreads();
  long long t0 = clock64();
#pragma unroll 1
  for (int r = 0; r < rounds; r++) {
    if (OP == 0) {
#pragma unroll
      for (int i = 0; i < BCH; i++) asm volatile("fma.rn.f64 %0, %0, %1, %2;" : "+d"(x[i]) : "d"(m), "d"(a));
    } else {
#pragma unroll
      for (int i = 0; i < BCH; i += 2) dmma(x[i], x[i + 1], ma, mb, x[i], x[i + 1]);
    }
  }
  unsigned w = 0;
#pragma unroll
  for (int i = 0; i < BCH; i++) w ^= (unsigned)__double2hiint(x[i]);
  unsigned v;
  asm volatile("xor.b32 %0, %1, %2;" : "=r"(v) : "r"(w), "r"((unsigned)lane));
  long long t1 = clock64();
  if (lane == 0) out[warp] = t1 - t0;
  if (v == 0x9E3779B9u) out[64] = v;
}

// DMMA correctness (k_mmacheck): one warp per trial, MACC independent m8n8k4 accumulator chains issued back to back
// (no extra spacing in sm_100 code), `steps` accumulations each, inputs from a counter hash. MODE 0: small integers,
// every product and sum exact in FP64, so any correct unit gives bit-exact results. MODE 1: full-mantissa random
// values in [-1, 1), for error vs a CPU long-double reference and a bit hash to compare GPUs.
// Fragment layout (PTX m8n8k4 f64): A row = lane/4, col = lane%4; B row = lane%4, col = lane/4;
// C/D row = lane/4, cols 2*(lane%4) + {0, 1}.
constexpr int MACC = 4;
__host__ __device__ inline unsigned long long mix64(unsigned long long z) {
  z += 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  return z ^ (z >> 31);
}
// kind: 0 A, 1 B, 2 C. idx: element index in its matrix (A 8x4 row-major, B 4x8 row-major, C 8x8 row-major).
__host__ __device__ inline double mmval(int mode, unsigned long long seed, int trial, int acc, int step, int kind, int idx) {
  unsigned long long h = mix64(seed ^ mix64(((unsigned long long)trial << 32) ^ ((unsigned long long)acc << 24) ^
                                            ((unsigned long long)step << 8) ^ ((unsigned long long)kind << 6) ^ (unsigned long long)idx));
  if (mode == 0) return (double)((int)(h % 17u) - 8);
  return (double)(h >> 11) * 0x1.0p-52 - 1.0;
}
template <int MODE>
__global__ void k_mmacheck(double* out, int steps, unsigned long long seed) {
  int lane = threadIdx.x & 31, trial = blockIdx.x, r = lane >> 2, q = lane & 3;
  double d0[MACC], d1[MACC];
#pragma unroll
  for (int j = 0; j < MACC; j++) { d0[j] = mmval(MODE, seed, trial, j, 0, 2, r * 8 + 2 * q); d1[j] = mmval(MODE, seed, trial, j, 0, 2, r * 8 + 2 * q + 1); }
#pragma unroll 1
  for (int s = 0; s < steps; s++) {
    double a[MACC], b[MACC];
#pragma unroll
    for (int j = 0; j < MACC; j++) { a[j] = mmval(MODE, seed, trial, j, s, 0, r * 4 + q); b[j] = mmval(MODE, seed, trial, j, s, 1, q * 8 + r); }
#pragma unroll
    for (int j = 0; j < MACC; j++) dmma(d0[j], d1[j], a[j], b[j], d0[j], d1[j]);
  }
#pragma unroll
  for (int j = 0; j < MACC; j++) {
    size_t o = (((size_t)trial * MACC + j) * 32 + lane) * 2;
    out[o] = d0[j]; out[o + 1] = d1[j];
  }
}

// ---------------------------------------------------------------- memory kernels (no FP64 arithmetic)
// `passes` repeats the sweep inside the kernel so small (cache-resident) sizes are not launch-dominated.
__global__ void k_copy(const uint4* __restrict__ a, uint4* __restrict__ b, size_t n, int passes) {
  for (int p = 0; p < passes; p++)
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) b[i] = a[i];
}
__global__ void k_read(const uint4* __restrict__ a, size_t n, int passes, unsigned* sink) {
  unsigned r = 0;
  for (int p = 0; p < passes; p++)
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) { uint4 v = a[i]; r ^= v.x ^ v.y ^ v.z ^ v.w ^ p; }
  if (r == 0x9E3779B9u) sink[0] = r;
}
__global__ void k_write(uint4* __restrict__ b, size_t n, int passes, unsigned s) {
  for (int p = 0; p < passes; p++)
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) b[i] = make_uint4(s, s + p, s, (unsigned)i);
}

// ---------------------------------------------------------------- lane-counting kernel
// Counts arithmetic instructions issued per cycle per SM, using on-device clock64() so the result is independent of
// the (boost) clock. With high ILP (CH chains) and full occupancy, instructions/cycle on one SM saturates at the
// number of pipes of that kind. This distinguishes "physically fewer FP64 units" (low issue/cycle) from a throughput
// throttle on a full unit (same issue/cycle, lower clock). op: 0 dfma, 1 ffma, 2 dadd, 3 dmma (warp-level).
// OP 4 (dfma_const) is the pilot form of dfma: compile-time FMA constants, which the compiler re-materializes inside
// the loop (the addend register is rewritten every iteration and the multiplier comes from a uniform register).
// OP 0-2 take the constants from a kernel argument, like k_f64, so they sit in loop-invariant registers.
template <int OP>
__global__ void k_lanes(unsigned* sm_of_block, long long* cyc, double* sink, long iters, double s) {
  if (threadIdx.x == 0) sm_of_block[blockIdx.x] = smid();
  double xd[CH]; float xf[CH]; double mc0[MCH], mc1[MCH];
#pragma unroll
  for (int c = 0; c < CH; c++) { xd[c] = 1.0 + 1e-3 * (threadIdx.x + c); xf[c] = 1.0f + 1e-3f * (threadIdx.x + c); }
#pragma unroll
  for (int c = 0; c < MCH; c++) { mc0[c] = c; mc1[c] = -c; }
  const double md = OP == 4 ? 1.0 - 1e-12 : 1.0 - 1e-12 * s, ad = OP == 4 ? 1e-9 : 1e-9 * s;
  const double ma = 1e-6 * (threadIdx.x % 7), mb = 1e-6 * (threadIdx.x % 5);
  const float mf = 1.0f - 1e-7f * (float)s, af = 1e-6f * (float)s;
  __syncthreads();
  long long t0 = clock64();
#pragma unroll 4
  for (long i = 0; i < iters; i++) {
#pragma unroll
    for (int c = 0; c < (OP == 3 ? MCH : CH); c++) {
      if (OP == 0 || OP == 4) xd[c] = fma(xd[c], md, ad);
      else if (OP == 1) xf[c] = fmaf(xf[c], mf, af);
      else if (OP == 2) xd[c] = xd[c] + ad;
      else dmma(mc0[c], mc1[c], ma, mb, mc0[c], mc1[c]);
    }
  }
  long long t1 = clock64();
  if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;   // all threads start together (syncthreads), so this is the block span
  double r = 0; float rf = 0;
#pragma unroll
  for (int c = 0; c < CH; c++) { r += xd[c]; rf += xf[c]; }
#pragma unroll
  for (int c = 0; c < MCH; c++) r += mc0[c] + mc1[c];
  if (r + rf == -12345.678) sink[blockIdx.x] = r;
}


// ---------------------------------------------------------------- sustained rate of non-arithmetic FP64-pipe ops
// One block per SM, CH independent chains per thread; instructions issued per cycle per SM (clock64 span), as lanes.
// The ncu app model needs the per-SM throughput of the FP64-pipe ops that are not DFMA/DADD/DMUL.
// OP: 0 DFMA (reference), 1 DADD (reference), 2 F2F round trip (cvt.f64.f32 + cvt.rn.f32.f64: 2 ops),
//     3 I2F/F2I round trip (cvt.rn.f64.s32 + cvt.rzi.s32.f64: 2 ops), 4 min.f64, 5 setp.lt.f64 + selp (1 FP64 op).
template <int OP>
__global__ void k_cvtrate(unsigned* sm_of_block, long long* cyc, double* sink, long iters, double s) {
  if (threadIdx.x == 0) sm_of_block[blockIdx.x] = smid();
  double xd[CH]; float xf[CH]; int xn[CH]; unsigned acc = 0;
#pragma unroll
  for (int c = 0; c < CH; c++) { xd[c] = 1.0 + 1e-3 * (threadIdx.x + c); xf[c] = 1.0f + 1e-3f * (threadIdx.x + c); xn[c] = threadIdx.x + c; }
  const double md = 1.0 - 1e-12 * s, ad = 1e-9 * s, th = 1.0 + 0.5 * s;
  __syncthreads();
  long long t0 = clock64();
#pragma unroll 2
  for (long i = 0; i < iters; i++) {
#pragma unroll
    for (int c = 0; c < CH; c++) {
      if (OP == 0) asm volatile("fma.rn.f64 %0, %0, %1, %2;" : "+d"(xd[c]) : "d"(md), "d"(ad));
      else if (OP == 1) asm volatile("add.rn.f64 %0, %0, %1;" : "+d"(xd[c]) : "d"(ad));
      else if (OP == 2) { double t; asm volatile("cvt.f64.f32 %0, %1;" : "=d"(t) : "f"(xf[c])); asm volatile("cvt.rn.f32.f64 %0, %1;" : "=f"(xf[c]) : "d"(t)); }
      else if (OP == 3) { double t; asm volatile("cvt.rn.f64.s32 %0, %1;" : "=d"(t) : "r"(xn[c])); asm volatile("cvt.rzi.s32.f64 %0, %1;" : "=r"(xn[c]) : "d"(t)); }
      else if (OP == 4) asm volatile("min.f64 %0, %0, %1;" : "+d"(xd[c]) : "d"(md));
      else { unsigned b; asm volatile("{ .reg .pred p; setp.lt.f64 p, %1, %2; selp.u32 %0, 1, 0, p; }" : "=r"(b) : "d"(xd[c]), "d"(th)); acc += b; }
    }
  }
  long long t1 = clock64();
  if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
  double r = acc; 
#pragma unroll
  for (int c = 0; c < CH; c++) r += xd[c] + xf[c] + xn[c];
  if (r == -12345.678) sink[blockIdx.x] = r;
}


// ---------------------------------------------------------------- SFU (MUFU) and math-library functions
// One chain step = one special-function instruction (OP < 20) or one math-library call (OP >= 20). Each step maps
// the value back into a bounded range so the chain never reaches inf/NaN (MUFU timing is assumed data-independent,
// but this keeps it honest). Negation/abs are operand modifiers that ptxas folds into MUFU (checked in SASS).
// sin/cos.approx carry one FMUL (x * 1/2pi) on the FMA pipe since Volta. Packed f16x2/bf16x2 steps are 2 element ops.
// x: f32 state, h: packed 16-bit state, d: f64 state.
// Software (FMA-pipe only, no MUFU) versions of the SFU functions, to measure what an SFU op is worth in FLOPs.
// ex2: Cody-Waite split x = j + f with the 1.5*2^23 rounding trick, polynomial for 2^f on [-0.5, 0.5], exponent
// added as an integer. Degree 6 ~ MUFU.EX2 accuracy (2^-22); degree 3 ~ bf16 accuracy (the FlashAttention-4 trick).
__device__ __forceinline__ float sw_ex2(float x) {
  x = fminf(fmaxf(x, -125.f), 125.f);
  float t = x + 12582912.f, j = t - 12582912.f, f = x - j;
  float p = 1.5403530393381606e-4f;
  p = fmaf(p, f, 1.3333558146428443e-3f); p = fmaf(p, f, 9.6181291076284772e-3f); p = fmaf(p, f, 5.5504108664821580e-2f);
  p = fmaf(p, f, 2.4022650695910071e-1f); p = fmaf(p, f, 6.9314718055994531e-1f); p = fmaf(p, f, 1.0f);
  return __int_as_float(__float_as_int(p) + ((__float_as_int(t) - 0x4B400000) << 23));
}
__device__ __forceinline__ float sw_ex2_lo(float x) {
  x = fminf(fmaxf(x, -125.f), 125.f);
  float t = x + 12582912.f, j = t - 12582912.f, f = x - j;
  float p = 5.5504108664821580e-2f;
  p = fmaf(p, f, 2.4022650695910071e-1f); p = fmaf(p, f, 6.9314718055994531e-1f); p = fmaf(p, f, 1.0f);
  return __int_as_float(__float_as_int(p) + ((__float_as_int(t) - 0x4B400000) << 23));
}
// rcp: integer seed + 3 Newton steps (2 FFMA each). rsqrt: integer seed + 3 Newton steps (x > 0; 2 steps give only ~18 bits).
__device__ __forceinline__ float sw_rcp(float a) {
  float y = __int_as_float(0x7EF311C3 - __float_as_int(a));
#pragma unroll
  for (int k = 0; k < 3; k++) { float e = fmaf(-a, y, 1.0f); y = fmaf(y, e, y); }
  return y;
}
__device__ __forceinline__ float sw_rsqrt(float x) {
  float h = 0.5f * x, y = __int_as_float(0x5F375A86 - (__float_as_int(x) >> 1));
#pragma unroll
  for (int k = 0; k < 3; k++) y = y * fmaf(-h, y * y, 1.5f);
  return y;
}
// sin: quadrant reduction (x * 2/pi, two-constant Cody-Waite), Taylor sin deg 7 / cos deg 8 on [-pi/4, pi/4], select.
__device__ __forceinline__ float sw_sin(float x) {
  float t = fmaf(x, 0.63661977236758134f, 12582912.f), j = t - 12582912.f; int q = __float_as_int(t);
  float r = fmaf(-j, 1.5707963705062866f, x); r = fmaf(-j, -4.3711390001862412e-08f, r);
  float r2 = r * r;
  float ps = fmaf(r2, -1.9841269841269841e-4f, 8.3333333333333332e-3f); ps = fmaf(r2, ps, -0.16666666666666666f);
  float s = fmaf(r * r2, ps, r);
  float pc = fmaf(r2, 2.4801587301587302e-5f, -1.3888888888888889e-3f); pc = fmaf(r2, pc, 4.1666666666666664e-2f);
  pc = fmaf(r2, pc, -0.5f); float c = fmaf(r2, pc, 1.0f);
  float v = (q & 1) ? c : s;
  return (q & 2) ? -v : v;
}
__device__ __forceinline__ float hw_ex2(float x) { float y; asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float hw_rcp(float x) { float y; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float hw_rsqrt(float x) { float y; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }
__device__ __forceinline__ float hw_sin(float x) { float y; asm("sin.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x)); return y; }

template <int OP> __device__ __forceinline__ void sfu_step(float& x, unsigned& h, double& d) {
  if (OP == 0) asm volatile("{ .reg .f32 t; neg.f32 t, %0; ex2.approx.ftz.f32 %0, t; }" : "+f"(x));
  else if (OP == 1) asm volatile("{ .reg .f32 t; neg.f32 t, %0; ex2.approx.f32 %0, t; }" : "+f"(x));
  else if (OP == 2) asm volatile("{ .reg .b32 t; neg.f16x2 t, %0; ex2.approx.f16x2 %0, t; }" : "+r"(h));
  else if (OP == 3) asm volatile("{ .reg .b32 t; neg.bf16x2 t, %0; ex2.approx.ftz.bf16x2 %0, t; }" : "+r"(h));
  else if (OP == 4) asm volatile("{ .reg .f32 t; abs.f32 t, %0; lg2.approx.ftz.f32 %0, t; }" : "+f"(x));
  else if (OP == 5) asm volatile("sin.approx.ftz.f32 %0, %0;" : "+f"(x));
  else if (OP == 6) asm volatile("cos.approx.ftz.f32 %0, %0;" : "+f"(x));
  else if (OP == 7) asm volatile("{ .reg .f32 t; abs.f32 t, %0; rsqrt.approx.ftz.f32 %0, t; }" : "+f"(x));
  else if (OP == 8) asm volatile("{ .reg .f32 t; add.f32 t, %0, 0f3F800000; rcp.approx.ftz.f32 %0, t; }" : "+f"(x));  // rcp(rcp(x)) is folded by ptxas
  else if (OP == 9) asm volatile("{ .reg .f32 t; abs.f32 t, %0; sqrt.approx.ftz.f32 %0, t; }" : "+f"(x));
  else if (OP == 10) asm volatile("tanh.approx.f32 %0, %0;" : "+f"(x));
  else if (OP == 11) asm volatile("rcp.approx.ftz.f64 %0, %0;" : "+d"(d));
  else if (OP == 12) asm volatile("{ .reg .f64 t; abs.f64 t, %0; rsqrt.approx.ftz.f64 %0, t; }" : "+d"(d));
  else if (OP == 20) x = expf(-x);
  else if (OP == 21) x = __expf(-x);
  else if (OP == 22) x = sinf(x);
  else if (OP == 23) x = __sinf(x);
  else if (OP == 24) x = logf(x + 2.0f);
  else if (OP == 25) x = 1.0f / (x + 1.0f);
  else if (OP == 26) d = exp(-d);
  else if (OP == 27) d = sin(d);
  else if (OP == 28) d = log(d + 2.0);
  else if (OP == 29) d = sqrt(d + 1.0);
  else if (OP == 30) d = 1.0 / (d + 1.0);
  else if (OP == 31) d = rsqrt(d + 1.0);
  else if (OP == 40) x = sw_ex2(-x);
  else if (OP == 41) x = sw_ex2_lo(-x);
  else if (OP == 42) x = sw_rcp(x);
  else if (OP == 43) x = sw_rsqrt(x);
  else if (OP == 44) x = sw_sin(x);
}
template <int OP> __device__ __forceinline__ unsigned sfu_h0() { return OP == 3 ? 0x3F003F00u : 0x38003800u; }  // 0.5, 0.5

template <int OP>
__global__ void k_sfu(unsigned* sm_of_block, long long* cyc, double* sink, long iters, float s) {
  if (threadIdx.x == 0) sm_of_block[blockIdx.x] = smid();
  float x[CH]; unsigned h[CH]; double d[CH];
#pragma unroll
  for (int c = 0; c < CH; c++) { x[c] = 0.5f + 1e-4f * s * (threadIdx.x + c); h[c] = sfu_h0<OP>() + c; d[c] = 0.5 + 1e-4 * s * (threadIdx.x + c); }
  __syncthreads();
  long long t0 = clock64();
#pragma unroll 2
  for (long i = 0; i < iters; i++) {
#pragma unroll
    for (int c = 0; c < CH; c++) sfu_step<OP>(x[c], h[c], d[c]);
  }
  long long t1 = clock64();
  if (threadIdx.x == 0) cyc[blockIdx.x] = t1 - t0;
  double r = 0;
#pragma unroll
  for (int c = 0; c < CH; c++) r += x[c] + h[c] + d[c];
  if (r == -12345.678) sink[blockIdx.x] = r;
}


// Accuracy of hardware approximations vs the software versions: F selects the function, inputs are a host grid.
template <int F> __device__ __forceinline__ float sfu_eval(float v) {
  if (F == 0) return hw_ex2(v); if (F == 1) return sw_ex2(v); if (F == 2) return sw_ex2_lo(v);
  if (F == 3) return hw_rcp(v); if (F == 4) return sw_rcp(v); if (F == 5) return hw_rsqrt(v); if (F == 6) return sw_rsqrt(v);
  if (F == 7) return hw_sin(v); return sw_sin(v);
}
template <int F> __global__ void k_sfuacc(const float* in, float* out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) out[i] = sfu_eval<F>(in[i]);
}

// Dependent-issue latency: one warp, one chain; cycles per step from clock64 around the loop.
template <int OP>
__global__ void k_sfulat(long long* out, double* sink, long iters, float s) {
  float x = 0.5f + 1e-4f * s * threadIdx.x; unsigned h = sfu_h0<OP>(); double d = 0.5 + 1e-4 * s * threadIdx.x;
  __syncwarp();
  long long t0 = clock64();
  for (long i = 0; i < iters; i++) sfu_step<OP>(x, h, d);
  long long t1 = clock64();
  if (threadIdx.x == 0) out[0] = t1 - t0;
  if (x + h + d == -12345.678) sink[0] = x;
}

// ---------------------------------------------------------------- harness
static const char* KNOWN[] = {"dfma", "dadd", "dmul", "ffma", "dmma", "imma", "lat", "latmask", "scale", "tpb", "lanes", "lat1", "survey", "burst", "mmacheck", "mem", "cvtrate", "sfu"};
struct Opt {
  std::vector<std::string> tests{"dfma", "dadd", "dmma", "imma", "ffma", "lat", "lanes", "mem"};
  int reps = 5, device = 0, sms = 0; double rep_ms = 500, warmup_s = 2; long long mem_max_mb = 8192; std::string out, tag;
};

template <class F> static std::vector<double> timed(F launch, int reps) {
  cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  std::vector<double> t;
  for (int r = 0; r < reps; r++) { CK(cudaEventRecord(a)); launch(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); float ms; CK(cudaEventElapsedTime(&ms, a, b)); t.push_back(ms); }
  CK(cudaGetLastError()); CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b)); return t;
}

// nsm blocks of `threads` threads; one block per SM is forced by requesting more than half of the SM's shared memory.
static void throughput(const std::string& test, int nsm, int threads, const Opt& o, const cudaDeviceProp& p) {
  double* sink; unsigned* sm_of; CK(cudaMalloc(&sink, 1 << 16)); CK(cudaMalloc(&sm_of, nsm * sizeof(unsigned)));
  size_t smem = p.sharedMemPerBlockOptin;
  if (2 * smem <= p.sharedMemPerMultiprocessor) { fprintf(stderr, "cannot force one block per SM (smem %zu of %zu)\n", smem, p.sharedMemPerMultiprocessor); exit(5); }
  auto set = [&](const void* k) { CK(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem)); };
  double per_iter = 0;  // flop (or op) per thread per loop iteration
  long iters = 1 << 12;
  auto launch = [&](long it) {
    if (test == "dfma") k_f64<0><<<nsm, threads, smem>>>(sink, sm_of, it, 1.0);
    else if (test == "dadd") k_f64<1><<<nsm, threads, smem>>>(sink, sm_of, it, 1.0);
    else if (test == "dmul") k_f64<2><<<nsm, threads, smem>>>(sink, sm_of, it, 1.0);
    else if (test == "ffma") k_ffma<<<nsm, threads, smem>>>((float*)sink, sm_of, it, 1.0f);
    else if (test == "dmma") k_dmma<<<nsm, threads, smem>>>(sink, sm_of, it, 1.0);
    else k_imma<<<nsm, threads, smem>>>((int*)sink, sm_of, it, 3u);
  };
  if (test == "dfma") { set((const void*)k_f64<0>); per_iter = 2.0 * CH; }
  else if (test == "dadd") { set((const void*)k_f64<1>); per_iter = 1.0 * CH; }
  else if (test == "dmul") { set((const void*)k_f64<2>); per_iter = 1.0 * CH; }
  else if (test == "ffma") { set((const void*)k_ffma); per_iter = 2.0 * CH; }
  else if (test == "dmma") { set((const void*)k_dmma); per_iter = 512.0 * MCH / 32.0; }
  else { set((const void*)k_imma); per_iter = 8192.0 * MCH / 32.0; }
  // calibrate: grow iters until one launch takes >= rep_ms; then warm up for warmup_s
  for (;;) { auto t = timed([&] { launch(iters); }, 1); if (t[0] >= o.rep_ms || iters > (1L << 40)) break; iters = (long)(iters * std::max(2.0, 1.2 * o.rep_ms / std::max(t[0], 1e-3))); }
  auto w0 = std::chrono::steady_clock::now();
  while (std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count() < o.warmup_s) { launch(iters); CK(cudaDeviceSynchronize()); }
  auto t = timed([&] { launch(iters); }, o.reps);
  std::vector<unsigned> ids(nsm); CK(cudaMemcpy(ids.data(), sm_of, nsm * sizeof(unsigned), cudaMemcpyDeviceToHost));
  std::set<unsigned> distinct(ids.begin(), ids.end());
  double ms = median(t), ops = per_iter * iters * threads * (double)nsm;
  emit("\"test\":\"" + test + "\",\"active_sms\":" + std::to_string(nsm) + ",\"distinct_sms\":" + std::to_string(distinct.size()) +
       ",\"threads_per_block\":" + std::to_string(threads) + ",\"iters\":" + std::to_string(iters) + ",\"ms_median\":" + jn(ms) +
       ",\"tflops\":" + jn(ops / ms / 1e9) + ",\"gflops_per_sm\":" + jn(ops / ms / 1e6 / nsm) + (test == "imma" ? ",\"unit\":\"TOPS\"" : ""));
  CK(cudaFree(sink)); CK(cudaFree(sm_of));
}

// Sustained FP64-pipe op rate per SM for conversions, min and compare, against DFMA/DADD (kernel k_cvtrate).
static void cvtrate(const Opt& o, const cudaDeviceProp& p) {
  int nsm = o.sms > 0 ? std::min(o.sms, p.multiProcessorCount) : p.multiProcessorCount;
  size_t smem = p.sharedMemPerBlockOptin;
  if (2 * smem <= p.sharedMemPerMultiprocessor) { fprintf(stderr, "cannot force one block per SM\n"); exit(5); }
  unsigned* sm_of; long long* cyc; double* sink;
  CK(cudaMalloc(&sm_of, nsm * sizeof(unsigned))); CK(cudaMalloc(&cyc, nsm * sizeof(long long))); CK(cudaMalloc(&sink, nsm * sizeof(double)));
  struct OpDef { const char* name; double ops; const void* fn; };
  OpDef ops[] = {{"dfma", 1, (const void*)k_cvtrate<0>}, {"dadd", 1, (const void*)k_cvtrate<1>}, {"f2f_roundtrip", 2, (const void*)k_cvtrate<2>},
                 {"i2f_f2i_roundtrip", 2, (const void*)k_cvtrate<3>}, {"min_f64", 1, (const void*)k_cvtrate<4>}, {"setp_f64", 1, (const void*)k_cvtrate<5>}};
  for (int k = 0; k < 6; k++) {
    auto& op = ops[k];
    CK(cudaFuncSetAttribute(op.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    for (int threads : {256, 1024}) {
      auto launch = [&](long it) {
        switch (k) {
          case 0: k_cvtrate<0><<<nsm, threads, smem>>>(sm_of, cyc, sink, it, 1.0); break;
          case 1: k_cvtrate<1><<<nsm, threads, smem>>>(sm_of, cyc, sink, it, 1.0); break;
          case 2: k_cvtrate<2><<<nsm, threads, smem>>>(sm_of, cyc, sink, it, 1.0); break;
          case 3: k_cvtrate<3><<<nsm, threads, smem>>>(sm_of, cyc, sink, it, 1.0); break;
          case 4: k_cvtrate<4><<<nsm, threads, smem>>>(sm_of, cyc, sink, it, 1.0); break;
          default: k_cvtrate<5><<<nsm, threads, smem>>>(sm_of, cyc, sink, it, 1.0);
        }
      };
      long iters = 1 << 10;
      for (;;) { auto tt = timed([&] { launch(iters); }, 1); if (tt[0] >= o.rep_ms / 4 || iters > (1L << 36)) break; iters = (long)(iters * std::max(2.0, 1.2 * o.rep_ms / 4 / std::max(tt[0], 1e-3))); }
      auto t = timed([&] { launch(iters); }, o.reps);
      std::vector<long long> cv(nsm); CK(cudaMemcpy(cv.data(), cyc, nsm * sizeof(long long), cudaMemcpyDeviceToHost));
      double per_block = op.ops * CH * (double)iters * threads;
      std::vector<double> ipc; for (int b = 0; b < nsm; b++) if (cv[b] > 0) ipc.push_back(per_block / (double)cv[b]);
      double r = median(ipc);
      emit("\"test\":\"cvtrate\",\"op\":\"" + std::string(op.name) + "\",\"threads_per_block\":" + std::to_string(threads) +
           ",\"active_sms\":" + std::to_string(nsm) + ",\"iters\":" + std::to_string(iters) + ",\"ms_median\":" + jn(median(t)) +
           ",\"fp64pipe_thread_ops_per_cycle_per_sm\":" + jn(r) + ",\"cycles_per_warp_inst_per_sm\":" + jn(32.0 / r));
    }
  }
  CK(cudaFree(sm_of)); CK(cudaFree(cyc)); CK(cudaFree(sink));
}

// sfu: per op, throughput with one block per SM (256 and 1024 threads, CH chains per thread) and single-warp
// dependent latency. Reports element ops per cycle per SM (clock64), chip rate (Gops/s from wall time) and latency.
static void sfu(const Opt& o, const cudaDeviceProp& p) {
  int nsm = o.sms > 0 ? std::min(o.sms, p.multiProcessorCount) : p.multiProcessorCount;
  size_t smem = p.sharedMemPerBlockOptin;
  if (2 * smem <= p.sharedMemPerMultiprocessor) { fprintf(stderr, "cannot force one block per SM\n"); exit(5); }
  unsigned* sm_of; long long* cyc; double* sink; long long* lat;
  CK(cudaMalloc(&sm_of, nsm * sizeof(unsigned))); CK(cudaMalloc(&cyc, nsm * sizeof(long long))); CK(cudaMalloc(&sink, nsm * sizeof(double))); CK(cudaMalloc(&lat, sizeof(long long)));
  struct OpDef { const char* name; const char* kind; double elems; const void* tp; const void* lt; };
#define SFU_OP(n, k, e, i) {n, k, e, (const void*)k_sfu<i>, (const void*)k_sfulat<i>}
  OpDef ops[] = {SFU_OP("ex2.approx.ftz.f32", "mufu", 1, 0), SFU_OP("ex2.approx.f32", "mufu", 1, 1), SFU_OP("ex2.approx.f16x2", "mufu", 2, 2),
                 SFU_OP("ex2.approx.ftz.bf16x2", "mufu", 2, 3), SFU_OP("lg2.approx.ftz.f32", "mufu", 1, 4), SFU_OP("sin.approx.ftz.f32", "mufu", 1, 5),
                 SFU_OP("cos.approx.ftz.f32", "mufu", 1, 6), SFU_OP("rsqrt.approx.ftz.f32", "mufu", 1, 7), SFU_OP("rcp.approx.ftz.f32(+1)", "mufu", 1, 8),
                 SFU_OP("sqrt.approx.ftz.f32", "mufu", 1, 9), SFU_OP("tanh.approx.f32", "mufu", 1, 10), SFU_OP("rcp.approx.ftz.f64", "mufu", 1, 11),
                 SFU_OP("rsqrt.approx.ftz.f64", "mufu", 1, 12),
                 SFU_OP("expf", "lib", 1, 20), SFU_OP("__expf", "lib", 1, 21), SFU_OP("sinf", "lib", 1, 22), SFU_OP("__sinf", "lib", 1, 23),
                 SFU_OP("logf", "lib", 1, 24), SFU_OP("fdiv_f32", "lib", 1, 25), SFU_OP("exp_f64", "lib", 1, 26), SFU_OP("sin_f64", "lib", 1, 27),
                 SFU_OP("log_f64", "lib", 1, 28), SFU_OP("sqrt_f64", "lib", 1, 29), SFU_OP("ddiv_f64", "lib", 1, 30), SFU_OP("rsqrt_f64", "lib", 1, 31),
                 SFU_OP("sw_ex2_deg6", "sw", 1, 40), SFU_OP("sw_ex2_deg3", "sw", 1, 41), SFU_OP("sw_rcp_nr3", "sw", 1, 42),
                 SFU_OP("sw_rsqrt_nr3", "sw", 1, 43), SFU_OP("sw_sin_deg7", "sw", 1, 44)};
#undef SFU_OP
  for (auto& op : ops) {
    CK(cudaFuncSetAttribute(op.tp, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    for (int threads : {256, 1024}) {
      long iters = 1 << 8; float s = 1.0f;
      auto launch = [&](long it) { void* a[] = {&sm_of, &cyc, &sink, &it, &s}; CK(cudaLaunchKernel(op.tp, dim3(nsm), dim3(threads), a, smem, 0)); };
      for (;;) { auto tt = timed([&] { launch(iters); }, 1); if (tt[0] >= o.rep_ms / 4 || iters > (1L << 36)) break; iters = (long)(iters * std::max(2.0, 1.2 * o.rep_ms / 4 / std::max(tt[0], 1e-3))); }
      auto t = timed([&] { launch(iters); }, o.reps);
      std::vector<long long> cv(nsm); CK(cudaMemcpy(cv.data(), cyc, nsm * sizeof(long long), cudaMemcpyDeviceToHost));
      double per_block = op.elems * CH * (double)iters * threads;
      std::vector<double> ipc; for (int b = 0; b < nsm; b++) if (cv[b] > 0) ipc.push_back(per_block / (double)cv[b]);
      double r = median(ipc), ms = median(t);
      emit("\"test\":\"sfu\",\"op\":\"" + std::string(op.name) + "\",\"kind\":\"" + op.kind + "\",\"elems_per_step\":" + jn(op.elems) +
           ",\"threads_per_block\":" + std::to_string(threads) + ",\"active_sms\":" + std::to_string(nsm) + ",\"iters\":" + std::to_string(iters) +
           ",\"ms_median\":" + jn(ms) + ",\"elem_ops_per_cycle_per_sm\":" + jn(r) + ",\"warp_steps_per_cycle_per_sm\":" + jn(r / op.elems / 32.0) +
           ",\"chip_gops\":" + jn(per_block * nsm / (ms * 1e6)));
    }
    long it = 1 << 12; float s = 1.0f;
    void* a[] = {&lat, &sink, &it, &s};
    std::vector<double> cy;
    for (int r = 0; r < o.reps; r++) { CK(cudaLaunchKernel(op.lt, dim3(1), dim3(32), a, 0, 0)); CK(cudaDeviceSynchronize()); long long c; CK(cudaMemcpy(&c, lat, sizeof c, cudaMemcpyDeviceToHost)); cy.push_back((double)c / it); }
    emit("\"test\":\"sfu_lat\",\"op\":\"" + std::string(op.name) + "\",\"kind\":\"" + op.kind + "\",\"iters\":" + std::to_string(it) +
         ",\"cycles_per_step\":" + jn(median(cy)));
  }

  // Accuracy: max relative error (absolute for sin) over a grid, vs double-precision host reference.
  {
    struct AccDef { const char* name; const void* fn; int ref; double lo, hi; bool absolute; };
    AccDef acc[] = {{"ex2.approx.ftz.f32", (const void*)k_sfuacc<0>, 0, -20, 20, false}, {"sw_ex2_deg6", (const void*)k_sfuacc<1>, 0, -20, 20, false},
                    {"sw_ex2_deg3", (const void*)k_sfuacc<2>, 0, -20, 20, false}, {"rcp.approx.ftz.f32", (const void*)k_sfuacc<3>, 1, 1e-3, 1e3, false},
                    {"sw_rcp_nr3", (const void*)k_sfuacc<4>, 1, 1e-3, 1e3, false}, {"rsqrt.approx.ftz.f32", (const void*)k_sfuacc<5>, 2, 1e-3, 1e3, false},
                    {"sw_rsqrt_nr3", (const void*)k_sfuacc<6>, 2, 1e-3, 1e3, false}, {"sin.approx.ftz.f32", (const void*)k_sfuacc<7>, 3, -3.14159265, 3.14159265, true},
                    {"sw_sin_deg7", (const void*)k_sfuacc<8>, 3, -3.14159265, 3.14159265, true}, {"sin.approx.ftz.f32_wide", (const void*)k_sfuacc<7>, 3, -100, 100, true},
                    {"sw_sin_deg7_wide", (const void*)k_sfuacc<8>, 3, -100, 100, true}};
    const int n = 1 << 20; std::vector<float> hin(n), hout(n); float *din, *dout;
    CK(cudaMalloc(&din, n * sizeof(float))); CK(cudaMalloc(&dout, n * sizeof(float)));
    for (auto& a : acc) {
      bool geo = (a.ref == 1 || a.ref == 2);
      for (int i = 0; i < n; i++) { double u = (i + 0.5) / n; hin[i] = (float)(geo ? a.lo * std::pow(a.hi / a.lo, u) : a.lo + (a.hi - a.lo) * u); }
      CK(cudaMemcpy(din, hin.data(), n * sizeof(float), cudaMemcpyHostToDevice));
      int nn = n; void* args[] = {&din, &dout, &nn}; CK(cudaLaunchKernel(a.fn, dim3((n + 255) / 256), dim3(256), args, 0, 0));
      CK(cudaMemcpy(hout.data(), dout, n * sizeof(float), cudaMemcpyDeviceToHost));
      double mx = 0;
      for (int i = 0; i < n; i++) {
        double x = hin[i], r = a.ref == 0 ? std::exp2(x) : a.ref == 1 ? 1.0 / x : a.ref == 2 ? 1.0 / std::sqrt(x) : std::sin(x);
        double e = std::fabs(hout[i] - r) / (a.absolute ? 1.0 : std::fabs(r)); if (!(e <= mx)) mx = e;
      }
      emit("\"test\":\"sfu_acc\",\"op\":\"" + std::string(a.name) + "\",\"lo\":" + jn(a.lo) + ",\"hi\":" + jn(a.hi) + ",\"metric\":\"" +
           (a.absolute ? "max_abs_err" : "max_rel_err") + "\",\"err\":" + jn(mx) + ",\"bits\":" + jn(mx > 0 ? -std::log2(mx) : 99));
    }
    CK(cudaFree(din)); CK(cudaFree(dout));
  }
  CK(cudaFree(sm_of)); CK(cudaFree(cyc)); CK(cudaFree(sink)); CK(cudaFree(lat));
}

static void latency(int reps) {
  long long *d, h8[5], h32[5]; CK(cudaMalloc(&d, sizeof h8));
  long iters = 1 << 12; std::vector<double> c[4];
  for (int r = 0; r < reps; r++) {
    k_lat<8><<<1, 32>>>(d, iters, 1.0); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(h8, d, sizeof h8, cudaMemcpyDeviceToHost));
    k_lat<32><<<1, 32>>>(d, iters, 1.0); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(h32, d, sizeof h32, cudaMemcpyDeviceToHost));
    for (int i = 0; i < 4; i++) c[i].push_back((double)(h32[i] - h8[i]) / (24.0 * iters));
  }
  const char* names[4] = {"dfma", "dadd", "ffma", "dmma"};
  for (int i = 0; i < 4; i++) emit("\"test\":\"lat\",\"op\":\"" + std::string(names[i]) + "\",\"cycles_per_op_min\":" + jn(*std::min_element(c[i].begin(), c[i].end())) +
                                   ",\"cycles_per_op_median\":" + jn(median(c[i])));
  CK(cudaFree(d));
}

// Instructions issued per cycle per SM, one block per SM, swept over threads-per-block. On a saturated SM this
// plateaus at the number of pipes of that kind: it tells apart "fewer FP64 units" (low, e.g. ~2) from a clock
// throttle on a full unit (same issue/cycle, lower inferred clock). dmma is reported per warp (and as flop/cycle).
static void lanes(const Opt& o, const cudaDeviceProp& p) {
  int nsm = o.sms > 0 ? std::min(o.sms, p.multiProcessorCount) : p.multiProcessorCount;
  size_t smem = p.sharedMemPerBlockOptin;
  if (2 * smem <= p.sharedMemPerMultiprocessor) { fprintf(stderr, "cannot force one block per SM\n"); exit(5); }
  unsigned* sm_of; long long* cyc; double* sink;
  CK(cudaMalloc(&sm_of, nsm * sizeof(unsigned))); CK(cudaMalloc(&cyc, nsm * sizeof(long long))); CK(cudaMalloc(&sink, nsm * sizeof(double)));
  struct OpDef { const char* name; int op; double per_iter; bool warp; const void* fn; };
  OpDef ops[] = {{"dfma", 0, (double)CH, false, (const void*)k_lanes<0>}, {"ffma", 1, (double)CH, false, (const void*)k_lanes<1>},
                 {"dadd", 2, (double)CH, false, (const void*)k_lanes<2>}, {"dmma", 3, (double)MCH, true, (const void*)k_lanes<3>},
                 {"dfma_const", 4, (double)CH, false, (const void*)k_lanes<4>}};
  for (auto& op : ops) {
    CK(cudaFuncSetAttribute(op.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    for (int threads : {128, 256, 512, 1024}) {
      auto launch = [&](long it) {
        if (op.op == 0) k_lanes<0><<<nsm, threads, smem>>>(sm_of, cyc, sink, it, 1.0);
        else if (op.op == 1) k_lanes<1><<<nsm, threads, smem>>>(sm_of, cyc, sink, it, 1.0);
        else if (op.op == 2) k_lanes<2><<<nsm, threads, smem>>>(sm_of, cyc, sink, it, 1.0);
        else if (op.op == 3) k_lanes<3><<<nsm, threads, smem>>>(sm_of, cyc, sink, it, 1.0);
        else k_lanes<4><<<nsm, threads, smem>>>(sm_of, cyc, sink, it, 1.0);
      };
      long iters = 1 << 12;
      for (;;) { auto tt = timed([&] { launch(iters); }, 1); if (tt[0] >= o.rep_ms || iters > (1L << 38)) break; iters = (long)(iters * std::max(2.0, 1.2 * o.rep_ms / std::max(tt[0], 1e-3))); }
      auto w0 = std::chrono::steady_clock::now();
      while (std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count() < o.warmup_s) { launch(iters); CK(cudaDeviceSynchronize()); }
      auto t = timed([&] { launch(iters); }, o.reps);
      std::vector<long long> cv(nsm); std::vector<unsigned> ids(nsm);
      CK(cudaMemcpy(cv.data(), cyc, nsm * sizeof(long long), cudaMemcpyDeviceToHost));
      CK(cudaMemcpy(ids.data(), sm_of, nsm * sizeof(unsigned), cudaMemcpyDeviceToHost));
      std::set<unsigned> distinct(ids.begin(), ids.end());
      double instr_per_block = op.per_iter * iters * (op.warp ? threads / 32.0 : (double)threads);  // warp-level instrs for dmma
      std::vector<double> ipc, cc; for (int b = 0; b < nsm; b++) if (cv[b] > 0) { ipc.push_back(instr_per_block / (double)cv[b]); cc.push_back((double)cv[b]); }
      double med_ipc = median(ipc), med_cyc = median(cc), ghz = med_cyc / (median(t) * 1e6);
      std::string extra = op.warp ? ",\"flop_per_cycle_per_sm\":" + jn(512.0 * med_ipc) : "";
      emit("\"test\":\"lanes\",\"op\":\"" + std::string(op.name) + "\",\"threads_per_block\":" + std::to_string(threads) +
           ",\"active_sms\":" + std::to_string(nsm) + ",\"distinct_sms\":" + std::to_string(distinct.size()) + ",\"iters\":" + std::to_string(iters) +
           ",\"issued_per_cycle_per_sm\":" + jn(med_ipc) + ",\"inferred_clock_ghz\":" + jn(ghz) + extra +
           (op.warp ? ",\"unit\":\"warp_mma\"" : ",\"unit\":\"scalar_fma\""));
    }
  }
  CK(cudaFree(sm_of)); CK(cudaFree(cyc)); CK(cudaFree(sink));
}

static void latmask(int reps) {
  long long *d, h8[3], h32[3]; CK(cudaMalloc(&d, sizeof h8));
  long iters = 1 << 11;
  for (int k : {1, 2, 4, 8, 16, 32}) {
    std::vector<double> c[2];
    for (int r = 0; r < reps; r++) {
      k_latmask<8><<<1, 32>>>(d, iters, k, 1.0); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(h8, d, sizeof h8, cudaMemcpyDeviceToHost));
      k_latmask<32><<<1, 32>>>(d, iters, k, 1.0); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(h32, d, sizeof h32, cudaMemcpyDeviceToHost));
      for (int i = 0; i < 2; i++) c[i].push_back((double)(h32[i] - h8[i]) / (24.0 * iters));
    }
    const char* names[2] = {"dfma", "ffma"};
    for (int i = 0; i < 2; i++) emit("\"test\":\"latmask\",\"op\":\"" + std::string(names[i]) + "\",\"active_lanes\":" + std::to_string(k) +
                                     ",\"cycles_per_op_min\":" + jn(*std::min_element(c[i].begin(), c[i].end())) + ",\"cycles_per_op_median\":" + jn(median(c[i])));
  }
  CK(cudaFree(d));
}

// Isolated-op latency (k_lat1): cycles from issue of N independent ops to the first dependent integer instruction,
// minus the N = 0 overhead. Reported for all 32 lanes and for one active lane.
static void lat1(int reps) {
  long long *d, h[LAT1_TRIALS + 1]; CK(cudaMalloc(&d, sizeof h));
  using K = void (*)(long long*, int, double);
  struct L { const char* op; K f[4]; } ops[] = {
      {"dfma", {k_lat1<0, 0>, k_lat1<0, 1>, k_lat1<0, 2>, k_lat1<0, 4>}},
      {"ffma", {k_lat1<1, 0>, k_lat1<1, 1>, k_lat1<1, 2>, k_lat1<1, 4>}},
      {"dmma", {k_lat1<2, 0>, k_lat1<2, 1>, k_lat1<2, 2>, k_lat1<2, 4>}}};
  const int Ns[4] = {0, 1, 2, 4};
  double ovh = -1;
  for (auto& o : ops)
    for (int k : {32, 1}) {
      if (k < 32 && std::string(o.op) == "dmma") continue;   // mma.sync.aligned needs the whole warp
      std::vector<double> c[4];
      for (int r = 0; r < std::max(reps, 3); r++)
        for (int j = 0; j < 4; j++) {
          o.f[j]<<<1, 32>>>(d, k, 1.0); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost));
          for (int t = 1; t < LAT1_TRIALS; t++) c[j].push_back((double)h[t]);   // trial 0 dropped (cold i-cache)
        }
      double base = *std::min_element(c[0].begin(), c[0].end());
      for (int j = 1; j < 4; j++)
        emit("\"test\":\"lat1\",\"op\":\"" + std::string(o.op) + "\",\"n_ops\":" + std::to_string(Ns[j]) + ",\"active_lanes\":" + std::to_string(k) +
             ",\"overhead_cycles\":" + jn(base) + ",\"cycles_min\":" + jn(*std::min_element(c[j].begin(), c[j].end()) - base) +
             ",\"cycles_median\":" + jn(median(c[j]) - base));
      if (ovh < 0) ovh = base;
    }
  // recovery after a result (k_lat1gap); the N = 0 overhead above is subtracted
  {
    long long *g, hg[NGAPS * LAT1_TRIALS]; CK(cudaMalloc(&g, sizeof hg));
    struct G { const char* op; void (*f)(long long*, double); } gops[] = {{"dfma", k_lat1gap<0>}, {"dmma", k_lat1gap<2>}};
    for (auto& o : gops) {
      std::vector<double> c[NGAPS];
      for (int r = 0; r < std::max(reps, 3); r++) {
        o.f<<<1, 32>>>(g, 1.0); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(hg, g, sizeof hg, cudaMemcpyDeviceToHost));
        for (int j = 0; j < NGAPS; j++) for (int t = 1; t < LAT1_TRIALS; t++) c[j].push_back((double)hg[j * LAT1_TRIALS + t]);
      }
      for (int j = 0; j < NGAPS; j++)
        emit("\"test\":\"lat1gap\",\"op\":\"" + std::string(o.op) + "\",\"gap_cycles\":" + std::to_string(GAPS[j]) + ",\"overhead_cycles\":" + jn(ovh) +
             ",\"cycles_min\":" + jn(*std::min_element(c[j].begin(), c[j].end()) - ovh) + ",\"cycles_median\":" + jn(median(c[j]) - ovh));
    }
    CK(cudaFree(g));
  }
  CK(cudaFree(d));
}

// FP64-pipe instruction survey (k_survey): isolated latency (N = 1) and issue interval (slope N = 4 -> 8), one warp.
template <int OP> static void survey_one(const char* name, long long* d, int reps, double& ovh) {
  using K = void (*)(long long*, double);
  K f[5] = {k_survey<OP, 0>, k_survey<OP, 1>, k_survey<OP, 2>, k_survey<OP, 4>, k_survey<OP, 8>};
  const int Ns[5] = {0, 1, 2, 4, 8};
  long long h[LAT1_TRIALS + 1]; std::vector<double> c[5];
  for (int r = 0; r < std::max(reps, 3); r++)
    for (int j = 0; j < 5; j++) {
      f[j]<<<1, 32>>>(d, 1.0); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost));
      for (int t = 1; t < LAT1_TRIALS; t++) c[j].push_back((double)h[t]);
    }
  double base = *std::min_element(c[0].begin(), c[0].end()); if (ovh < 0) ovh = base;
  double mn[5]; for (int j = 1; j < 5; j++) mn[j] = *std::min_element(c[j].begin(), c[j].end()) - base;
  std::string per;
  for (int j = 1; j < 5; j++) per += (j > 1 ? "," : "") + std::string("\"") + std::to_string(Ns[j]) + "\":" + jn(mn[j]);
  emit("\"test\":\"survey\",\"op\":\"" + std::string(name) + "\",\"overhead_cycles\":" + jn(base) + ",\"cycles_min_by_n\":{" + per +
       "},\"latency_cycles\":" + jn(mn[1]) + ",\"interval_cycles\":" + jn((mn[4] - mn[3]) / 4.0) + ",\"n8_median\":" + jn(median(c[4]) - base));
}
static void survey(int reps) {
  long long* d; CK(cudaMalloc(&d, (LAT1_TRIALS + 1) * sizeof(long long))); double ovh = -1;
  survey_one<0>("dfma", d, reps, ovh); survey_one<1>("dadd", d, reps, ovh); survey_one<2>("dmul", d, reps, ovh);
  survey_one<3>("dmin", d, reps, ovh); survey_one<4>("f2f_f64_f32", d, reps, ovh); survey_one<5>("f2f_f32_f64", d, reps, ovh);
  survey_one<6>("i2f_f64", d, reps, ovh); survey_one<7>("f2i_f64", d, reps, ovh); survey_one<8>("ffma", d, reps, ovh);
  CK(cudaFree(d));
}

// Burst sweep: per (op, warps), cycles for R rounds (min over trials, slowest warp), plus cycles per warp-instruction
// over the short (R 1 -> 4) and long (R 32 -> 128) ranges.
// DMMA correctness: exact-integer mismatches (must be 0), random-input error vs long double, and an FNV-1a hash of the
// output bits (equal hashes on two GPUs = bit-identical DMMA results).
static void mmacheck() {
  const int trials = 2048, steps = 16; const unsigned long long seed = 0x5EEDB200B300ull;
  size_t n = (size_t)trials * MACC * 64; double* d; CK(cudaMalloc(&d, n * sizeof(double))); std::vector<double> h(n);
  for (int mode = 0; mode < 2; mode++) {
    if (mode == 0) k_mmacheck<0><<<trials, 32>>>(d, steps, seed); else k_mmacheck<1><<<trials, 32>>>(d, steps, seed);
    CK(cudaGetLastError()); CK(cudaDeviceSynchronize()); CK(cudaMemcpy(h.data(), d, n * sizeof(double), cudaMemcpyDeviceToHost));
    long mism = 0; double maxrel = 0; unsigned long long fnv = 0xcbf29ce484222325ull;
    for (int t = 0; t < trials; t++)
      for (int j = 0; j < MACC; j++)
        for (int i = 0; i < 8; i++)
          for (int c = 0; c < 8; c++) {
            long double ref = mmval(mode, seed, t, j, 0, 2, i * 8 + c), mag = fabsl(ref);
            for (int s = 0; s < steps; s++)
              for (int k = 0; k < 4; k++) {
                long double p = (long double)mmval(mode, seed, t, j, s, 0, i * 4 + k) * mmval(mode, seed, t, j, s, 1, k * 8 + c);
                ref += p; mag += fabsl(p);
              }
            int lane = i * 4 + c / 2; double g = h[(((size_t)t * MACC + j) * 32 + lane) * 2 + (c & 1)];
            if (mode == 0 && (long double)g != ref) mism++;
            if (mode == 1) maxrel = std::max(maxrel, (double)(fabsl((long double)g - ref) / mag));
          }
    for (size_t i = 0; i < n; i++) { unsigned long long b; memcpy(&b, &h[i], 8); for (int k = 0; k < 8; k++) { fnv ^= (b >> (8 * k)) & 0xff; fnv *= 0x100000001b3ull; } }
    char hx[17]; snprintf(hx, sizeof hx, "%016llx", fnv);
    emit("\"test\":\"mmacheck\",\"mode\":\"" + std::string(mode == 0 ? "exact_int" : "random") + "\",\"trials\":" + std::to_string(trials) +
         ",\"accumulators\":" + std::to_string(MACC) + ",\"steps\":" + std::to_string(steps) + ",\"values\":" + std::to_string(n) +
         (mode == 0 ? ",\"mismatches\":" + std::to_string(mism) : ",\"max_err_rel_to_sum_abs\":" + jn(maxrel)) + ",\"hash\":\"" + hx + "\"");
  }
  CK(cudaFree(d));
}

static void burst(int reps) {
  long long* d; CK(cudaMalloc(&d, 65 * sizeof(long long)));
  const int Rs[] = {1, 2, 4, 8, 16, 32, 64, 128}; constexpr int NR = 8;
  for (int op = 0; op < 2; op++)
    for (int W : {1, 2, 4, 8}) {
      double mn[NR]; int ops_per_round = op == 0 ? BCH : BCH / 2;
      for (int j = 0; j < NR; j++) {
        std::vector<double> c;
        for (int t = 0; t < std::max(reps, 3) + 1; t++) {
          if (op == 0) k_burst<0><<<1, 32 * W>>>(d, Rs[j], 1.0); else k_burst<1><<<1, 32 * W>>>(d, Rs[j], 1.0);
          CK(cudaDeviceSynchronize()); long long h[8]; CK(cudaMemcpy(h, d, W * sizeof(long long), cudaMemcpyDeviceToHost));
          if (t > 0) c.push_back((double)*std::max_element(h, h + W));   // launch 0 dropped (cold i-cache)
        }
        mn[j] = *std::min_element(c.begin(), c.end());
      }
      std::string per;
      for (int j = 0; j < NR; j++) per += (j ? "," : "") + std::string("\"") + std::to_string(Rs[j] * ops_per_round) + "\":" + jn(mn[j]);
      emit("\"test\":\"burst\",\"op\":\"" + std::string(op == 0 ? "dfma" : "dmma") + "\",\"warps\":" + std::to_string(W) +
           ",\"ops_per_round\":" + std::to_string(ops_per_round) + ",\"cycles_min_by_ops_per_warp\":{" + per +
           "},\"cycles_per_op_short\":" + jn((mn[2] - mn[0]) / (3.0 * ops_per_round)) +
           ",\"cycles_per_op_long\":" + jn((mn[7] - mn[5]) / (96.0 * ops_per_round)));
    }
  CK(cudaFree(d));
}

static void memory(const Opt& o, const cudaDeviceProp& p) {
  size_t maxb = (size_t)o.mem_max_mb << 20; uint4 *a, *b; unsigned* sink;
  CK(cudaMalloc(&a, maxb)); CK(cudaMalloc(&b, maxb)); CK(cudaMalloc(&sink, 64)); CK(cudaMemset(a, 1, maxb));
  int grid = p.multiProcessorCount * 8, threads = 512;
  for (size_t bytes = 1 << 20; bytes <= maxb; bytes *= 2) {
    size_t n = bytes / sizeof(uint4);
    int passes = (int)std::max<size_t>(1, ((size_t)1 << 30) / bytes);  // >= 1 GiB moved per launch
    auto tc = timed([&] { k_copy<<<grid, threads>>>(a, b, n, passes); }, o.reps);
    auto tr = timed([&] { k_read<<<grid, threads>>>(a, n, passes, sink); }, o.reps);
    auto tw = timed([&] { k_write<<<grid, threads>>>(b, n, passes, 7u); }, o.reps);
    auto gbs = [&](double ms, double mult) { return mult * passes * (double)bytes / ms / 1e6; };
    bool l2 = bytes <= 2 * (size_t)p.l2CacheSize, dram = bytes >= 4 * (size_t)p.l2CacheSize;
    emit("\"test\":\"mem\",\"bytes\":" + std::to_string(bytes) + ",\"passes\":" + std::to_string(passes) + ",\"l2_resident\":" + (l2 ? "true" : "false") +
         ",\"dram_regime\":" + (dram ? "true" : "false") + ",\"copy_gbs_stream_2x\":" + jn(gbs(median(tc), 2)) +
         ",\"read_gbs\":" + jn(gbs(median(tr), 1)) + ",\"write_gbs\":" + jn(gbs(median(tw), 1)));
  }
  CK(cudaFree(a)); CK(cudaFree(b)); CK(cudaFree(sink));
}

int main(int argc, char** argv) {
  Opt o;
  for (int i = 1; i < argc; i++) {
    std::string k = argv[i]; auto v = [&] { if (i + 1 >= argc) { fprintf(stderr, "missing value\n"); exit(1); } return std::string(argv[++i]); };
    if (k == "--tests") { o.tests.clear(); std::string s = v(); size_t a = 0; while (a <= s.size()) { size_t b = s.find(',', a); if (b == std::string::npos) b = s.size(); if (b > a) o.tests.push_back(s.substr(a, b - a)); a = b + 1; } }
    else if (k == "--reps") o.reps = std::max(1, atoi(v().c_str()));
    else if (k == "--device") o.device = atoi(v().c_str());
    else if (k == "--sms") o.sms = atoi(v().c_str());
    else if (k == "--rep-ms") o.rep_ms = atof(v().c_str());
    else if (k == "--warmup-s") o.warmup_s = atof(v().c_str());
    else if (k == "--mem-max-mb") o.mem_max_mb = atoll(v().c_str());
    else if (k == "--out") o.out = v();
    else if (k == "--tag") o.tag = v();
    else { fprintf(stderr, "unknown option %s\n", k.c_str()); return 1; }
  }
  for (auto& t : o.tests) { bool ok = false; for (auto* k : KNOWN) ok |= (t == k); if (!ok) { fprintf(stderr, "unknown test %s\n", t.c_str()); return 1; } }
  CK(cudaSetDevice(o.device)); cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, o.device));
  int drv, rt; CK(cudaDriverGetVersion(&drv)); CK(cudaRuntimeGetVersion(&rt));
  if (!o.out.empty()) g_out = fopen(o.out.c_str(), "a");
  g_meta = "\"tool\":\"micro\",\"tag\":\"" + o.tag + "\",\"gpu\":\"" + p.name + "\",\"cc\":\"" + std::to_string(p.major) + "." + std::to_string(p.minor) +
           "\",\"sms\":" + std::to_string(p.multiProcessorCount) + ",\"l2_bytes\":" + std::to_string(p.l2CacheSize) +
           ",\"cuda_driver\":" + std::to_string(drv) + ",\"cuda_runtime\":" + std::to_string(rt);
  { cudaFuncAttributes fa; CK(cudaFuncGetAttributes(&fa, (const void*)k_lat1<0, 1>));
    g_meta += ",\"kernel_binary_version\":" + std::to_string(fa.binaryVersion) + ",\"kernel_ptx_version\":" + std::to_string(fa.ptxVersion); }
  int nsm = o.sms > 0 ? std::min(o.sms, p.multiProcessorCount) : p.multiProcessorCount;
  for (auto& t : o.tests) {
    if (t == "lat") latency(o.reps);
    else if (t == "mem") memory(o, p);
    else if (t == "scale") { for (int s : {1, 2, 4, 8, 16, 32, 64, 96, 128, p.multiProcessorCount}) if (s <= p.multiProcessorCount) { throughput("dfma", s, 1024, o, p); throughput("dmma", s, 1024, o, p); } }
    else if (t == "tpb") { for (int th : {32, 64, 128, 256, 512, 1024}) { throughput("dfma", 1, th, o, p); throughput("dmma", 1, th, o, p); } }
    else if (t == "lanes") lanes(o, p);
    else if (t == "latmask") latmask(o.reps);
    else if (t == "lat1") lat1(o.reps);
    else if (t == "survey") survey(o.reps);
    else if (t == "cvtrate") cvtrate(o, p);
    else if (t == "sfu") sfu(o, p);
    else if (t == "burst") burst(o.reps);
    else if (t == "mmacheck") mmacheck();
    else throughput(t, nsm, 1024, o, p);
  }
  if (g_out) fclose(g_out);
  return 0;
}
