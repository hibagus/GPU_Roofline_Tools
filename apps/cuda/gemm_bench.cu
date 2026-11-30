// gemm_bench: per-precision GEMM throughput + FP64-emulation accuracy on one GPU.
//
// Cases (--cases, comma list):
//   dgemm, dgemm-emu, zgemm, zgemm-emu   cuBLAS FP64 / complex FP64; "-emu" = cuBLAS fixed-point emulation
//   sgemm, sgemm-pedantic                cuBLAS FP32 (default math, and pedantic math)
//   tf32, bf16, fp16, fp8, nvfp4, int8   cuBLASLt tensor-core paths
// Every result is one JSON line (stdout and --out). Run one case family per process (a failing library call in one
// case must not take the others down; the first call of each case is checked and reported, not fatal).
//
// FP64-family cases also report accuracy: entries of C are checked against a double-double reference computed on the
// host from the exact device inputs. --samples S checks an S x S grid of rows/columns (plus the 8 rows of A and 8
// columns of B with the largest magnitude); --samples 0 checks every entry (use n <= 4096).
// Emulation is verified, not assumed: cuBLAS reports the mantissa bits it used (-1 = emulation not used), and the
// library settings are read back. Same --seed for dgemm and dgemm-emu gives identical inputs, so equal c_fingerprint
// values also expose a silent fallback to native.
//
// Example: gemm_bench --cases dgemm,dgemm-emu --sizes 4096,8192,16384 --dist phi --phi 2 --out r.jsonl
#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuComplex.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "GPU_Roofline_Tools/utils/cuda/dd.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLAS status %d at %s:%d\n", (int)s_, __FILE__, __LINE__); exit(3); } } while (0)

static const char* KNOWN[] = {"dgemm", "dgemm-emu", "zgemm", "zgemm-emu", "sgemm", "sgemm-pedantic", "tf32", "bf16", "fp16", "fp8", "nvfp4", "int8"};

// ---------------------------------------------------------------- options
struct Opt {
  std::vector<std::string> cases{"dgemm"};
  std::vector<long> sizes{4096};
  int reps = 5, device = 0, samples = 64;
  double warmup_s = 5.0;              // time-based warm-up: reach steady clocks/power before timing
  double target_ms = 1000.0;          // each timed rep runs enough calls to last about this long
  std::string dist = "uniform";       // uniform | normal | phi
  double phi = 1.0;                   // Ozaki stress: a = (u - 0.5) * exp(phi * n)
  uint64_t seed = 1;
  std::string emu_strategy = "eager"; // default | performant | eager
  std::string mantissa = "dynamic";   // dynamic | fixed
  int max_bits = -1, bit_offset = 0;  // -1: library default
  long ws_mb = -1;                    // cuBLAS/cuBLASLt workspace; default 8192 when any -emu case runs, else 1024
  bool allow_env = false;
  std::string out, tag;
};

static std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> v; size_t a = 0;
  while (a <= s.size()) { size_t b = s.find(',', a); if (b == std::string::npos) b = s.size(); if (b > a) v.push_back(s.substr(a, b - a)); a = b + 1; }
  return v;
}

static Opt parse(int argc, char** argv) {
  Opt o;
  for (int i = 1; i < argc; i++) {
    std::string k = argv[i];
    auto val = [&]() -> std::string { if (i + 1 >= argc) { fprintf(stderr, "missing value for %s\n", k.c_str()); exit(1); } return argv[++i]; };
    if (k == "--cases") o.cases = split(val());
    else if (k == "--sizes") { o.sizes.clear(); for (auto& s : split(val())) o.sizes.push_back(atol(s.c_str())); }
    else if (k == "--reps") o.reps = atoi(val().c_str());
    else if (k == "--warmup-s") o.warmup_s = atof(val().c_str());
    else if (k == "--device") o.device = atoi(val().c_str());
    else if (k == "--samples") o.samples = atoi(val().c_str());
    else if (k == "--target-ms") o.target_ms = atof(val().c_str());
    else if (k == "--dist") o.dist = val();
    else if (k == "--phi") o.phi = atof(val().c_str());
    else if (k == "--seed") o.seed = strtoull(val().c_str(), nullptr, 10);
    else if (k == "--emu-strategy") o.emu_strategy = val();
    else if (k == "--mantissa") o.mantissa = val();
    else if (k == "--max-bits") o.max_bits = atoi(val().c_str());
    else if (k == "--bit-offset") o.bit_offset = atoi(val().c_str());
    else if (k == "--ws-mb") o.ws_mb = atol(val().c_str());
    else if (k == "--allow-env") o.allow_env = true;
    else if (k == "--out") o.out = val();
    else if (k == "--tag") o.tag = val();
    else { fprintf(stderr, "unknown option %s\n", k.c_str()); exit(1); }
  }
  for (auto& c : o.cases) {
    bool ok = false; for (auto* k : KNOWN) ok |= (c == k);
    if (!ok) { fprintf(stderr, "unknown case %s\n", c.c_str()); exit(1); }
  }
  if (o.dist != "uniform" && o.dist != "normal" && o.dist != "phi") { fprintf(stderr, "--dist uniform|normal|phi\n"); exit(1); }
  if (o.reps < 1) o.reps = 1;
  return o;
}

// ---------------------------------------------------------------- deterministic inputs
// Counter-based RNG: value depends only on (seed, i, j), so runs are reproducible on any GPU.
__host__ __device__ inline uint64_t mix64(uint64_t z) {
  z += 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31);
}
__device__ inline double u01(uint64_t h) { return (double)(h >> 11) * (1.0 / 9007199254740992.0); }

// dist: 0 uniform(-0.5,0.5)  1 normal  2 phi (Ozaki): (u-0.5)*exp(phi*n)
__global__ void fill_f64(double* x, long rows, long cols, long ld, uint64_t seed, int dist, double phi) {
  long n = rows * cols;
  for (long t = blockIdx.x * (long)blockDim.x + threadIdx.x; t < n; t += (long)gridDim.x * blockDim.x) {
    long i = t % rows, j = t / rows;
    uint64_t h = mix64(seed ^ mix64((uint64_t)i * 0x100000001B3ull + (uint64_t)j));
    double u = u01(h), v;
    if (dist == 0) v = u - 0.5;
    else {
      double u2 = u01(mix64(h)); if (u2 < 1e-300) u2 = 1e-300;
      double g = sqrt(-2.0 * log(u2)) * cospi(2.0 * u);
      v = (dist == 1) ? g : (u01(mix64(h ^ 0xABCDEFull)) - 0.5) * exp(phi * g);
    }
    x[i + j * ld] = v;
  }
}
// Low-precision operands: full-range random values (realistic switching activity, which matters under a power cap).
// kind: 0 int8 any byte; 1 fp8 e4m3 any byte except NaN (0x7f/0xff); 2 fp4 e2m1 any nibble (no NaN/Inf encodings)
__global__ void fill_bytes(uint8_t* x, size_t n, uint64_t seed, int kind) {
  for (size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x; t < n; t += (size_t)gridDim.x * blockDim.x) {
    uint8_t v = (uint8_t)mix64(seed + t);
    if (kind == 1 && (v & 0x7f) == 0x7f) v ^= 0x01;
    x[t] = v;
  }
}
__global__ void fill_f32(float* x, size_t n, uint64_t seed) {
  for (size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x; t < n; t += (size_t)gridDim.x * blockDim.x)
    x[t] = (float)(2.0 * u01(mix64(seed + t)) - 1.0);
}
__global__ void fill_bf16(__nv_bfloat16* x, size_t n, uint64_t seed) {
  for (size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x; t < n; t += (size_t)gridDim.x * blockDim.x)
    x[t] = __float2bfloat16((float)(2.0 * u01(mix64(seed + t)) - 1.0));
}
__global__ void fill_f16(__half* x, size_t n, uint64_t seed) {
  for (size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x; t < n; t += (size_t)gridDim.x * blockDim.x)
    x[t] = __float2half((float)(2.0 * u01(mix64(seed + t)) - 1.0));
}
// Order-independent fingerprint of a double buffer + count of non-finite values (exponent all ones).
__global__ void fingerprint(const uint64_t* x, size_t n, unsigned long long* acc, unsigned long long* nonfinite) {
  unsigned long long s = 0, nf = 0;
  for (size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x; t < n; t += (size_t)gridDim.x * blockDim.x) {
    uint64_t v = x[t]; s += (unsigned long long)mix64(v ^ mix64(t)); nf += ((v >> 52) & 0x7ff) == 0x7ff;
  }
  atomicAdd(acc, s); if (nf) atomicAdd(nonfinite, nf);
}
// C entries at (ri[a], cj[b]), w doubles per element
__global__ void gather(const double* src, long ld, const int* ri, const int* cj, int nr, int nc, int w, double* dst) {
  long t = blockIdx.x * (long)blockDim.x + threadIdx.x;
  if (t < (long)nr * nc * w) { int c = t % w; long e = t / w; int a = e % nr, b = e / nr; dst[t] = src[((long)ri[a] + (long)cj[b] * ld) * w + c]; }
}
// largest |element| per row of A (M x K) and per column of B (K x N); complex uses |re| + |im|
__global__ void row_absmax(const double* A, long M, long K, int w, double* out) {
  long i = blockIdx.x * (long)blockDim.x + threadIdx.x; if (i >= M) return;
  double m = 0; for (long k = 0; k < K; k++) { double v = 0; for (int c = 0; c < w; c++) v += fabs(A[(i + k * M) * w + c]); m = fmax(m, v); }
  out[i] = m;
}
__global__ void col_absmax(const double* B, long K, long N, int w, double* out) {
  long j = blockIdx.x * (long)blockDim.x + threadIdx.x; if (j >= N) return;
  double m = 0; for (long k = 0; k < K; k++) { double v = 0; for (int c = 0; c < w; c++) v += fabs(B[(k + j * K) * w + c]); m = fmax(m, v); }
  out[j] = m;
}

static void launch_cfg(size_t n, int& grid, int& block) { block = 256; grid = (int)std::min<size_t>((n + block - 1) / block, 65535ul * 8); }

// ---------------------------------------------------------------- timing helper
// Warm up for warmup_s seconds (steady clocks and power), then time reps x inner calls. Very slow calls (> 1 s,
// e.g. native DGEMM on B300) run once per rep, at most 3 reps, and the calibration call counts as the first rep.
template <class F> static std::vector<double> time_it(F call, const Opt& o) {
  cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
  CK(cudaEventRecord(a)); call(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
  float t1; CK(cudaEventElapsedTime(&t1, a, b));
  std::vector<double> per_call;
  if (t1 > 1000.0f) {
    per_call.push_back(t1);
    for (int r = 1; r < std::min(o.reps, 3); r++) {
      CK(cudaEventRecord(a)); call(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
      float ms; CK(cudaEventElapsedTime(&ms, a, b)); per_call.push_back(ms);
    }
  } else {
    auto w0 = std::chrono::steady_clock::now();
    while (std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count() < o.warmup_s) {
      for (int i = 0; i < std::max(1, (int)(200.0 / std::max(t1, 1e-3f))); i++) call();
      CK(cudaDeviceSynchronize());
    }
    CK(cudaEventRecord(a)); call(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&t1, a, b));
    int inner = std::max(1, (int)std::ceil(o.target_ms / std::max(t1, 1e-3f)));
    for (int r = 0; r < o.reps; r++) {
      CK(cudaEventRecord(a)); for (int i = 0; i < inner; i++) call(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b));
      float ms; CK(cudaEventElapsedTime(&ms, a, b)); per_call.push_back(ms / inner);
    }
  }
  CK(cudaGetLastError());
  CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
  return per_call;
}
static double median(std::vector<double> v) { if (v.empty()) return NAN; std::sort(v.begin(), v.end()); size_t n = v.size(); return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]); }
static double vmax(const std::vector<double>& v) { double m = v.empty() ? NAN : v[0]; for (double x : v) m = std::max(m, x); return m; }

// ---------------------------------------------------------------- output
static FILE* g_out = nullptr;
static std::string g_meta;
static void emit(const std::string& body) {
  std::string line = "{" + g_meta + "," + body + "}\n";
  fputs(line.c_str(), stdout); fflush(stdout);
  if (g_out) { fputs(line.c_str(), g_out); fflush(g_out); }
}
static std::string jnum(double v) {
  if (std::isnan(v)) return "\"nan\""; if (std::isinf(v)) return v > 0 ? "\"inf\"" : "\"-inf\"";
  char b[64]; snprintf(b, sizeof b, "%.6g", v); return b;
}
static std::string jstr(const std::string& s) { return "\"" + s + "\""; }
static std::string times_json(const std::vector<double>& t) { std::string s = "["; for (size_t i = 0; i < t.size(); i++) s += (i ? "," : "") + jnum(t[i]); return s + "]"; }
static std::string dims(long M, long N, long K) { return ",\"m\":" + std::to_string(M) + ",\"n\":" + std::to_string(N) + ",\"k\":" + std::to_string(K); }

// ---------------------------------------------------------------- FP64 family (native and emulated)
static void configure_emulation(cublasHandle_t h, const Opt& o, bool emu) {
  CB(cublasSetMathMode(h, emu ? CUBLAS_FP64_EMULATED_FIXEDPOINT_MATH : CUBLAS_DEFAULT_MATH));
  if (!emu) return;
  cublasEmulationStrategy_t st = o.emu_strategy == "performant" ? CUBLAS_EMULATION_STRATEGY_PERFORMANT
                               : o.emu_strategy == "default"    ? CUBLAS_EMULATION_STRATEGY_DEFAULT
                                                                : CUBLAS_EMULATION_STRATEGY_EAGER;
  CB(cublasSetEmulationStrategy(h, st));
  CB(cublasSetFixedPointEmulationMantissaControl(h, o.mantissa == "fixed" ? CUDA_EMULATION_MANTISSA_CONTROL_FIXED : CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC));
  if (o.max_bits > 0) CB(cublasSetFixedPointEmulationMaxMantissaBitCount(h, o.max_bits));
  if (o.bit_offset) CB(cublasSetFixedPointEmulationMantissaBitOffset(h, o.bit_offset));
}
static std::string emulation_readback(cublasHandle_t h) {
  cublasMath_t mm; cublasEmulationStrategy_t st; cudaEmulationMantissaControl mc; int mb = -1, off = 0;
  CB(cublasGetMathMode(h, &mm)); CB(cublasGetEmulationStrategy(h, &st)); CB(cublasGetFixedPointEmulationMantissaControl(h, &mc));
  CB(cublasGetFixedPointEmulationMaxMantissaBitCount(h, &mb)); CB(cublasGetFixedPointEmulationMantissaBitOffset(h, &off));
  return ",\"rb_math_mode\":" + std::to_string((int)mm) + ",\"rb_strategy\":" + std::to_string((int)st) + ",\"rb_mantissa_control\":" +
         std::to_string((int)mc) + ",\"rb_max_bits\":" + std::to_string(mb) + ",\"rb_bit_offset\":" + std::to_string(off);
}

struct Acc { double max_rel = NAN, med_rel = NAN, max_scaled = NAN, med_scaled = NAN, max_mod_rel = NAN; long n = 0, nonfinite = 0; };

// Accuracy on sampled entries (or all entries when o.samples == 0). cplx: arrays hold interleaved (re,im).
static Acc check_accuracy(const double* dA, const double* dB, const double* dC, long M, long N, long K, bool cplx, const Opt& o, uint64_t seed) {
  int w = cplx ? 2 : 1;
  std::vector<int> ri, cj;
  if (o.samples == 0) { for (long i = 0; i < M; i++) ri.push_back((int)i); for (long j = 0; j < N; j++) cj.push_back((int)j); }
  else {
    int nr = std::min<long>(o.samples, M), nc = std::min<long>(o.samples, N);
    for (int a = 0; a < nr; a++) ri.push_back((int)(mix64(seed * 31 + a) % (uint64_t)M));
    for (int b = 0; b < nc; b++) cj.push_back((int)(mix64(seed * 37 + b) % (uint64_t)N));
    // force-include the 8 largest-magnitude rows of A and columns of B (where emulation error concentrates)
    double *dr, *dc; CK(cudaMalloc(&dr, M * 8)); CK(cudaMalloc(&dc, N * 8));
    row_absmax<<<(M + 255) / 256, 256>>>(dA, M, K, w, dr); col_absmax<<<(N + 255) / 256, 256>>>(dB, K, N, w, dc); CK(cudaGetLastError());
    std::vector<double> hr(M), hc(N); CK(cudaMemcpy(hr.data(), dr, M * 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hc.data(), dc, N * 8, cudaMemcpyDeviceToHost));
    CK(cudaFree(dr)); CK(cudaFree(dc));
    std::vector<int> ir(M), ic(N); for (long i = 0; i < M; i++) ir[i] = (int)i; for (long j = 0; j < N; j++) ic[j] = (int)j;
    std::partial_sort(ir.begin(), ir.begin() + std::min<long>(8, M), ir.end(), [&](int x, int y) { return hr[x] > hr[y]; });
    std::partial_sort(ic.begin(), ic.begin() + std::min<long>(8, N), ic.end(), [&](int x, int y) { return hc[x] > hc[y]; });
    for (int t = 0; t < std::min<long>(8, M); t++) ri.push_back(ir[t]);
    for (int t = 0; t < std::min<long>(8, N); t++) cj.push_back(ic[t]);
  }
  int nr = (int)ri.size(), nc = (int)cj.size();
  std::vector<double> hA((size_t)nr * K * w), hB((size_t)K * nc * w), hC((size_t)nr * nc * w);
  for (int a = 0; a < nr; a++)  // row ri[a] of A: K elements with stride M (column-major)
    CK(cudaMemcpy2D(&hA[(size_t)a * K * w], w * sizeof(double), dA + (size_t)ri[a] * w, (size_t)M * w * sizeof(double), w * sizeof(double), K, cudaMemcpyDeviceToHost));
  for (int b = 0; b < nc; b++)  // column cj[b] of B: K contiguous elements
    CK(cudaMemcpy(&hB[(size_t)b * K * w], dB + (size_t)cj[b] * K * w, (size_t)K * w * sizeof(double), cudaMemcpyDeviceToHost));
  { int *dri, *dcj; double* dg;
    CK(cudaMalloc(&dri, nr * 4)); CK(cudaMalloc(&dcj, nc * 4)); CK(cudaMalloc(&dg, hC.size() * 8));
    CK(cudaMemcpy(dri, ri.data(), nr * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dcj, cj.data(), nc * 4, cudaMemcpyHostToDevice));
    long tot = (long)hC.size(); gather<<<(tot + 255) / 256, 256>>>(dC, M, dri, dcj, nr, nc, w, dg); CK(cudaGetLastError());
    CK(cudaMemcpy(hC.data(), dg, hC.size() * 8, cudaMemcpyDeviceToHost)); CK(cudaFree(dri)); CK(cudaFree(dcj)); CK(cudaFree(dg)); }
  size_t ne = (size_t)nr * nc;
  std::vector<double> rel(ne * w, NAN), scl(ne * w, NAN), modrel(ne, NAN);
#pragma omp parallel for collapse(2) schedule(dynamic)
  for (int b = 0; b < nc; b++)
    for (int a = 0; a < nr; a++) {
      const double* x = &hA[(size_t)a * K * w]; const double* y = &hB[(size_t)b * K * w];
      DD re{0, 0}, im{0, 0}; double mag_re = 0, mag_im = 0;
      for (long k = 0; k < K; k++) {
        if (!cplx) { re = dd_add_prod(re, x[k], y[k]); mag_re += std::fabs(x[k] * y[k]); }
        else {
          double xr = x[2 * k], xi = x[2 * k + 1], yr = y[2 * k], yi = y[2 * k + 1];
          re = dd_add_prod(dd_add_prod(re, xr, yr), -xi, yi); im = dd_add_prod(dd_add_prod(im, xr, yi), xi, yr);
          mag_re += std::fabs(xr * yr) + std::fabs(xi * yi); mag_im += std::fabs(xr * yi) + std::fabs(xi * yr);
        }
      }
      size_t e = (size_t)b * nr + a, s = e * w;
      DD ref[2] = {re, im}; double mag[2] = {mag_re, mag_im}, err[2] = {0, 0};
      bool finite = true;
      for (int c = 0; c < w; c++) {
        double v = hC[s + c];
        if (!std::isfinite(v)) { finite = false; continue; }
        err[c] = std::fabs((v - ref[c].hi) - ref[c].lo);   // error against the unrounded double-double value
        double r = std::fabs(ref[c].hi + ref[c].lo);
        rel[s + c] = r != 0 ? err[c] / r : (err[c] == 0 ? 0 : INFINITY);
        scl[s + c] = mag[c] != 0 ? err[c] / mag[c] : 0;
      }
      if (cplx && finite) { double rm = std::hypot(ref[0].hi + ref[0].lo, ref[1].hi + ref[1].lo);
                            modrel[e] = rm != 0 ? std::hypot(err[0], err[1]) / rm : 0; }
    }
  Acc r; std::vector<double> fr, fs, fm;
  for (size_t i = 0; i < rel.size(); i++) { if (std::isnan(rel[i])) r.nonfinite++; else { fr.push_back(rel[i]); fs.push_back(scl[i]); } }
  for (double v : modrel) if (!std::isnan(v)) fm.push_back(v);
  r.n = (long)rel.size(); r.max_rel = vmax(fr); r.med_rel = median(fr); r.max_scaled = vmax(fs); r.med_scaled = median(fs);
  if (cplx) r.max_mod_rel = vmax(fm);
  return r;
}

static void fp_of(const double* d, size_t n, unsigned long long& fp, unsigned long long& nf) {
  unsigned long long* acc; CK(cudaMalloc(&acc, 16)); CK(cudaMemset(acc, 0, 16));
  int g, b; launch_cfg(n, g, b); fingerprint<<<g, b>>>((const uint64_t*)d, n, acc, acc + 1); CK(cudaGetLastError());
  unsigned long long h[2]; CK(cudaMemcpy(h, acc, 16, cudaMemcpyDeviceToHost)); CK(cudaFree(acc)); fp = h[0]; nf = h[1];
}

static void run_fp64(cublasHandle_t h, const std::string& cs, long n, const Opt& o) {
  bool cplx = cs.rfind("zgemm", 0) == 0, emu = cs.size() > 4 && cs.substr(cs.size() - 4) == "-emu";
  long M = n, N = n, K = n; int w = cplx ? 2 : 1;
  int dist = o.dist == "normal" ? 1 : o.dist == "phi" ? 2 : 0;
  double *A, *B, *C;
  CK(cudaMalloc(&A, (size_t)M * K * w * 8)); CK(cudaMalloc(&B, (size_t)K * N * w * 8)); CK(cudaMalloc(&C, (size_t)M * N * w * 8));
  int g, bl; launch_cfg((size_t)M * K * w, g, bl);
  // complex: fill a real matrix with 2x rows => (re,im) interleaved per element, both drawn from the distribution
  fill_f64<<<g, bl>>>(A, M * w, K, M * w, o.seed * 2 + 0, dist, o.phi);
  fill_f64<<<g, bl>>>(B, K * w, N, K * w, o.seed * 2 + 1, dist, o.phi);
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  configure_emulation(h, o, emu);
  // cuBLAS writes the mantissa bits used per call (-1 = emulation not used). Sentinel INT_MIN = never written.
  int* d_bits = nullptr;
  if (emu) { CK(cudaMalloc(&d_bits, sizeof(int))); CK(cudaMemset(d_bits, 0x80, sizeof(int))); CB(cublasSetFixedPointEmulationMantissaBitCountPointer(h, d_bits)); }
  std::string rb = emu ? emulation_readback(h) : std::string();
  auto gemm = [&]() -> cublasStatus_t {
    if (!cplx) { const double al = 1.0, be = 0.0; return cublasDgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &al, A, M, B, K, &be, C, M); }
    const cuDoubleComplex al = make_cuDoubleComplex(1, 0), be = make_cuDoubleComplex(0, 0);
    return cublasZgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, M, N, K, &al, (const cuDoubleComplex*)A, M, (const cuDoubleComplex*)B, K, &be, (cuDoubleComplex*)C, M);
  };
  std::string base = "\"case\":" + jstr(cs) + dims(M, N, K) + ",\"dist\":" + jstr(o.dist) + ",\"phi\":" + jnum(o.phi) + ",\"seed\":" + std::to_string(o.seed);
  cublasStatus_t st0 = gemm(); cudaError_t ce = cudaDeviceSynchronize();
  if (st0 != CUBLAS_STATUS_SUCCESS || ce != cudaSuccess) {
    emit(base + ",\"supported\":false,\"status\":" + std::to_string((int)st0) + ",\"cuda_error\":" + jstr(cudaGetErrorString(ce)) + rb);
  } else {
    auto t = time_it([&] { CB(gemm()); }, o);
    CK(cudaDeviceSynchronize());
    int bits_used = INT32_MIN; if (d_bits) CK(cudaMemcpy(&bits_used, d_bits, sizeof(int), cudaMemcpyDeviceToHost));
    double flops = (cplx ? 8.0 : 2.0) * M * N * K, tm = median(t);
    Acc acc = check_accuracy(A, B, C, M, N, K, cplx, o, o.seed + n);
    unsigned long long fp, nf; fp_of(C, (size_t)M * N * w, fp, nf);
    char fps[32]; snprintf(fps, sizeof fps, "%016llx", fp);
    std::string emu_s;
    if (emu) emu_s = ",\"emu_strategy\":" + jstr(o.emu_strategy) + ",\"mantissa\":" + jstr(o.mantissa) + ",\"max_bits\":" + std::to_string(o.max_bits) +
                     ",\"bit_offset\":" + std::to_string(o.bit_offset) + ",\"mantissa_bits_reported\":" +
                     (bits_used == INT32_MIN ? std::string("null") : std::to_string(bits_used)) +
                     ",\"emulated\":" + (bits_used == INT32_MIN ? std::string("\"unknown\"") : bits_used > 0 ? "true" : "false") + rb;
    emit(base + ",\"supported\":true,\"ms_median\":" + jnum(tm) + ",\"tflops\":" + jnum(flops / tm / 1e9) + ",\"ms_reps\":" + times_json(t) + emu_s +
         ",\"acc_mode\":" + jstr(o.samples == 0 ? "full" : "sampled") + ",\"acc_entries\":" + std::to_string(acc.n) +
         ",\"acc_nonfinite\":" + std::to_string(acc.nonfinite) + ",\"c_nonfinite_total\":" + std::to_string(nf) +
         ",\"max_scaled_err\":" + jnum(acc.max_scaled) + ",\"median_scaled_err\":" + jnum(acc.med_scaled) +
         ",\"max_rel_err\":" + jnum(acc.max_rel) + ",\"median_rel_err\":" + jnum(acc.med_rel) +
         (cplx ? ",\"max_modulus_rel_err\":" + jnum(acc.max_mod_rel) : std::string()) + ",\"c_fingerprint\":" + jstr(fps));
  }
  if (d_bits) { CB(cublasSetFixedPointEmulationMantissaBitCountPointer(h, nullptr)); CK(cudaFree(d_bits)); }
  configure_emulation(h, o, false);
  CK(cudaFree(A)); CK(cudaFree(B)); CK(cudaFree(C));
}

static void run_sgemm(cublasHandle_t h, long n, bool pedantic, const Opt& o) {
  float *A, *B, *C; size_t e = (size_t)n * n;
  CK(cudaMalloc(&A, e * 4)); CK(cudaMalloc(&B, e * 4)); CK(cudaMalloc(&C, e * 4));
  int g, b; launch_cfg(e, g, b); fill_f32<<<g, b>>>(A, e, 11); fill_f32<<<g, b>>>(B, e, 12); CK(cudaDeviceSynchronize());
  CB(cublasSetMathMode(h, pedantic ? CUBLAS_PEDANTIC_MATH : CUBLAS_DEFAULT_MATH));  // default math already excludes TF32
  const float al = 1, be = 0;
  auto t = time_it([&] { CB(cublasSgemm(h, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n, &al, A, n, B, n, &be, C, n)); }, o);
  CB(cublasSetMathMode(h, CUBLAS_DEFAULT_MATH));
  double tm = median(t);
  emit("\"case\":" + jstr(pedantic ? "sgemm-pedantic" : "sgemm") + dims(n, n, n) + ",\"supported\":true,\"ms_median\":" + jnum(tm) +
       ",\"tflops\":" + jnum(2.0 * n * n * n / tm / 1e9) + ",\"ms_reps\":" + times_json(t));
  CK(cudaFree(A)); CK(cudaFree(B)); CK(cudaFree(C));
}

// ---------------------------------------------------------------- cuBLASLt tensor-core paths
struct LtCase { const char* name; cudaDataType_t ab, d; cublasComputeType_t comp; cudaDataType_t scale; int bits; bool vec16; };
static const LtCase LT[] = {
  {"tf32",  CUDA_R_32F,     CUDA_R_32F,  CUBLAS_COMPUTE_32F_FAST_TF32, CUDA_R_32F, 32, false},
  {"bf16",  CUDA_R_16BF,    CUDA_R_16BF, CUBLAS_COMPUTE_32F,           CUDA_R_32F, 16, false},
  {"fp16",  CUDA_R_16F,     CUDA_R_16F,  CUBLAS_COMPUTE_32F,           CUDA_R_32F, 16, false},
  {"fp8",   CUDA_R_8F_E4M3, CUDA_R_16BF, CUBLAS_COMPUTE_32F,           CUDA_R_32F, 8,  false},
  {"nvfp4", CUDA_R_4F_E2M1, CUDA_R_16BF, CUBLAS_COMPUTE_32F,           CUDA_R_32F, 4,  true},
  {"int8",  CUDA_R_8I,      CUDA_R_32I,  CUBLAS_COMPUTE_32I,           CUDA_R_32I, 8,  false},
};

struct LtTry { cublasStatus_t status; int found; cublasLtMatmulHeuristicResult_t heur[8]; };

static LtTry lt_try(cublasLtHandle_t lt, cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t la, cublasLtMatrixLayout_t lb, cublasLtMatrixLayout_t ld, size_t ws_bytes) {
  LtTry r{}; cublasLtMatmulPreference_t pref; CB(cublasLtMatmulPreferenceCreate(&pref));
  CB(cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof ws_bytes));
  r.status = cublasLtMatmulAlgoGetHeuristic(lt, op, la, lb, ld, ld, pref, 8, r.heur, &r.found);
  cublasLtMatmulPreferenceDestroy(pref);
  int ok = 0; for (int i = 0; i < r.found; i++) if (r.heur[i].state == CUBLAS_STATUS_SUCCESS) r.heur[ok++] = r.heur[i];
  r.found = ok; return r;
}

static void run_lt(cublasLtHandle_t lt, void* ws, size_t ws_bytes, const LtCase& c, long n, const Opt& o) {
  long M = n, N = n, K = n;
  size_t ab_bytes = (size_t)M * K * c.bits / 8, d_elem = (c.d == CUDA_R_32F || c.d == CUDA_R_32I) ? 4 : 2;
  void *A, *B, *D; CK(cudaMalloc(&A, ab_bytes)); CK(cudaMalloc(&B, ab_bytes)); CK(cudaMalloc(&D, (size_t)M * N * d_elem));
  int g, b; launch_cfg(ab_bytes, g, b);
  if (c.ab == CUDA_R_32F) { fill_f32<<<g, b>>>((float*)A, ab_bytes / 4, 21); fill_f32<<<g, b>>>((float*)B, ab_bytes / 4, 22); }
  else if (c.ab == CUDA_R_16BF) { fill_bf16<<<g, b>>>((__nv_bfloat16*)A, ab_bytes / 2, 21); fill_bf16<<<g, b>>>((__nv_bfloat16*)B, ab_bytes / 2, 22); }
  else if (c.ab == CUDA_R_16F) { fill_f16<<<g, b>>>((__half*)A, ab_bytes / 2, 21); fill_f16<<<g, b>>>((__half*)B, ab_bytes / 2, 22); }
  else { int kind = c.ab == CUDA_R_8I ? 0 : c.ab == CUDA_R_8F_E4M3 ? 1 : 2;
         fill_bytes<<<g, b>>>((uint8_t*)A, ab_bytes, 31, kind); fill_bytes<<<g, b>>>((uint8_t*)B, ab_bytes, 32, kind); }
  CK(cudaGetLastError());
  // NVFP4 block scales: one UE4M3 per 16 K-elements, padded to the 128 x 4 tile layout (uniform 1.0, so order is moot)
  void *sA = nullptr, *sB = nullptr;
  if (c.vec16) {
    auto rup = [](long x, long m) { return (x + m - 1) / m * m; };
    size_t sa = (size_t)rup(M, 128) * rup((K + 15) / 16, 4), sb = (size_t)rup(N, 128) * rup((K + 15) / 16, 4);
    CK(cudaMalloc(&sA, sa)); CK(cudaMalloc(&sB, sb)); CK(cudaMemset(sA, 0x38, sa)); CK(cudaMemset(sB, 0x38, sb));  // 0x38 = 1.0 (E4M3)
  }
  CK(cudaDeviceSynchronize());
  std::string base = "\"case\":" + jstr(c.name) + dims(M, N, K);
  auto make = [&](cudaDataType_t dtype, cublasComputeType_t comp, cudaDataType_t scale, cublasLtMatmulDesc_t& op, cublasLtMatrixLayout_t& la,
                  cublasLtMatrixLayout_t& lb, cublasLtMatrixLayout_t& ld) {
    CB(cublasLtMatmulDescCreate(&op, comp, scale));
    cublasOperation_t tA = CUBLAS_OP_T, tB = CUBLAS_OP_N;  // "TN": the layout every low-precision kernel supports
    CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &tA, sizeof tA));
    CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tB, sizeof tB));
    if (c.vec16) {
      cublasLtMatmulMatrixScale_t sm = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
      CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof sm));
      CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof sm));
      CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &sA, sizeof sA));
      CB(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &sB, sizeof sB));
    }
    CB(cublasLtMatrixLayoutCreate(&la, c.ab, K, M, K));
    CB(cublasLtMatrixLayoutCreate(&lb, c.ab, K, N, K));
    CB(cublasLtMatrixLayoutCreate(&ld, dtype, M, N, M));
  };
  auto destroy = [](cublasLtMatmulDesc_t op, cublasLtMatrixLayout_t la, cublasLtMatrixLayout_t lb, cublasLtMatrixLayout_t ld) {
    cublasLtMatrixLayoutDestroy(la); cublasLtMatrixLayoutDestroy(lb); cublasLtMatrixLayoutDestroy(ld); cublasLtMatmulDescDestroy(op);
  };
  cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, ld;
  cudaDataType_t dtype = c.d, scale = c.scale;
  make(dtype, c.comp, scale, op, la, lb, ld);
  LtTry tr = lt_try(lt, op, la, lb, ld, ws_bytes);
  std::string attempts = "\"try1_status\":" + std::to_string((int)tr.status) + ",\"try1_found\":" + std::to_string(tr.found);
  if (c.ab == CUDA_R_8I && tr.found == 0) {
    // Second INT8 configuration before concluding "unsupported": int8 output, FP32 scale (status 7 = our error, 15 = unsupported).
    destroy(op, la, lb, ld); dtype = CUDA_R_8I; scale = CUDA_R_32F;
    make(dtype, c.comp, scale, op, la, lb, ld);
    tr = lt_try(lt, op, la, lb, ld, ws_bytes);
    attempts += ",\"try2_status\":" + std::to_string((int)tr.status) + ",\"try2_found\":" + std::to_string(tr.found);
  }
  if (tr.found == 0) {
    emit(base + ",\"supported\":false," + attempts);
  } else {
    int cfg_id = -1; size_t sz = 0; uint64_t impl = 0;
    cublasLtMatmulAlgoConfigGetAttribute(&tr.heur[0].algo, CUBLASLT_ALGO_CONFIG_ID, &cfg_id, sizeof cfg_id, &sz);
    cublasLtMatmulAlgoCapGetAttribute(&tr.heur[0].algo, CUBLASLT_ALGO_CAP_NUMERICAL_IMPL_FLAGS, &impl, sizeof impl, &sz);
    float alf = 1, bef = 0; int32_t ali = 1, bei = 0;
    const void* al = scale == CUDA_R_32I ? (const void*)&ali : (const void*)&alf;
    const void* be = scale == CUDA_R_32I ? (const void*)&bei : (const void*)&bef;
    auto mm = [&] { return cublasLtMatmul(lt, op, al, A, la, B, lb, be, D, ld, D, ld, &tr.heur[0].algo, ws, ws_bytes, 0); };
    cublasStatus_t s0 = mm(); cudaError_t ce = cudaDeviceSynchronize();
    char implh[32]; snprintf(implh, sizeof implh, "0x%llx", (unsigned long long)impl);
    std::string info = "," + attempts + ",\"algo_config_id\":" + std::to_string(cfg_id) + ",\"numerical_impl_flags\":" + jstr(implh) +
                       ",\"d_type\":" + std::to_string((int)dtype);
    if (s0 != CUBLAS_STATUS_SUCCESS || ce != cudaSuccess) {
      emit(base + ",\"supported\":false,\"matmul_status\":" + std::to_string((int)s0) + ",\"cuda_error\":" + jstr(cudaGetErrorString(ce)) + info);
    } else {
      auto t = time_it([&] { CB(mm()); }, o);
      double tm = median(t);
      emit(base + ",\"supported\":true,\"ms_median\":" + jnum(tm) + ",\"tflops\":" + jnum(2.0 * M * N * K / tm / 1e9) + ",\"ms_reps\":" + times_json(t) + info);
    }
  }
  destroy(op, la, lb, ld);
  CK(cudaFree(A)); CK(cudaFree(B)); CK(cudaFree(D)); if (sA) { CK(cudaFree(sA)); CK(cudaFree(sB)); }
}

// ---------------------------------------------------------------- main
int main(int argc, char** argv) {
  Opt o = parse(argc, argv);
  // Emulation environment variables silently change "native" baselines: refuse unless explicitly allowed.
  const char* ENV[] = {"CUBLAS_EMULATE_DOUBLE_PRECISION", "CUBLAS_EMULATE_SINGLE_PRECISION", "CUBLAS_EMULATION_STRATEGY",
                       "CUBLAS_EMULATION_SPECIAL_VALUES_SUPPORT_MASK", "CUBLAS_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT"};
  std::string env_json = "{";
  for (auto* e : ENV) {
    const char* v = getenv(e); env_json += std::string(env_json.size() > 1 ? "," : "") + "\"" + e + "\":" + (v ? jstr(v) : "null");
    if (v && !o.allow_env) { fprintf(stderr, "refusing to run: %s is set (use --allow-env to record it deliberately)\n", e); return 1; }
  }
  env_json += "}";
  bool any_emu = false; for (auto& c : o.cases) any_emu |= c.size() > 4 && c.substr(c.size() - 4) == "-emu";
  if (o.ws_mb < 0) o.ws_mb = any_emu ? 8192 : 1024;  // emulation needs up to 8 GB; a short workspace is topped up inside timed calls
  CK(cudaSetDevice(o.device));
  cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, o.device));
  int drv = 0, rt = 0, cbv = 0; CK(cudaDriverGetVersion(&drv)); CK(cudaRuntimeGetVersion(&rt));
  cublasHandle_t h; CB(cublasCreate(&h)); CB(cublasGetVersion(h, &cbv));
  cublasLtHandle_t lt; CB(cublasLtCreate(&lt));
  size_t ws_bytes = (size_t)o.ws_mb << 20; void* ws; CK(cudaMalloc(&ws, ws_bytes));
  CB(cublasSetWorkspace(h, ws, ws_bytes));
  if (!o.out.empty()) { g_out = fopen(o.out.c_str(), "a"); if (!g_out) { perror("open --out"); return 1; } }
  char uuid[64]; snprintf(uuid, sizeof uuid, "GPU-%02x%02x%02x%02x", (unsigned char)p.uuid.bytes[0], (unsigned char)p.uuid.bytes[1], (unsigned char)p.uuid.bytes[2], (unsigned char)p.uuid.bytes[3]);
  g_meta = "\"tool\":\"gemm_bench\",\"tag\":" + jstr(o.tag) + ",\"gpu\":" + jstr(p.name) + ",\"gpu_uuid_prefix\":" + jstr(uuid) + ",\"cc\":\"" +
           std::to_string(p.major) + "." + std::to_string(p.minor) + "\",\"sms\":" + std::to_string(p.multiProcessorCount) +
           ",\"cuda_driver\":" + std::to_string(drv) + ",\"cuda_runtime\":" + std::to_string(rt) + ",\"cublas\":" + std::to_string(cbv) +
           ",\"ws_mb\":" + std::to_string(o.ws_mb) + ",\"warmup_s\":" + jnum(o.warmup_s) + ",\"target_ms\":" + jnum(o.target_ms) + ",\"env\":" + env_json;
  for (long n : o.sizes)
    for (auto& cs : o.cases) {
      if (cs.rfind("dgemm", 0) == 0 || cs.rfind("zgemm", 0) == 0) run_fp64(h, cs, n, o);
      else if (cs == "sgemm" || cs == "sgemm-pedantic") run_sgemm(h, n, cs == "sgemm-pedantic", o);
      else for (auto& x : LT) if (cs == x.name) run_lt(lt, ws, ws_bytes, x, n, o);
    }
  if (g_out) fclose(g_out);
  CK(cudaFree(ws)); cublasLtDestroy(lt); cublasDestroy(h);
  return 0;
}
