// solver_bench: cuSOLVER dense factorizations, native FP64 vs fixed-point FP64 emulation, with accuracy (E2/E3, level 2).
//
// Cases (--cases): getrf (LU + solve), potrf (Cholesky + solve), syevd (eigenvalues).
// Test matrices have a known spectrum: A = Q diag(s) Q^T, with Q orthogonal (QR of a random matrix) and s spaced
// geometrically from 1 to 1/kappa (--kappa). The setup always runs in native FP64; only the timed solve uses the mode
// under test (--mode native|emu, plus the same emulation options as gemm_bench).
// Accuracy, with residuals in double-double on the GPU:
//   getrf/potrf: x_true random, b = A x_true (double-double). Reports the normwise backward error
//                ||b - A x||_inf / (||A||_inf ||x||_inf + ||b||_inf) and the forward error ||x - x_true||_inf / ||x_true||_inf.
//   syevd:       max_i |lambda_i - s_i| (||A||_2 = 1).
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <cusolverDn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "GPU_Roofline_Tools/utils/cuda/dd.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(2); } } while (0)
#define CB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { fprintf(stderr, "cuBLAS %d at %s:%d\n", (int)s_, __FILE__, __LINE__); exit(3); } } while (0)
#define CS(x) do { cusolverStatus_t s_ = (x); if (s_ != CUSOLVER_STATUS_SUCCESS) { fprintf(stderr, "cuSOLVER %d at %s:%d\n", (int)s_, __FILE__, __LINE__); exit(4); } } while (0)

struct Opt {
  std::vector<std::string> cases{"getrf", "potrf"}; std::vector<long> sizes{4096}; std::vector<double> kappas{1e2};
  std::string mode = "native", emu_strategy = "eager", mantissa = "dynamic"; int max_bits = -1, bit_offset = 0;
  int reps = 3, device = 0; uint64_t seed = 1; std::string out, tag;
};

__host__ __device__ inline uint64_t mix64(uint64_t z) {
  z += 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31);
}
__global__ void fill_uniform(double* x, size_t n, uint64_t seed) {
  for (size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x; t < n; t += (size_t)gridDim.x * blockDim.x)
    x[t] = (double)(mix64(seed ^ mix64(t)) >> 11) * (1.0 / 9007199254740992.0) - 0.5;
}
__global__ void scale_cols(const double* Q, const double* s, double* W, long n) {  // W = Q diag(s)
  for (size_t t = blockIdx.x * (size_t)blockDim.x + threadIdx.x; t < (size_t)n * n; t += (size_t)gridDim.x * blockDim.x) W[t] = Q[t] * s[t / n];
}
// r = b - A x in double-double (one thread per row; column-major reads are coalesced across threads). Also row |A| sums.
__global__ void dd_residual(const double* A, const double* x, const double* b, long n, double* r, double* rowabs) {
  long i = blockIdx.x * (long)blockDim.x + threadIdx.x; if (i >= n) return;
  DD acc{b ? b[i] : 0.0, 0.0}; double ra = 0;
  for (long j = 0; j < n; j++) { double a = A[i + j * n]; acc = dd_add_prod(acc, b ? -a : a, x[j]); ra += fabs(a); }
  r[i] = acc.hi + acc.lo; if (rowabs) rowabs[i] = ra;
}

static FILE* g_out = nullptr; static std::string g_meta;
static void emit(const std::string& s) { std::string l = "{" + g_meta + "," + s + "}\n"; fputs(l.c_str(), stdout); fflush(stdout); if (g_out) { fputs(l.c_str(), g_out); fflush(g_out); } }
static std::string jn(double v) { if (!std::isfinite(v)) return "null"; char b[64]; snprintf(b, sizeof b, "%.6g", v); return b; }
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); size_t n = v.size(); return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]); }
static double inf_norm(const std::vector<double>& v) { double m = 0; for (double x : v) m = std::max(m, std::fabs(x)); return m; }

static void set_mode(cusolverDnHandle_t s, const Opt& o, bool emu) {
  CS(cusolverDnSetMathMode(s, emu ? CUSOLVER_FP64_EMULATED_FIXEDPOINT_MATH : CUSOLVER_DEFAULT_MATH));
  if (!emu) return;
  cudaEmulationStrategy_t st = o.emu_strategy == "performant" ? CUDA_EMULATION_STRATEGY_PERFORMANT
                             : o.emu_strategy == "default" ? CUDA_EMULATION_STRATEGY_DEFAULT : CUDA_EMULATION_STRATEGY_EAGER;
  CS(cusolverDnSetEmulationStrategy(s, st));
  CS(cusolverDnSetFixedPointEmulationMantissaControl(s, o.mantissa == "fixed" ? CUDA_EMULATION_MANTISSA_CONTROL_FIXED : CUDA_EMULATION_MANTISSA_CONTROL_DYNAMIC));
  if (o.max_bits > 0) CS(cusolverDnSetFixedPointEmulationMaxMantissaBitCount(s, o.max_bits));
  if (o.bit_offset) CS(cusolverDnSetFixedPointEmulationMantissaBitOffset(s, o.bit_offset));
}

// Builds A0 = Q diag(s) Q^T (native FP64) and returns s (descending).
static std::vector<double> make_matrix(cublasHandle_t cb, cusolverDnHandle_t cs, double* A0, long n, double kappa, uint64_t seed, const Opt& o) {
  set_mode(cs, o, false); CB(cublasSetMathMode(cb, CUBLAS_DEFAULT_MATH));
  double *Q, *W, *tau, *ds, *work; int* info; int lw = 0;
  CK(cudaMalloc(&Q, n * n * 8)); CK(cudaMalloc(&W, n * n * 8)); CK(cudaMalloc(&tau, n * 8)); CK(cudaMalloc(&ds, n * 8)); CK(cudaMalloc(&info, 4));
  fill_uniform<<<4096, 256>>>(Q, (size_t)n * n, seed); CK(cudaGetLastError());
  int l1, l2; CS(cusolverDnDgeqrf_bufferSize(cs, n, n, Q, n, &l1)); CS(cusolverDnDorgqr_bufferSize(cs, n, n, n, Q, n, tau, &l2)); lw = std::max(l1, l2);
  CK(cudaMalloc(&work, (size_t)lw * 8));
  CS(cusolverDnDgeqrf(cs, n, n, Q, n, tau, work, lw, info)); CS(cusolverDnDorgqr(cs, n, n, n, Q, n, tau, work, lw, info));
  std::vector<double> s(n); for (long i = 0; i < n; i++) s[i] = std::pow(kappa, -(double)i / std::max<long>(1, n - 1));
  CK(cudaMemcpy(ds, s.data(), n * 8, cudaMemcpyHostToDevice));
  scale_cols<<<4096, 256>>>(Q, ds, W, n); CK(cudaGetLastError());
  const double one = 1, zero = 0;
  CB(cublasDgemm(cb, CUBLAS_OP_N, CUBLAS_OP_T, n, n, n, &one, W, n, Q, n, &zero, A0, n));
  CK(cudaDeviceSynchronize());
  CK(cudaFree(Q)); CK(cudaFree(W)); CK(cudaFree(tau)); CK(cudaFree(ds)); CK(cudaFree(work)); CK(cudaFree(info));
  return s;
}

static void run(cublasHandle_t cb, cusolverDnHandle_t cs, const std::string& c, long n, double kappa, const Opt& o) {
  bool emu = o.mode == "emu";
  double *A0, *A, *b, *x, *xt, *r, *rowabs, *w = nullptr; int *ipiv, *info;
  CK(cudaMalloc(&A0, n * n * 8)); CK(cudaMalloc(&A, n * n * 8)); CK(cudaMalloc(&b, n * 8)); CK(cudaMalloc(&x, n * 8));
  CK(cudaMalloc(&xt, n * 8)); CK(cudaMalloc(&r, n * 8)); CK(cudaMalloc(&rowabs, n * 8)); CK(cudaMalloc(&ipiv, n * 4)); CK(cudaMalloc(&info, 4));
  std::vector<double> s = make_matrix(cb, cs, A0, n, kappa, o.seed + n, o);
  fill_uniform<<<256, 256>>>(xt, n, o.seed * 7 + 3);
  dd_residual<<<(n + 127) / 128, 128>>>(A0, xt, nullptr, n, b, rowabs);  // b = A x_true (double-double), row sums of |A|
  CK(cudaGetLastError()); CK(cudaDeviceSynchronize());
  set_mode(cs, o, emu);
  int lw = 0;
  if (c == "getrf") CS(cusolverDnDgetrf_bufferSize(cs, n, n, A, n, &lw));
  else if (c == "potrf") CS(cusolverDnDpotrf_bufferSize(cs, CUBLAS_FILL_MODE_LOWER, n, A, n, &lw));
  else CS(cusolverDnDsyevd_bufferSize(cs, CUSOLVER_EIG_MODE_NOVECTOR, CUBLAS_FILL_MODE_LOWER, n, A, n, x, &lw));
  double* work; CK(cudaMalloc(&work, (size_t)std::max(lw, 1) * 8));
  if (c == "syevd") CK(cudaMalloc(&w, n * 8));
  cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  std::vector<double> t; int hinfo = 0;
  for (int rep = 0; rep < o.reps + 1; rep++) {  // first repetition is warm-up
    CK(cudaMemcpy(A, A0, n * n * 8, cudaMemcpyDeviceToDevice)); CK(cudaDeviceSynchronize());
    CK(cudaEventRecord(e0));
    if (c == "getrf") CS(cusolverDnDgetrf(cs, n, n, A, n, work, ipiv, info));
    else if (c == "potrf") CS(cusolverDnDpotrf(cs, CUBLAS_FILL_MODE_LOWER, n, A, n, work, lw, info));
    else CS(cusolverDnDsyevd(cs, CUSOLVER_EIG_MODE_NOVECTOR, CUBLAS_FILL_MODE_LOWER, n, A, n, w, work, lw, info));
    CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
    float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (rep) t.push_back(ms);
    CK(cudaMemcpy(&hinfo, info, 4, cudaMemcpyDeviceToHost));
  }
  std::string acc;
  if (c == "syevd") {
    std::vector<double> lam(n); CK(cudaMemcpy(lam.data(), w, n * 8, cudaMemcpyDeviceToHost));
    std::vector<double> sv = s; std::sort(sv.begin(), sv.end()); std::sort(lam.begin(), lam.end());
    double e = 0; for (long i = 0; i < n; i++) e = std::max(e, std::fabs(lam[i] - sv[i]));
    acc = ",\"max_eig_err\":" + jn(e);
  } else {
    CK(cudaMemcpy(x, b, n * 8, cudaMemcpyDeviceToDevice));
    if (c == "getrf") CS(cusolverDnDgetrs(cs, CUBLAS_OP_N, n, 1, A, n, ipiv, x, n, info));
    else CS(cusolverDnDpotrs(cs, CUBLAS_FILL_MODE_LOWER, n, 1, A, n, x, n, info));
    dd_residual<<<(n + 127) / 128, 128>>>(A0, x, b, n, r, nullptr); CK(cudaGetLastError());
    std::vector<double> hr(n), hx(n), hxt(n), hb(n), hra(n);
    CK(cudaMemcpy(hr.data(), r, n * 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hx.data(), x, n * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hxt.data(), xt, n * 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hb.data(), b, n * 8, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hra.data(), rowabs, n * 8, cudaMemcpyDeviceToHost));
    std::vector<double> dx(n); for (long i = 0; i < n; i++) dx[i] = hx[i] - hxt[i];
    double back = inf_norm(hr) / (inf_norm(hra) * inf_norm(hx) + inf_norm(hb)), fwd = inf_norm(dx) / inf_norm(hxt);
    acc = ",\"backward_err\":" + jn(back) + ",\"forward_err\":" + jn(fwd) + ",\"backward_err_over_nu\":" + jn(back / (n * 1.1102230246251565e-16));
  }
  double flops = c == "getrf" ? 2.0 / 3 * n * n * n : c == "potrf" ? 1.0 / 3 * n * n * n : 0;
  double tm = median(t);
  emit("\"case\":\"" + c + "\",\"n\":" + std::to_string(n) + ",\"kappa\":" + jn(kappa) + ",\"mode\":\"" + o.mode + "\"" +
       (emu ? ",\"emu_strategy\":\"" + o.emu_strategy + "\",\"mantissa\":\"" + o.mantissa + "\",\"max_bits\":" + std::to_string(o.max_bits) +
              ",\"bit_offset\":" + std::to_string(o.bit_offset) : std::string()) +
       ",\"info\":" + std::to_string(hinfo) + ",\"ms_median\":" + jn(tm) + (flops > 0 ? ",\"tflops\":" + jn(flops / tm / 1e9) : std::string()) + acc);
  CK(cudaFree(A0)); CK(cudaFree(A)); CK(cudaFree(b)); CK(cudaFree(x)); CK(cudaFree(xt)); CK(cudaFree(r)); CK(cudaFree(rowabs));
  CK(cudaFree(ipiv)); CK(cudaFree(info)); CK(cudaFree(work)); if (w) CK(cudaFree(w));
  CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
}

static std::vector<std::string> split(const std::string& s) { std::vector<std::string> v; size_t a = 0; while (a <= s.size()) { size_t b = s.find(',', a); if (b == std::string::npos) b = s.size(); if (b > a) v.push_back(s.substr(a, b - a)); a = b + 1; } return v; }

int main(int argc, char** argv) {
  Opt o;
  for (int i = 1; i < argc; i++) {
    std::string k = argv[i]; auto v = [&] { if (i + 1 >= argc) { fprintf(stderr, "missing value\n"); exit(1); } return std::string(argv[++i]); };
    if (k == "--cases") o.cases = split(v());
    else if (k == "--sizes") { o.sizes.clear(); for (auto& s : split(v())) o.sizes.push_back(atol(s.c_str())); }
    else if (k == "--kappas") { o.kappas.clear(); for (auto& s : split(v())) o.kappas.push_back(atof(s.c_str())); }
    else if (k == "--mode") o.mode = v();
    else if (k == "--emu-strategy") o.emu_strategy = v();
    else if (k == "--mantissa") o.mantissa = v();
    else if (k == "--max-bits") o.max_bits = atoi(v().c_str());
    else if (k == "--bit-offset") o.bit_offset = atoi(v().c_str());
    else if (k == "--reps") o.reps = atoi(v().c_str());
    else if (k == "--device") o.device = atoi(v().c_str());
    else if (k == "--seed") o.seed = strtoull(v().c_str(), nullptr, 10);
    else if (k == "--out") o.out = v();
    else if (k == "--tag") o.tag = v();
    else { fprintf(stderr, "unknown option %s\n", k.c_str()); return 1; }
  }
  if (o.mode != "native" && o.mode != "emu") { fprintf(stderr, "--mode native|emu\n"); return 1; }
  for (auto& c : o.cases) if (c != "getrf" && c != "potrf" && c != "syevd") { fprintf(stderr, "unknown case %s\n", c.c_str()); return 1; }
  for (const char* e : {"CUBLAS_EMULATE_DOUBLE_PRECISION", "CUBLAS_EMULATION_STRATEGY", "CUBLAS_FIXEDPOINT_EMULATION_MANTISSA_BIT_COUNT"})
    if (getenv(e)) { fprintf(stderr, "refusing to run: %s is set (it would change the native baseline)\n", e); return 1; }
  CK(cudaSetDevice(o.device)); cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, o.device));
  int drv, rt, sv; CK(cudaDriverGetVersion(&drv)); CK(cudaRuntimeGetVersion(&rt)); CS(cusolverGetVersion(&sv));
  cublasHandle_t cb; CB(cublasCreate(&cb)); cusolverDnHandle_t cs; CS(cusolverDnCreate(&cs));
  if (!o.out.empty()) g_out = fopen(o.out.c_str(), "a");
  g_meta = "\"tool\":\"solver_bench\",\"tag\":\"" + o.tag + "\",\"gpu\":\"" + p.name + "\",\"cc\":\"" + std::to_string(p.major) + "." +
           std::to_string(p.minor) + "\",\"cuda_driver\":" + std::to_string(drv) + ",\"cuda_runtime\":" + std::to_string(rt) + ",\"cusolver\":" + std::to_string(sv);
  for (long n : o.sizes) for (double k : o.kappas) for (auto& c : o.cases) {
    if (c != "getrf" && c != "potrf" && c != "syevd") { fprintf(stderr, "unknown case %s\n", c.c_str()); return 1; }
    run(cb, cs, c, n, k, o);
  }
  if (g_out) fclose(g_out);
  cusolverDnDestroy(cs); cublasDestroy(cb); return 0;
}
