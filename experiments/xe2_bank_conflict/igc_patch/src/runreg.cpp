// Level Zero runner for the regress.cl kernels dfma16 / horner / lid_mad (adapted from runprobe.cpp).
// dfma16(double* A, double s, const double* Cc, uint iters): 16 fma per iter, A = Cc = s = 0.5
// horner(float* out, const float* in, float c0..c7, uint iters): 8 dependent fma per iter, in = 0.5, c = 0.1
// lid_mad(float* out, float s, uint iters): 2 dependent fma per iter, s = 0.5
// saxpy_loop(float* y, const float* x, float alpha, uint n, uint stride): stride 0, 1 fma + 1 load per iter
// Usage: runreg <zebin> <kernel> <dev> <iters> <reps>
#include <level_zero/ze_api.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#define CK(x) do { ze_result_t r_ = (x); if (r_ != ZE_RESULT_SUCCESS) { std::fprintf(stderr, "%s -> 0x%x\n", #x, r_); std::exit(1); } } while (0)
int main(int argc, char** argv) {
    if (argc < 6) { std::fprintf(stderr, "usage: %s zebin kernel dev iters reps\n", argv[0]); return 2; }
    const char* path = argv[1]; std::string kn = argv[2]; int di = std::atoi(argv[3]);
    uint32_t iters = std::atoi(argv[4]); int reps = std::atoi(argv[5]);
    CK(zeInit(ZE_INIT_FLAG_GPU_ONLY));
    uint32_t nd = 1; ze_driver_handle_t drv; CK(zeDriverGet(&nd, &drv));
    uint32_t ndev = 0; CK(zeDeviceGet(drv, &ndev, nullptr)); std::vector<ze_device_handle_t> devs(ndev); CK(zeDeviceGet(drv, &ndev, devs.data()));
    ze_device_handle_t dev = devs.at(di);
    ze_context_desc_t cd{ZE_STRUCTURE_TYPE_CONTEXT_DESC}; ze_context_handle_t ctx; CK(zeContextCreate(drv, &cd, &ctx));
    std::ifstream f(path, std::ios::binary); std::vector<uint8_t> bin((std::istreambuf_iterator<char>(f)), {});
    ze_module_desc_t md{ZE_STRUCTURE_TYPE_MODULE_DESC}; md.format = ZE_MODULE_FORMAT_NATIVE; md.inputSize = bin.size(); md.pInputModule = bin.data();
    ze_module_handle_t mod; ze_module_build_log_handle_t log; CK(zeModuleCreate(ctx, dev, &md, &mod, &log));
    ze_kernel_desc_t kd{ZE_STRUCTURE_TYPE_KERNEL_DESC}; kd.pKernelName = kn.c_str(); ze_kernel_handle_t k; CK(zeKernelCreate(mod, &kd, &k));
    const size_t n = size_t(32) * 64 * 32 * 4;
    const bool dbl = kn == "dfma16"; const size_t es = dbl ? 8 : 4;
    const double fpi = kn == "dfma16" ? 32 : kn == "horner" ? 16 : kn == "saxpy_loop" ? 2 : 4;
    ze_device_mem_alloc_desc_t dd{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
    void *A, *C; CK(zeMemAllocDevice(ctx, &dd, n * es, 64, dev, &A)); CK(zeMemAllocDevice(ctx, &dd, n * es, 64, dev, &C));
    ze_command_queue_desc_t qd{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC}; qd.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
    ze_command_list_handle_t cl; CK(zeCommandListCreateImmediate(ctx, dev, &qd, &cl));
    std::vector<uint8_t> h(n * es);
    for (size_t i = 0; i < n; ++i) { if (dbl) { double v = 0.5; std::memcpy(&h[i * 8], &v, 8); } else { float v = 0.5f; std::memcpy(&h[i * 4], &v, 4); } }
    CK(zeCommandListAppendMemoryCopy(cl, C, h.data(), n * es, nullptr, 0, nullptr));
    uint32_t a = 0; double sd = 0.5; float sf = 0.5f, cf = 0.1f;
    if (kn == "dfma16") {
        CK(zeKernelSetArgumentValue(k, a++, sizeof(A), &A)); CK(zeKernelSetArgumentValue(k, a++, 8, &sd));
        CK(zeKernelSetArgumentValue(k, a++, sizeof(C), &C)); CK(zeKernelSetArgumentValue(k, a++, 4, &iters));
    } else if (kn == "horner") {
        CK(zeKernelSetArgumentValue(k, a++, sizeof(A), &A)); CK(zeKernelSetArgumentValue(k, a++, sizeof(C), &C));
        for (int i = 0; i < 8; ++i) CK(zeKernelSetArgumentValue(k, a++, 4, &cf));
        CK(zeKernelSetArgumentValue(k, a++, 4, &iters));
    } else if (kn == "saxpy_loop") {  // y = A, x = C (stride 0: x[i] re-read every iteration), alpha = 0.5
        uint32_t stride = 0;
        CK(zeKernelSetArgumentValue(k, a++, sizeof(A), &A)); CK(zeKernelSetArgumentValue(k, a++, sizeof(C), &C));
        CK(zeKernelSetArgumentValue(k, a++, 4, &sf)); CK(zeKernelSetArgumentValue(k, a++, 4, &iters));
        CK(zeKernelSetArgumentValue(k, a++, 4, &stride));
    } else {
        CK(zeKernelSetArgumentValue(k, a++, sizeof(A), &A)); CK(zeKernelSetArgumentValue(k, a++, 4, &sf));
        CK(zeKernelSetArgumentValue(k, a++, 4, &iters));
    }
    uint32_t gx = 0, gy = 0, gz = 0; CK(zeKernelSuggestGroupSize(k, n, 1, 1, &gx, &gy, &gz));
    gx = 1024; CK(zeKernelSetGroupSize(k, gx, 1, 1));
    ze_group_count_t gc{uint32_t(n / gx), 1, 1};
    std::vector<double> tf;
    for (int r = 0; r <= reps; ++r) {
        CK(zeCommandListAppendMemoryCopy(cl, A, h.data(), n * es, nullptr, 0, nullptr));
        auto t0 = std::chrono::steady_clock::now();
        CK(zeCommandListAppendLaunchKernel(cl, k, &gc, nullptr, 0, nullptr));
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (r) tf.push_back(fpi * double(iters) * double(n) / sec / 1e12);
    }
    std::vector<uint8_t> o(n * es);
    CK(zeCommandListAppendMemoryCopy(cl, o.data(), A, n * es, nullptr, 0, nullptr));
    uint64_t sum = 0; for (size_t i = 0; i < n * es; ++i) sum = sum * 31 + o[i];
    std::sort(tf.begin(), tf.end());
    std::printf("%s %s dev%d iters %u: TFLOPS min %.3f med %.3f max %.3f, checksum %016llx\n", path, kn.c_str(), di, iters,
                tf.front(), tf[tf.size() / 2], tf.back(), (unsigned long long)sum);
    return 0;
}
