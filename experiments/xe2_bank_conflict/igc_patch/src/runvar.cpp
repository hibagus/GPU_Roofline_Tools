// Level Zero runner for the judge "variants" (k_*) and "variants2" (h_*) kernels in a native zebin.
// variants : k_<half|float>_sg<16|32>_ilp<N>_<XX>(T* A, T s, T t, const T* C, const T* D, uint iters), 4 x ILP fma per iter
// variants2: h_<half|float>_sg<16|32>_ilp<N>_<XX>(T* A, T s, const T* C, uint iters, T t), U x ILP fma per iter
//            (U = 2 for ILP 32/48, 1 for ILP 64/96)
// A = C = D = s = t = 0.5 so every chain converges to 1.0. A is re-initialised before every launch.
// Usage: runvar <zebin> <kernel> <dev> <iters> <reps>   (adapted from runprobe.cpp)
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
    const bool isHalf = kn.find("_half_") != std::string::npos, v2set = kn[0] == 'h';
    const int sg = kn.find("_sg16_") != std::string::npos ? 16 : 32;
    const int ilp = std::atoi(kn.c_str() + kn.find("_ilp") + 4);
    const int U = v2set ? (ilp <= 48 ? 2 : 1) : 4;
    const size_t es = isHalf ? 2 : 4;
    CK(zeInit(ZE_INIT_FLAG_GPU_ONLY));
    uint32_t nd = 1; ze_driver_handle_t drv; CK(zeDriverGet(&nd, &drv));
    uint32_t ndev = 0; CK(zeDeviceGet(drv, &ndev, nullptr)); std::vector<ze_device_handle_t> devs(ndev); CK(zeDeviceGet(drv, &ndev, devs.data()));
    ze_device_handle_t dev = devs.at(di);
    ze_context_desc_t cd{ZE_STRUCTURE_TYPE_CONTEXT_DESC}; ze_context_handle_t ctx; CK(zeContextCreate(drv, &cd, &ctx));
    std::ifstream f(path, std::ios::binary); std::vector<uint8_t> bin((std::istreambuf_iterator<char>(f)), {});
    ze_module_desc_t md{ZE_STRUCTURE_TYPE_MODULE_DESC}; md.format = ZE_MODULE_FORMAT_NATIVE; md.inputSize = bin.size(); md.pInputModule = bin.data();
    ze_module_handle_t mod; ze_module_build_log_handle_t log; CK(zeModuleCreate(ctx, dev, &md, &mod, &log));
    ze_kernel_desc_t kd{ZE_STRUCTURE_TYPE_KERNEL_DESC}; kd.pKernelName = kn.c_str(); ze_kernel_handle_t k; CK(zeKernelCreate(mod, &kd, &k));
    const size_t n = size_t(32) * 64 * sg * 4;
    ze_device_mem_alloc_desc_t dd{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
    void *A, *C, *D; CK(zeMemAllocDevice(ctx, &dd, n * es, 64, dev, &A)); CK(zeMemAllocDevice(ctx, &dd, n * es, 64, dev, &C));
    CK(zeMemAllocDevice(ctx, &dd, n * es, 64, dev, &D));
    ze_command_queue_desc_t qd{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC}; qd.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
    ze_command_list_handle_t cl; CK(zeCommandListCreateImmediate(ctx, dev, &qd, &cl));
    std::vector<uint8_t> h(n * es);
    for (size_t i = 0; i < n; ++i) { if (isHalf) { uint16_t v = 0x3800; std::memcpy(&h[i * 2], &v, 2); } else { float v = 0.5f; std::memcpy(&h[i * 4], &v, 4); } }
    CK(zeCommandListAppendMemoryCopy(cl, C, h.data(), n * es, nullptr, 0, nullptr));
    CK(zeCommandListAppendMemoryCopy(cl, D, h.data(), n * es, nullptr, 0, nullptr));
    uint16_t sh = 0x3800; float sf = 0.5f; const void* sp = isHalf ? (const void*)&sh : (const void*)&sf;
    uint32_t a = 0;
    if (!v2set) {
        CK(zeKernelSetArgumentValue(k, a++, sizeof(A), &A)); CK(zeKernelSetArgumentValue(k, a++, es, sp));
        CK(zeKernelSetArgumentValue(k, a++, es, sp)); CK(zeKernelSetArgumentValue(k, a++, sizeof(C), &C));
        CK(zeKernelSetArgumentValue(k, a++, sizeof(D), &D)); CK(zeKernelSetArgumentValue(k, a++, 4, &iters));
    } else {
        CK(zeKernelSetArgumentValue(k, a++, sizeof(A), &A)); CK(zeKernelSetArgumentValue(k, a++, es, sp));
        CK(zeKernelSetArgumentValue(k, a++, sizeof(C), &C)); CK(zeKernelSetArgumentValue(k, a++, 4, &iters));
        CK(zeKernelSetArgumentValue(k, a++, es, sp));
    }
    CK(zeKernelSetGroupSize(k, 1024, 1, 1));
    ze_group_count_t gc{uint32_t(n / 1024), 1, 1};
    std::vector<double> tf;
    for (int r = 0; r <= reps; ++r) {
        CK(zeCommandListAppendMemoryCopy(cl, A, h.data(), n * es, nullptr, 0, nullptr));
        auto t0 = std::chrono::steady_clock::now();
        CK(zeCommandListAppendLaunchKernel(cl, k, &gc, nullptr, 0, nullptr));
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (r) tf.push_back(2.0 * ilp * U * double(iters) * double(n) / sec / 1e12);
    }
    std::vector<uint8_t> o(n * es);
    CK(zeCommandListAppendMemoryCopy(cl, o.data(), A, n * es, nullptr, 0, nullptr));
    uint64_t sum = 0; for (size_t i = 0; i < n * es; ++i) sum = sum * 31 + o[i];
    std::sort(tf.begin(), tf.end());
    std::printf("%s %s dev%d iters %u: TFLOPS min %.2f med %.2f max %.2f, checksum %016llx\n", path, kn.c_str(), di, iters,
                tf.front(), tf[tf.size() / 2], tf.back(), (unsigned long long)sum);
    return 0;
}
