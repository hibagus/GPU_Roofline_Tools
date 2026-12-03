// Load a native zebin (kernel "fma2"), run it on one Level Zero device, report TFLOP/s (wall clock over a long kernel)
// and a checksum of the output. ../runbin.cpp with the work-group geometry as optional arguments.
// Usage: runbin2 <zebin> <device index> <iters> <reps> [work-groups (256)] [work-group size (1024)]
// Rate = 2 x iters x work-groups x work-group size / time (one FMA per work-item and iteration): the real rate for
// src/ilp1k.cl, half of it for src/ilp2k.cl. The buffers hold 262144 work-items.
#include <level_zero/ze_api.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <vector>
#include <algorithm>
#define CK(x) do { ze_result_t r_ = (x); if (r_ != ZE_RESULT_SUCCESS) { std::fprintf(stderr, "%s -> 0x%x\n", #x, r_); std::exit(1); } } while (0)
int main(int argc, char** argv) {
    if (argc < 5) { std::fprintf(stderr, "usage: %s <zebin> <device index> <iters> <reps> [work-groups] [work-group size]\n", argv[0]); return 2; }
    const char* path = argv[1]; int di = std::atoi(argv[2]); uint32_t iters = std::strtoul(argv[3], 0, 0); int reps = std::atoi(argv[4]); uint32_t nwg = argc > 5 ? std::atoi(argv[5]) : 256; uint32_t wgs = argc > 6 ? std::atoi(argv[6]) : 1024;
    if (nwg == 0 || wgs == 0 || size_t(nwg) * wgs > size_t(32) * 64 * 32 * 4) { std::fprintf(stderr, "work-groups x work-group size must be 1..262144\n"); return 2; }
    CK(zeInit(ZE_INIT_FLAG_GPU_ONLY));
    uint32_t nd = 1; ze_driver_handle_t drv; CK(zeDriverGet(&nd, &drv));
    uint32_t ndev = 0; CK(zeDeviceGet(drv, &ndev, nullptr)); std::vector<ze_device_handle_t> devs(ndev); CK(zeDeviceGet(drv, &ndev, devs.data()));
    ze_device_handle_t dev = devs.at(di);
    ze_pci_ext_properties_t pci{ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES}; zeDevicePciGetPropertiesExt(dev, &pci);
    ze_context_desc_t cd{ZE_STRUCTURE_TYPE_CONTEXT_DESC}; ze_context_handle_t ctx; CK(zeContextCreate(drv, &cd, &ctx));
    std::ifstream f(path, std::ios::binary); std::vector<uint8_t> bin((std::istreambuf_iterator<char>(f)), {});
    ze_module_desc_t md{ZE_STRUCTURE_TYPE_MODULE_DESC}; md.format = ZE_MODULE_FORMAT_NATIVE; md.inputSize = bin.size(); md.pInputModule = bin.data();
    ze_module_handle_t mod; ze_module_build_log_handle_t log; CK(zeModuleCreate(ctx, dev, &md, &mod, &log));
    ze_kernel_desc_t kd{ZE_STRUCTURE_TYPE_KERNEL_DESC}; kd.pKernelName = "fma2"; ze_kernel_handle_t k; CK(zeKernelCreate(mod, &kd, &k));
    const size_t n = size_t(32) * 64 * 32 * 4;  // 32 Xe cores x 64 threads x SIMD32 x 4 waves
    ze_device_mem_alloc_desc_t dd{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
    void *A, *C; CK(zeMemAllocDevice(ctx, &dd, n * 2, 64, dev, &A)); CK(zeMemAllocDevice(ctx, &dd, n * 2, 64, dev, &C));
    ze_command_queue_desc_t qd{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC}; qd.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
    ze_command_list_handle_t cl; CK(zeCommandListCreateImmediate(ctx, dev, &qd, &cl));
    std::vector<uint16_t> ha(n), hc(n, 0x3800);  // C = 0.5
    auto reset = [&]() { for (size_t i = 0; i < n; ++i) ha[i] = 0x3C00; CK(zeCommandListAppendMemoryCopy(cl, A, ha.data(), n * 2, nullptr, 0, nullptr)); };
    CK(zeCommandListAppendMemoryCopy(cl, C, hc.data(), n * 2, nullptr, 0, nullptr));
    uint16_t s = 0x3800;  // 0.5 -> chains converge to 1.0
    CK(zeKernelSetGroupSize(k, wgs, 1, 1));
    CK(zeKernelSetArgumentValue(k, 0, sizeof(A), &A)); CK(zeKernelSetArgumentValue(k, 1, 2, &s));
    CK(zeKernelSetArgumentValue(k, 2, sizeof(C), &C)); CK(zeKernelSetArgumentValue(k, 3, 4, &iters));
    ze_group_count_t gc{nwg, 1, 1};
    std::vector<double> tf;
    for (int r = 0; r <= reps; ++r) {
        reset();
        auto t0 = std::chrono::steady_clock::now();
        CK(zeCommandListAppendLaunchKernel(cl, k, &gc, nullptr, 0, nullptr));
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (r) tf.push_back(2.0 * double(iters) * double(nwg) * double(wgs) / sec / 1e12);
    }
    CK(zeCommandListAppendMemoryCopy(cl, ha.data(), A, n * 2, nullptr, 0, nullptr));
    uint64_t sum = 0; for (size_t i = 0; i < n; ++i) sum = sum * 31 + ha[i];
    std::sort(tf.begin(), tf.end());
    std::printf("%s dev%d pci %04x:%02x:%02x.%x iters %u: TFLOPS min %.2f med %.2f max %.2f, out[0]=0x%04x checksum %016llx\n", path, di,
                pci.address.domain, pci.address.bus, pci.address.device, pci.address.function, iters, tf.front(), tf[tf.size() / 2], tf.back(), ha[0], (unsigned long long)sum);
    return 0;
}
