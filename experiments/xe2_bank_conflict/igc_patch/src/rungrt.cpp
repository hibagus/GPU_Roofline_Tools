// Level Zero runner for grtrep.cl (OpenCL copies of the GPU_Roofline_Tools vector FMA kernels) and IGA-renamed zebins
// of them. Geometry as GRT's batch point: 16 sub-groups x 128 work-groups. A = 1, B = C = 0.5, s1 = s2 = 0.5 (GRT values).
// Reports TFLOP/s (wall clock, 2 * NUM_LOOPS * work-items) and a checksum of A after the last launch.
// Usage: rungrt <zebin> <kernel g_<op>_<half|float>_sg<N>_ilp<K>> <dev> <reps> [num_loops=67108864]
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
    if (argc < 5) { std::fprintf(stderr, "usage: %s zebin kernel dev reps [num_loops]\n", argv[0]); return 2; }
    const char* path = argv[1]; std::string kn = argv[2]; int di = std::atoi(argv[3]); int reps = std::atoi(argv[4]);
    double nl = argc > 5 ? std::atof(argv[5]) : 67108864.0;
    const bool isHalf = kn.find("_half_") != std::string::npos;
    const int sg = kn.find("_sg16_") != std::string::npos ? 16 : 32;
    const size_t es = isHalf ? 2 : 4;
    CK(zeInit(ZE_INIT_FLAG_GPU_ONLY));
    uint32_t nd = 1; ze_driver_handle_t drv; CK(zeDriverGet(&nd, &drv));
    uint32_t ndev = 0; CK(zeDeviceGet(drv, &ndev, nullptr)); std::vector<ze_device_handle_t> devs(ndev); CK(zeDeviceGet(drv, &ndev, devs.data()));
    ze_device_handle_t dev = devs.at(di);
    ze_pci_ext_properties_t pci{ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES}; zeDevicePciGetPropertiesExt(dev, &pci);
    ze_context_desc_t cd{ZE_STRUCTURE_TYPE_CONTEXT_DESC}; ze_context_handle_t ctx; CK(zeContextCreate(drv, &cd, &ctx));
    std::ifstream f(path, std::ios::binary); std::vector<uint8_t> bin((std::istreambuf_iterator<char>(f)), {});
    ze_module_desc_t md{ZE_STRUCTURE_TYPE_MODULE_DESC}; md.format = ZE_MODULE_FORMAT_NATIVE; md.inputSize = bin.size(); md.pInputModule = bin.data();
    ze_module_handle_t mod; ze_module_build_log_handle_t log; CK(zeModuleCreate(ctx, dev, &md, &mod, &log));
    ze_kernel_desc_t kd{ZE_STRUCTURE_TYPE_KERNEL_DESC}; kd.pKernelName = kn.c_str(); ze_kernel_handle_t k; CK(zeKernelCreate(mod, &kd, &k));
    const uint32_t wg = 16 * sg; const size_t n = size_t(wg) * 128;
    ze_device_mem_alloc_desc_t dd{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
    void *A, *B, *C; CK(zeMemAllocDevice(ctx, &dd, n * es, 64, dev, &A)); CK(zeMemAllocDevice(ctx, &dd, n * es, 64, dev, &B));
    CK(zeMemAllocDevice(ctx, &dd, n * es, 64, dev, &C));
    ze_command_queue_desc_t qd{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC}; qd.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
    ze_command_list_handle_t cl; CK(zeCommandListCreateImmediate(ctx, dev, &qd, &cl));
    std::vector<uint8_t> one(n * es), half_(n * es);
    for (size_t i = 0; i < n; ++i) {
        if (isHalf) { uint16_t o = 0x3C00, h = 0x3800; std::memcpy(&one[i * 2], &o, 2); std::memcpy(&half_[i * 2], &h, 2); }
        else { float o = 1.f, h = 0.5f; std::memcpy(&one[i * 4], &o, 4); std::memcpy(&half_[i * 4], &h, 4); }
    }
    CK(zeCommandListAppendMemoryCopy(cl, B, half_.data(), n * es, nullptr, 0, nullptr));
    CK(zeCommandListAppendMemoryCopy(cl, C, half_.data(), n * es, nullptr, 0, nullptr));
    uint16_t sh = 0x3800; float sf = 0.5f; const void* sp = isHalf ? (const void*)&sh : (const void*)&sf; uint32_t unused = 0;
    CK(zeKernelSetArgumentValue(k, 0, sizeof(A), &A)); CK(zeKernelSetArgumentValue(k, 1, sizeof(B), &B));
    CK(zeKernelSetArgumentValue(k, 2, sizeof(C), &C)); CK(zeKernelSetArgumentValue(k, 3, es, sp));
    CK(zeKernelSetArgumentValue(k, 4, es, sp)); CK(zeKernelSetArgumentValue(k, 5, 4, &unused));
    CK(zeKernelSetGroupSize(k, wg, 1, 1));
    ze_group_count_t gc{128, 1, 1};
    std::vector<double> tf;
    for (int r = 0; r <= reps; ++r) {
        CK(zeCommandListAppendMemoryCopy(cl, A, one.data(), n * es, nullptr, 0, nullptr));
        auto t0 = std::chrono::steady_clock::now();
        CK(zeCommandListAppendLaunchKernel(cl, k, &gc, nullptr, 0, nullptr));
        double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (r) tf.push_back(2.0 * nl * double(n) / sec / 1e12);
    }
    std::vector<uint8_t> o(n * es);
    CK(zeCommandListAppendMemoryCopy(cl, o.data(), A, n * es, nullptr, 0, nullptr));
    uint64_t sum = 0; for (size_t i = 0; i < n * es; ++i) sum = sum * 31 + o[i];
    std::sort(tf.begin(), tf.end());
    std::printf("%s %s dev%d pci %04x:%02x:%02x.%x: TFLOPS min %.3f med %.3f max %.3f, checksum %016llx\n", path, kn.c_str(), di,
                pci.address.domain, pci.address.bus, pci.address.device, pci.address.function, tf.front(), tf[tf.size() / 2], tf.back(),
                (unsigned long long)sum);
    return 0;
}
