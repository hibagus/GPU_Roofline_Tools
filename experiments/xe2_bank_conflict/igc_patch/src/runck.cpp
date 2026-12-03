// Correctness check for renamed zebins: distinct per-lane inputs, small iteration counts, checksum of A.
// Usage: runck <zebin> <kernel> <dev> <iters> <sig>   sig: letters in argument order, A=output buffer, C/D=input
// buffers, s/t=scalar of the element type, u=uint iters. Element type is float if the kernel name contains _float_.
#include <level_zero/ze_api.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
#define CK(x) do { ze_result_t r_ = (x); if (r_ != ZE_RESULT_SUCCESS) { std::fprintf(stderr, "%s -> 0x%x\n", #x, r_); std::exit(1); } } while (0)
static uint16_t f2h(float f) {  // round-to-nearest-even float->half for normal values used here
    uint32_t x; std::memcpy(&x, &f, 4); uint32_t s = (x >> 16) & 0x8000; int e = int((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffff; if (e <= 0) return s; uint32_t h = s | (e << 10) | (m >> 13);
    uint32_t r = m & 0x1fff; if (r > 0x1000 || (r == 0x1000 && (h & 1))) h++; return h;
}
int main(int argc, char** argv) {
    if (argc < 6) { std::fprintf(stderr, "usage: %s zebin kernel dev iters sig\n", argv[0]); return 2; }
    const char* path = argv[1]; std::string kn = argv[2]; int di = std::atoi(argv[3]); uint32_t iters = std::strtoul(argv[4], 0, 0);
    std::string sig = argv[5];
    const bool isHalf = kn.find("_float_") == std::string::npos; const size_t es = isHalf ? 2 : 4;
    CK(zeInit(ZE_INIT_FLAG_GPU_ONLY));
    uint32_t nd = 1; ze_driver_handle_t drv; CK(zeDriverGet(&nd, &drv));
    uint32_t ndev = 0; CK(zeDeviceGet(drv, &ndev, nullptr)); std::vector<ze_device_handle_t> devs(ndev); CK(zeDeviceGet(drv, &ndev, devs.data()));
    ze_device_handle_t dev = devs.at(di);
    ze_context_desc_t cd{ZE_STRUCTURE_TYPE_CONTEXT_DESC}; ze_context_handle_t ctx; CK(zeContextCreate(drv, &cd, &ctx));
    std::ifstream f(path, std::ios::binary); std::vector<uint8_t> bin((std::istreambuf_iterator<char>(f)), {});
    ze_module_desc_t md{ZE_STRUCTURE_TYPE_MODULE_DESC}; md.format = ZE_MODULE_FORMAT_NATIVE; md.inputSize = bin.size(); md.pInputModule = bin.data();
    ze_module_handle_t mod; ze_module_build_log_handle_t log; CK(zeModuleCreate(ctx, dev, &md, &mod, &log));
    ze_kernel_desc_t kd{ZE_STRUCTURE_TYPE_KERNEL_DESC}; kd.pKernelName = kn.c_str(); ze_kernel_handle_t k; CK(zeKernelCreate(mod, &kd, &k));
    const size_t n = size_t(1024) * 64;
    ze_device_mem_alloc_desc_t dd{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
    ze_command_queue_desc_t qd{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC}; qd.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
    ze_command_list_handle_t cl; CK(zeCommandListCreateImmediate(ctx, dev, &qd, &cl));
    auto fill = [&](std::vector<uint8_t>& h, float base, int mod_, float step) {
        h.resize(n * es);
        for (size_t i = 0; i < n; ++i) { float v = base + float(i % mod_) * step;
            if (isHalf) { uint16_t hv = f2h(v); std::memcpy(&h[i * 2], &hv, 2); } else std::memcpy(&h[i * 4], &v, 4); }
    };
    std::vector<void*> bufs; std::vector<uint8_t> hA;
    uint32_t a = 0; int nb = 0; float sc[2] = {0.75f, 0.375f}; int ns = 0;
    for (char ch : sig) {
        if (ch == 'A' || ch == 'C' || ch == 'D') {
            void* p; CK(zeMemAllocDevice(ctx, &dd, n * es, 64, dev, &p)); std::vector<uint8_t> h;
            if (ch == 'A') { fill(h, 0.25f, 37, 1.0f / 64); hA = h; } else if (ch == 'C') fill(h, 0.125f, 29, 1.0f / 128); else fill(h, 0.0625f, 23, 1.0f / 256);
            CK(zeCommandListAppendMemoryCopy(cl, p, h.data(), n * es, nullptr, 0, nullptr));
            if (ch == 'A') bufs.insert(bufs.begin(), p); else bufs.push_back(p);
            CK(zeKernelSetArgumentValue(k, a++, sizeof(p), &p)); nb++;
        } else if (ch == 's' || ch == 't') {
            float v = sc[ns++ & 1]; uint16_t hv = f2h(v);
            if (isHalf) CK(zeKernelSetArgumentValue(k, a++, 2, &hv)); else CK(zeKernelSetArgumentValue(k, a++, 4, &v));
        } else if (ch == 'u') { CK(zeKernelSetArgumentValue(k, a++, 4, &iters)); }
    }
    CK(zeKernelSetGroupSize(k, 1024, 1, 1));
    ze_group_count_t gc{uint32_t(n / 1024), 1, 1};
    CK(zeCommandListAppendLaunchKernel(cl, k, &gc, nullptr, 0, nullptr));
    std::vector<uint8_t> o(n * es);
    CK(zeCommandListAppendMemoryCopy(cl, o.data(), bufs[0], n * es, nullptr, 0, nullptr));
    uint64_t sum = 0; for (size_t i = 0; i < n * es; ++i) sum = sum * 31 + o[i];
    size_t diff = 0; for (size_t i = 0; i < n * es; ++i) diff += (o[i] != hA[i]);
    std::printf("CK %s %s iters %u checksum %016llx changed_bytes %zu\n", path, kn.c_str(), iters, (unsigned long long)sum, diff);
    return 0;
}
