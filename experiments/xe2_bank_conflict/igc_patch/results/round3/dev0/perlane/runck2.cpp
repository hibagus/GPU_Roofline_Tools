// runck2: per-lane output check of the kernels of one zebin, distinct inputs per lane, several iteration counts.
// Usage: runck2 <zebin> <dev> <iters,iters,...> < spec   (spec lines from mkspec.py: "kernel elem wg sig fixed")
// Two input modes per kernel:
//   conv: A[i] = 0.25 + (i%251)/1024, C[i] = 0.125 + (i%233)/2048, D[i] = 0.0625 + (i%227)/4096, s = 0.75, t = 0.375
//         (contracting recurrences: every iteration count gives a different result)
//   neg : same A and D, C[i] = -1, s = -1, t = 0.5 (a -> -a + x has period 2 and stays exact, so lanes keep their
//         own start value through very long fixed-count loops such as the GRT copies)
// k scalars = 0.1 + 0.01*j, p = 0, n = 1, O buffers start as byte 0x5a. N = 65536 lanes (+4096 elements slack).
// Kernels with fixed = 1 (compile-time loop count) are run once per mode (iteration value 1, ignored).
// Output line: CK2 <kernel> <mode> <iters> checksum <hash of the N output elements> distinct <distinct output values>
//              changed <output elements that differ from their start value>
#include <level_zero/ze_api.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <set>
#include <sstream>
#include <string>
#include <vector>
#define CK(x) do { ze_result_t r_ = (x); if (r_ != ZE_RESULT_SUCCESS) { std::fprintf(stderr, "%s -> 0x%x\n", #x, r_); std::exit(1); } } while (0)
static uint16_t f2h(float f) {  // round-to-nearest-even float->half (normal values and +-0 only)
    uint32_t x; std::memcpy(&x, &f, 4); uint32_t s = (x >> 16) & 0x8000; int e = int((x >> 23) & 0xff) - 127 + 15;
    uint32_t m = x & 0x7fffff; if ((x & 0x7fffffff) == 0 || e <= 0) return s; uint32_t h = s | (e << 10) | (m >> 13);
    uint32_t r = m & 0x1fff; if (r > 0x1000 || (r == 0x1000 && (h & 1))) h++; return h;
}
int main(int argc, char** argv) {
    if (argc < 4) { std::fprintf(stderr, "usage: %s zebin dev iters,iters,... < spec\n", argv[0]); return 2; }
    const char* path = argv[1]; int di = std::atoi(argv[2]);
    std::vector<uint32_t> itl; { std::stringstream ss(argv[3]); std::string t; while (std::getline(ss, t, ',')) itl.push_back(std::strtoul(t.c_str(), 0, 0)); }
    CK(zeInit(ZE_INIT_FLAG_GPU_ONLY));
    uint32_t nd = 1; ze_driver_handle_t drv; CK(zeDriverGet(&nd, &drv));
    uint32_t ndev = 0; CK(zeDeviceGet(drv, &ndev, nullptr)); std::vector<ze_device_handle_t> devs(ndev); CK(zeDeviceGet(drv, &ndev, devs.data()));
    ze_device_handle_t dev = devs.at(di);
    ze_pci_ext_properties_t pci{ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES}; CK(zeDevicePciGetPropertiesExt(dev, &pci));
    std::printf("# %s dev%d pci %04x:%02x:%02x.%x\n", path, di, pci.address.domain, pci.address.bus, pci.address.device, pci.address.function);
    ze_context_desc_t cd{ZE_STRUCTURE_TYPE_CONTEXT_DESC}; ze_context_handle_t ctx; CK(zeContextCreate(drv, &cd, &ctx));
    std::ifstream f(path, std::ios::binary); std::vector<uint8_t> bin((std::istreambuf_iterator<char>(f)), {});
    ze_module_desc_t md{ZE_STRUCTURE_TYPE_MODULE_DESC}; md.format = ZE_MODULE_FORMAT_NATIVE; md.inputSize = bin.size(); md.pInputModule = bin.data();
    ze_module_handle_t mod; ze_module_build_log_handle_t log; CK(zeModuleCreate(ctx, dev, &md, &mod, &log));
    ze_command_queue_desc_t qd{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC}; qd.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
    ze_command_list_handle_t cl; CK(zeCommandListCreateImmediate(ctx, dev, &qd, &cl));
    const size_t N = 65536, NA = N + 4096;
    ze_device_mem_alloc_desc_t dd{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
    std::string line;
    while (std::getline(std::cin, line)) {
        std::istringstream ls(line); std::string kn, el, sig; uint32_t wg; int fixed;
        if (!(ls >> kn >> el >> wg >> sig >> fixed)) continue;
        const size_t es = el == "h" ? 2 : el == "f" ? 4 : 8;
        auto put = [&](uint8_t* p, double v) {
            if (es == 2) { uint16_t h = f2h(float(v)); std::memcpy(p, &h, 2); }
            else if (es == 4) { float x = float(v); std::memcpy(p, &x, 4); } else std::memcpy(p, &v, 8);
        };
        ze_kernel_desc_t kd{ZE_STRUCTURE_TYPE_KERNEL_DESC}; kd.pKernelName = kn.c_str(); ze_kernel_handle_t k; CK(zeKernelCreate(mod, &kd, &k));
        CK(zeKernelSetGroupSize(k, wg, 1, 1));
        for (int mode = 0; mode < 2; ++mode) {
            std::vector<uint32_t> its = fixed ? std::vector<uint32_t>{1} : itl;
            for (uint32_t iters : its) {
                std::vector<void*> bufs; void* outp = nullptr; std::vector<uint8_t> out0; uint32_t a = 0; int nc = 0, nk = 0;
                for (char ch : sig) {
                    if (ch == 'A' || ch == 'O' || ch == 'C' || ch == 'D') {
                        std::vector<uint8_t> h(NA * es);
                        for (size_t i = 0; i < NA; ++i) {
                            double v;
                            if (ch == 'A') v = 0.25 + double(i % 251) / 1024;
                            else if (ch == 'O') { std::memset(&h[i * es], 0x5a, es); continue; }
                            else if (ch == 'C' && nc == 0) v = mode ? -1.0 : 0.125 + double(i % 233) / 2048;
                            else v = 0.0625 + double(i % 227) / 4096;
                            put(&h[i * es], v);
                        }
                        if (ch == 'C' || ch == 'D') nc++;
                        void* p; CK(zeMemAllocDevice(ctx, &dd, NA * es, 64, dev, &p));
                        CK(zeCommandListAppendMemoryCopy(cl, p, h.data(), NA * es, nullptr, 0, nullptr));
                        if (ch == 'A' || ch == 'O') { outp = p; out0 = h; }
                        bufs.push_back(p); CK(zeKernelSetArgumentValue(k, a++, sizeof(p), &p));
                    } else if (ch == 's' || ch == 't' || ch == 'k') {
                        double v = ch == 's' ? (mode ? -1.0 : 0.75) : ch == 't' ? (mode ? 0.5 : 0.375) : 0.1 + 0.01 * nk++;
                        uint8_t b[8]; put(b, v); CK(zeKernelSetArgumentValue(k, a++, es, b));
                    } else if (ch == 'p') { uint64_t z = 0; CK(zeKernelSetArgumentValue(k, a++, 8, &z)); }
                    else if (ch == 'u') { CK(zeKernelSetArgumentValue(k, a++, 4, &iters)); }
                    else if (ch == 'n') { uint32_t one = 1; CK(zeKernelSetArgumentValue(k, a++, 4, &one)); }
                    else { std::fprintf(stderr, "bad sig %s\n", sig.c_str()); return 2; }
                }
                ze_group_count_t gc{uint32_t(N / wg), 1, 1};
                CK(zeCommandListAppendLaunchKernel(cl, k, &gc, nullptr, 0, nullptr));
                std::vector<uint8_t> o(N * es);
                CK(zeCommandListAppendMemoryCopy(cl, o.data(), outp, N * es, nullptr, 0, nullptr));
                uint64_t sum = 1469598103934665603ull; for (size_t i = 0; i < N * es; ++i) sum = (sum ^ o[i]) * 1099511628211ull;
                std::set<std::string> dist; size_t chg = 0;
                for (size_t i = 0; i < N; ++i) { std::string v((char*)&o[i * es], es); dist.insert(v); chg += std::memcmp(&o[i * es], &out0[i * es], es) != 0; }
                std::printf("CK2 %s %s %u checksum %016llx distinct %zu changed %zu\n", kn.c_str(), mode ? "neg" : "conv", iters,
                            (unsigned long long)sum, dist.size(), chg);
                std::fflush(stdout);
                for (void* p : bufs) CK(zeMemFree(ctx, p));
            }
        }
        CK(zeKernelDestroy(k));
    }
    return 0;
}
