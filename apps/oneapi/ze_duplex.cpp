// ze_duplex: host<->device copy bandwidth with each direction pinned to a chosen Level Zero engine.
// Lists the command queue groups (engines) of a device, then times h2d and d2h copies, alone and at the same time,
// on (ordinal, index) pairs given on the command line. Answers whether simultaneous h2d + d2h is limited by one
// copy engine or by the link.
// Build: g++ -O2 -std=c++17 ze_duplex.cpp -lze_loader -o ze_duplex
// Usage: ze_duplex DEVICE BYTES REPS CASE...    CASE = h2d@ORD.IDX | d2h@ORD.IDX | h2d@ORD.IDX+d2h@ORD.IDX
#include <level_zero/ze_api.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define ZE(x)                                                                              \
    do {                                                                                   \
        ze_result_t r_ = (x);                                                              \
        if (r_ != ZE_RESULT_SUCCESS) {                                                     \
            std::fprintf(stderr, "%s:%d %s failed: 0x%x\n", __FILE__, __LINE__, #x, r_);   \
            std::exit(1);                                                                  \
        }                                                                                  \
    } while (0)

struct Leg { bool h2d; uint32_t ord, idx; };

static std::vector<Leg> parse(const std::string& c) {
    std::vector<Leg> legs;
    size_t p = 0;
    while (p < c.size()) {
        size_t e = c.find('+', p);
        std::string s = c.substr(p, e == std::string::npos ? std::string::npos : e - p);
        Leg l{};
        l.h2d = s.rfind("h2d@", 0) == 0;
        if (!l.h2d && s.rfind("d2h@", 0) != 0) { std::fprintf(stderr, "bad case %s\n", s.c_str()); std::exit(1); }
        if (std::sscanf(s.c_str() + 4, "%u.%u", &l.ord, &l.idx) != 2) { std::fprintf(stderr, "bad case %s\n", s.c_str()); std::exit(1); }
        legs.push_back(l);
        if (e == std::string::npos) break;
        p = e + 1;
    }
    return legs;
}

int main(int argc, char** argv) {
    if (argc < 5) { std::fprintf(stderr, "usage: %s DEVICE BYTES REPS CASE...\n", argv[0]); return 1; }
    const uint32_t devIdx = std::atoi(argv[1]);
    const size_t bytes = std::strtoull(argv[2], nullptr, 0);
    const int reps = std::atoi(argv[3]);

    ZE(zeInit(ZE_INIT_FLAG_GPU_ONLY));
    uint32_t nd = 1;
    ze_driver_handle_t drv;
    ZE(zeDriverGet(&nd, &drv));
    uint32_t ndev = 0;
    ZE(zeDeviceGet(drv, &ndev, nullptr));
    std::vector<ze_device_handle_t> devs(ndev);
    ZE(zeDeviceGet(drv, &ndev, devs.data()));
    ze_device_handle_t dev = devs.at(devIdx);
    ze_device_properties_t dp{ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES};
    ZE(zeDeviceGetProperties(dev, &dp));
    std::printf("info,device %u: %s\n", devIdx, dp.name);

    uint32_t ng = 0;
    ZE(zeDeviceGetCommandQueueGroupProperties(dev, &ng, nullptr));
    std::vector<ze_command_queue_group_properties_t> gp(ng, {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES});
    ZE(zeDeviceGetCommandQueueGroupProperties(dev, &ng, gp.data()));
    for (uint32_t i = 0; i < ng; ++i) {
        const auto f = gp[i].flags;
        std::printf("group,ordinal %u,numQueues %u,flags%s%s%s%s\n", i, gp[i].numQueues,
                    (f & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) ? " compute" : "",
                    (f & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) ? " copy" : "",
                    (f & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COOPERATIVE_KERNELS) ? " cooperative" : "",
                    (f & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_METRICS) ? " metrics" : "");
    }

    ze_context_desc_t cd{ZE_STRUCTURE_TYPE_CONTEXT_DESC};
    ze_context_handle_t ctx;
    ZE(zeContextCreate(drv, &cd, &ctx));
    ze_host_mem_alloc_desc_t hd{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC};
    ze_device_mem_alloc_desc_t dd{ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC};
    void *hSrc, *hDst, *dSrc, *dDst;
    ZE(zeMemAllocHost(ctx, &hd, bytes, 4096, &hSrc));
    ZE(zeMemAllocHost(ctx, &hd, bytes, 4096, &hDst));
    ZE(zeMemAllocDevice(ctx, &dd, bytes, 4096, dev, &dSrc));
    ZE(zeMemAllocDevice(ctx, &dd, bytes, 4096, dev, &dDst));
    std::memset(hSrc, 1, bytes);
    std::memset(hDst, 0, bytes);

    std::printf("hdr,case,bytes,reps,GBps_total_min,GBps_total_med,GBps_total_max\n");
    for (int a = 4; a < argc; ++a) {
        auto legs = parse(argv[a]);
        std::vector<ze_command_list_handle_t> lists;
        for (auto& l : legs) {
            if (l.ord >= ng || l.idx >= gp[l.ord].numQueues) { std::fprintf(stderr, "no queue %u.%u\n", l.ord, l.idx); return 1; }
            ze_command_queue_desc_t qd{ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC};
            qd.ordinal = l.ord;
            qd.index = l.idx;
            qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
            ze_command_list_handle_t cl;
            ZE(zeCommandListCreateImmediate(ctx, dev, &qd, &cl));
            lists.push_back(cl);
        }
        std::vector<double> gbps;
        for (int r = 0; r <= reps; ++r) {   // r == 0 is a warm-up
            auto t0 = std::chrono::steady_clock::now();
            for (size_t i = 0; i < legs.size(); ++i) {
                if (legs[i].h2d) ZE(zeCommandListAppendMemoryCopy(lists[i], dDst, hSrc, bytes, nullptr, 0, nullptr));
                else ZE(zeCommandListAppendMemoryCopy(lists[i], hDst, dSrc, bytes, nullptr, 0, nullptr));
            }
            for (auto cl : lists) ZE(zeCommandListHostSynchronize(cl, UINT64_MAX));
            double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
            if (r) gbps.push_back(double(bytes) * legs.size() / s / 1e9);
        }
        std::sort(gbps.begin(), gbps.end());
        std::printf("csv,%s,%zu,%d,%.2f,%.2f,%.2f\n", argv[a], bytes, reps, gbps.front(), gbps[gbps.size() / 2], gbps.back());
        std::fflush(stdout);
        for (auto cl : lists) ZE(zeCommandListDestroy(cl));
    }
    zeMemFree(ctx, hSrc); zeMemFree(ctx, hDst); zeMemFree(ctx, dSrc); zeMemFree(ctx, dDst);
    zeContextDestroy(ctx);
    return 0;
}
