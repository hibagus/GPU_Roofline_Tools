// intel_xe_memory (v2): memory-hierarchy and transfer microbenchmarks for Intel Xe GPUs (SYCL / Level Zero).
//
//   latency  pointer chase (one work-item; 64-bit pointers, so no address arithmetic between dependent loads) over a
//            random cyclic permutation with one element per STRIDE bytes; >= 2 full laps per measurement (the first rep
//            is a full-lap warm-up). --variant pagelocal: random within each 2 MB page, pages in order (TLB control).
//   slmlat   the same chase in shared local memory through byte offsets (no ALU between loads); the SLM fill is
//            subtracted with a 16-load run. Both chases run 16 hops per loop iteration.
//   bw       bandwidth over a working set: read / write / copy / triad. Work-group w streams its own contiguous slice of
//            Nw elements cyclically (disjoint slices: no address is shared between work-groups, no cross-core reuse).
//            --mapping part (default): the working set is split over --nwg slices (aggregate footprint = ws).
//            --mapping private: every work-group gets its own ws-byte region (per-core footprint = ws, aggregate nwg*ws).
//            Use --wg 1024 --nwg 32 for one resident work-group per Xe core (B70: 32 cores x 64 threads x SIMD16), or
//            --nwg 1 for one Xe core. --load block (default): sub-group block loads/stores (one 256 B message per
//            sub-group, scalar address math); --load gather: per-lane 16 B accesses (per-lane a64 addresses).
//            Copy/triad issue 8 (16) loads before their stores. Data are random (incompressible). STREAM convention:
//            copy counts 2 arrays, triad 3; write counts the stored bytes (stores bypass L1 by default).
//   slmbw    SLM read bandwidth (8 loads per unrolled step, uint32 counter); the per-work-group SLM fill is subtracted.
//   xfer     host <-> device: h2d, d2h, bidir (two copy-engine memcpys), bidir_ccs (h2d memcpy on the copy engine while
//            a kernel on the compute engine writes device data to host memory); pinned (malloc_host) or --pageable.
//            Reports event and wall-clock bandwidth.
//   d2d      device -> device: same-device memcpy (b/t and read+write traffic 2b/t), peer push / pull / both directions.
//
// Every point: a ~0.3 s spin-up kernel (--no-spinup to skip), REPS+1 timed runs (the first is a warm-up),
// min/median/max/n, and the GPU clock (act_freq sampled every ~5 ms from sysfs while the point runs; busy samples only)
// as min/median/max MHz. Lines: "info,", "hdr,", "csv,".
// Build standalone: icpx -fsycl -O3 -fp-model=precise -o intel_xe_mem intel_xe_memory.cpp
#include <sycl/sycl.hpp>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <mutex>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>
#include <dirent.h>

using u4 = sycl::uint4;
using f4 = sycl::float4;

struct Opt {
    std::string test = "bw", op = "read", mapping = "part", load = "block", variant = "random";
    int dev = 0, dev2 = 1;
    size_t min_bytes = 4096, max_bytes = size_t(1) << 31;
    int steps_per_octave = 2;
    size_t stride = 64, chase = 1 << 20;
    int wg = 1024, nwg = 32;
    double target_gb = 8.0;
    int reps = 5;
    bool pinned = true, spinup = true;
};

static void usage() {
    std::printf(
        "intel_xe_mem --test latency|slmlat|bw|slmbw|xfer|d2d\n"
        "  [--op read|write|copy|triad | h2d|d2h|bidir|bidir_ccs] [--mapping part|private] [--load block|gather]\n"
        "  [--variant random|pagelocal] [--device N] [--device2 N] [--min B] [--max B] [--steps K]\n"
        "  [--stride B] [--chase N] [--wg N] [--nwg N] [--gb GB] [--reps N] [--pageable] [--no-spinup]\n");
}

static Opt parse(int argc, char** argv) {
    Opt o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> const char* { if (i + 1 >= argc) { usage(); std::exit(1); } return argv[++i]; };
        if (a == "--test") o.test = next();
        else if (a == "--op") o.op = next();
        else if (a == "--mapping") o.mapping = next();
        else if (a == "--load") o.load = next();
        else if (a == "--variant") o.variant = next();
        else if (a == "--device") o.dev = std::atoi(next());
        else if (a == "--device2") o.dev2 = std::atoi(next());
        else if (a == "--min") o.min_bytes = std::strtoull(next(), nullptr, 0);
        else if (a == "--max") o.max_bytes = std::strtoull(next(), nullptr, 0);
        else if (a == "--steps") o.steps_per_octave = std::atoi(next());
        else if (a == "--stride") o.stride = std::strtoull(next(), nullptr, 0);
        else if (a == "--chase") o.chase = std::strtoull(next(), nullptr, 0);
        else if (a == "--wg") o.wg = std::atoi(next());
        else if (a == "--nwg") o.nwg = std::atoi(next());
        else if (a == "--gb") o.target_gb = std::atof(next());
        else if (a == "--reps") o.reps = std::atoi(next());
        else if (a == "--pageable") o.pinned = false;
        else if (a == "--no-spinup") o.spinup = false;
        else { usage(); std::exit(a == "--help" || a == "-h" ? 0 : 1); }
    }
    return o;
}

// ------------------------------------------------------------------------------------------------ timing + stats
static double ev_ms(const sycl::event& e) {
    auto s = e.get_profiling_info<sycl::info::event_profiling::command_start>();
    auto t = e.get_profiling_info<sycl::info::event_profiling::command_end>();
    return double(t - s) * 1e-6;
}
static double span_ms(const sycl::event& a, const sycl::event& b) {
    auto s = std::min(a.get_profiling_info<sycl::info::event_profiling::command_start>(),
                      b.get_profiling_info<sycl::info::event_profiling::command_start>());
    auto t = std::max(a.get_profiling_info<sycl::info::event_profiling::command_end>(),
                      b.get_profiling_info<sycl::info::event_profiling::command_end>());
    return double(t - s) * 1e-6;
}
static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
struct Stat { double mn, med, mx; size_t n; };
static Stat stats(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return {v.front(), v[v.size() / 2], v.back(), v.size()};
}
static std::string fmt(const Stat& s, const char* f = "%.2f") {
    char x[48];
    std::string r;
    std::snprintf(x, sizeof x, f, s.mn); r += x; r += ",";
    std::snprintf(x, sizeof x, f, s.med); r += x; r += ",";
    std::snprintf(x, sizeof x, f, s.mx); r += x;
    std::snprintf(x, sizeof x, ",%zu", s.n); r += x;
    return r;
}

// ------------------------------------------------------------------------------------------------ clock sampler
// act_freq of the GPU's gt0 (MHz; 0 = in RC6), sampled every ~5 ms by a host thread while a point runs.
struct ClockSampler {
    std::string path;
    std::atomic<bool> on{false};
    std::thread th;
    std::mutex m;
    std::vector<double> v;
    void start() {
        if (path.empty()) return;
        { std::lock_guard<std::mutex> g(m); v.clear(); }
        on = true;
        th = std::thread([this] {
            while (on) {
                std::ifstream f(path); double x = -1; f >> x;
                if (x >= 0) { std::lock_guard<std::mutex> g(m); v.push_back(x); }
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
        });
    }
    std::string stop() {  // busy samples only (act_freq > 0)
        if (path.empty()) return "na,na,na";
        on = false; if (th.joinable()) th.join();
        std::vector<double> b = busy();
        if (b.empty()) return "0,0,0";
        auto s = stats(b);
        char r[64]; std::snprintf(r, sizeof r, "%.0f,%.0f,%.0f", s.mn, s.med, s.mx);
        return r;
    }
    std::vector<double> busy() {
        std::vector<double> b;
        std::lock_guard<std::mutex> g(m);
        for (double x : v) if (x > 0) b.push_back(x);
        return b;
    }
    double median() { auto b = busy(); return b.empty() ? 0 : stats(b).med; }
};
static ClockSampler g_clk;

static std::string read_file(const std::string& p) {
    std::ifstream f(p); std::string s; std::getline(f, s); return s;
}
static std::string card_dir_for(const sycl::device& d, std::string* bdf_out) {
    if (!d.has(sycl::aspect::ext_intel_pci_address)) return "";
    std::string bdf = d.get_info<sycl::ext::intel::info::device::pci_address>();
    if (bdf_out) *bdf_out = bdf;
    std::string drm = "/sys/bus/pci/devices/" + bdf + "/drm";
    DIR* dir = opendir(drm.c_str());
    if (!dir) return "";
    std::string card;
    while (auto* e = readdir(dir)) { std::string n = e->d_name; if (n.rfind("card", 0) == 0) card = n; }
    closedir(dir);
    return card.empty() ? "" : drm + "/" + card + "/device";
}

// ------------------------------------------------------------------------------------------------ helpers
static void spin(sycl::queue& q, const Opt& o) {  // ~0.3 s busy kernels so the clock has ramped before timing
    if (!o.spinup) return;
    uint32_t* x = sycl::malloc_device<uint32_t>(1, q);
    auto t0 = std::chrono::steady_clock::now();
    while (ms_since(t0) < 300) {
        q.parallel_for(sycl::nd_range<1>(32768, 1024), [=](sycl::nd_item<1> it) {
            uint32_t a = uint32_t(it.get_global_id(0));
            for (int i = 0; i < 20000; ++i) a = a * 1664525u + 1013904223u;
            if (a == 0x12345678u) x[0] = a;
        }).wait();
    }
    sycl::free(x, q);
}
static void fill_random(sycl::queue& q, u4* A, size_t n, uint64_t seed) {  // splitmix64, incompressible
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        uint64_t z = uint64_t(i) * 0x9E3779B97F4A7C15ull + seed;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; z ^= z >> 31;
        uint64_t y = z * 0xD6E8FEB86659FD93ull; y ^= y >> 32;
        A[i] = u4(uint32_t(z), uint32_t(z >> 32), uint32_t(y), uint32_t(y >> 32));
    }).wait();
}
static void fill_random_float(sycl::queue& q, f4* A, size_t n, uint64_t seed) {  // values in [0.5, 1.5)
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> i) {
        uint64_t z = uint64_t(i) * 0x9E3779B97F4A7C15ull + seed;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; z ^= z >> 31;
        auto u = [](uint32_t b) { return 0.5f + float(b >> 8) * (1.0f / 16777216.0f); };
        A[i] = f4(u(uint32_t(z)), u(uint32_t(z >> 16)), u(uint32_t(z >> 32)), u(uint32_t(z >> 48)));
    }).wait();
}
static std::vector<size_t> sizes(const Opt& o, size_t align) {
    std::vector<size_t> out;
    for (size_t p = 1; p <= o.max_bytes; p *= 2) {
        for (int j = 0; j < o.steps_per_octave; ++j) {
            size_t s = size_t(double(p) * std::pow(2.0, double(j) / o.steps_per_octave));
            s = std::max(align, s / align * align);
            if (s >= o.min_bytes && s <= o.max_bytes && (out.empty() || s > out.back())) out.push_back(s);
        }
    }
    return out;
}

// ------------------------------------------------------------------------------------------------ latency (global)
// 16 dependent hops per loop iteration (32-bit counter): a one-hop loop puts the loop control (64-bit compare chain and
// jmpi) on the critical path on Xe2 (+~30 clk per hop measured). Per hop the ISA is load.ugm.d64x1t -> mov.uq -> load.
static sycl::event chase(sycl::queue& q, uint64_t base, uint32_t iters, uint64_t* out) {
    return q.single_task([=]() {
        const uint64_t* p = reinterpret_cast<const uint64_t*>(base);
        for (uint32_t i = 0; i < iters; ++i) {
#pragma unroll
            for (int h = 0; h < 16; ++h) p = reinterpret_cast<const uint64_t*>(*p);
        }
        out[0] = uint64_t(reinterpret_cast<uintptr_t>(p));
    });
}
static void test_latency(sycl::queue& q, const Opt& o) {
    std::printf("hdr,test,variant,device,bytes,stride,lines,loads,ns_min,ns_med,ns_max,n,clk_min,clk_med,clk_max,cycles_med\n");
    if (o.stride < 8 || o.stride % 8) { std::fprintf(stderr, "stride must be a multiple of 8\n"); std::exit(1); }
    const size_t st8 = o.stride / 8;
    std::mt19937_64 rng(12345);
    for (size_t bytes : sizes(o, o.stride)) {
        const size_t lines = bytes / o.stride;
        if (lines < 2) continue;
        uint64_t* A = sycl::malloc_device<uint64_t>(bytes / 8, q);
        uint64_t* out = sycl::malloc_device<uint64_t>(1, q);
        const uint64_t base = uint64_t(reinterpret_cast<uintptr_t>(A));
        std::vector<uint32_t> perm(lines);
        std::iota(perm.begin(), perm.end(), 0);
        if (o.variant == "pagelocal") {
            const size_t per_page = std::max<size_t>(2, (size_t(2) << 20) / o.stride);
            for (size_t p0 = 0; p0 < lines; p0 += per_page)
                std::shuffle(perm.begin() + p0 + (p0 == 0 ? 1 : 0), perm.begin() + std::min(lines, p0 + per_page), rng);
        } else {
            std::shuffle(perm.begin() + 1, perm.end(), rng);
        }
        std::vector<uint64_t> h(bytes / 8);
        for (auto& x : h) x = rng();  // random padding
        for (size_t i = 0; i < lines; ++i) h[size_t(perm[i]) * st8] = base + uint64_t(perm[(i + 1) % lines]) * o.stride;
        q.memcpy(A, h.data(), bytes).wait();
        std::vector<uint64_t>().swap(h);
        const size_t N = (std::max(o.chase, 2 * lines) + 15) / 16 * 16;
        spin(q, o);
        std::vector<double> ns;
        g_clk.start();
        for (int r = 0; r <= o.reps; ++r) {
            auto e = chase(q, base, uint32_t(N / 16), out);
            e.wait();
            if (r) ns.push_back(ev_ms(e) * 1e6 / double(N));
        }
        std::string clk = g_clk.stop();
        auto s = stats(ns);
        std::printf("csv,latency,%s,%d,%zu,%zu,%zu,%zu,%s,%s,%.1f\n", o.variant.c_str(), o.dev, bytes, o.stride, lines, N,
                    fmt(s).c_str(), clk.c_str(), s.med * g_clk.median() * 1e-3);
        std::fflush(stdout);
        sycl::free(A, q); sycl::free(out, q);
    }
}

// ------------------------------------------------------------------------------------------------ latency (SLM)
static void test_slmlat(sycl::queue& q, const Opt& o) {
    std::printf("hdr,test,device,bytes,stride,lines,loads,ns_min,ns_med,ns_max,n,clk_min,clk_med,clk_max,cycles_med\n");
    const size_t slm_max = q.get_device().get_info<sycl::info::device::local_mem_size>();
    std::mt19937_64 rng(12345);
    Opt oo = o; oo.max_bytes = std::min(o.max_bytes, slm_max);
    for (size_t bytes : sizes(oo, o.stride)) {
        const size_t n = bytes / 4, lines = bytes / o.stride;
        if (lines < 2) continue;
        std::vector<uint32_t> perm(lines);
        std::iota(perm.begin(), perm.end(), 0);
        std::shuffle(perm.begin() + 1, perm.end(), rng);
        std::vector<uint32_t> h(n);
        for (auto& x : h) x = uint32_t(rng());
        for (size_t i = 0; i < lines; ++i) h[size_t(perm[i]) * (o.stride / 4)] = uint32_t(size_t(perm[(i + 1) % lines]) * o.stride);
        uint32_t* A = sycl::malloc_device<uint32_t>(n, q);
        uint32_t* out = sycl::malloc_device<uint32_t>(1, q);
        q.memcpy(A, h.data(), bytes).wait();
        const size_t N = (std::max(o.chase, 2 * lines) + 15) / 16 * 16;
        spin(q, o);
        std::vector<double> full, base;
        g_clk.start();
        for (int pass = 0; pass < 2; ++pass) {
            const size_t loads = pass ? 16 : N;  // baseline: fill + 16 hops
            for (int r = 0; r <= o.reps; ++r) {
                auto e = q.submit([&](sycl::handler& hd) {
                    sycl::local_accessor<uint32_t, 1> L(sycl::range<1>(n), hd);
                    hd.parallel_for(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> it) {
                        for (size_t i = it.get_local_id(0); i < n; i += 256) L[i] = A[i];
                        sycl::group_barrier(it.get_group());
                        if (it.get_local_id(0) == 0) {
                            const char* b = reinterpret_cast<const char*>(L.get_multi_ptr<sycl::access::decorated::no>().get());
                            uint32_t j = 0;
                            const uint32_t it16 = uint32_t(loads / 16);
                            for (uint32_t i = 0; i < it16; ++i) {
#pragma unroll
                                for (int hh = 0; hh < 16; ++hh) j = *reinterpret_cast<const uint32_t*>(b + j);
                            }
                            out[0] = j;
                        }
                    });
                });
                e.wait();
                if (r) (pass ? base : full).push_back(ev_ms(e) * 1e6);
            }
        }
        std::string clk = g_clk.stop();
        const double b0 = stats(base).med;
        for (auto& x : full) x = (x - b0) / double(N - 16);
        auto s = stats(full);
        std::printf("csv,slmlat,%d,%zu,%zu,%zu,%zu,%s,%s,%.1f\n", o.dev, bytes, o.stride, lines, N, fmt(s).c_str(), clk.c_str(),
                    s.med * g_clk.median() * 1e-3);
        std::fflush(stdout);
        sycl::free(A, q); sycl::free(out, q);
    }
}

// ------------------------------------------------------------------------------------------------ bandwidth
// Work-group w owns slice [w*Nw, (w+1)*Nw) of every array (Nw elements of 16 B, a power of two >= wg) and walks it
// cyclically: sub-group s of w accesses elements (s*16 + k*wg) mod Nw at step k, so the work-group touches wg*16
// contiguous bytes per step and covers its slice every Nw/wg steps. No element is shared between work-groups.
template <int MODE>  // 0 read, 1 write, 2 copy, 3 triad
static sycl::event bw_kernel(sycl::queue& q, const Opt& o, bool block, u4* A, u4* B, u4* C, u4* out, size_t Nw, uint32_t K) {
    using namespace sycl;
    const uint32_t wm = uint32_t(Nw - 1), WG = uint32_t(o.wg);
    nd_range<1> r{range<1>(size_t(o.wg) * o.nwg), range<1>(o.wg)};
    if (block) {
        return q.parallel_for(r, [=](nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
            auto sg = it.get_sub_group();
            const size_t w = it.get_group(0);
            uint32_t* Aw = reinterpret_cast<uint32_t*>(A + w * Nw);
            uint32_t* Bw = B ? reinterpret_cast<uint32_t*>(B + w * Nw) : nullptr;
            uint32_t* Cw = C ? reinterpret_cast<uint32_t*>(C + w * Nw) : nullptr;
            uint32_t off = uint32_t(sg.get_group_linear_id()) * 16u;  // the sub-group's first element (16 B units)
            auto gp = [](uint32_t* p) { return address_space_cast<access::address_space::global_space, access::decorated::yes>(p); };
            auto fp = [](uint32_t* p) {
                return address_space_cast<access::address_space::global_space, access::decorated::yes>(reinterpret_cast<float*>(p));
            };
            if constexpr (MODE == 0) {
                vec<uint32_t, 4> a0(0), a1(0), a2(0), a3(0);
                for (uint32_t k = 0; k < K; k += 8) {
                    a0 ^= sg.load<4>(gp(Aw + size_t(off) * 4)); off = (off + WG) & wm;
                    a1 ^= sg.load<4>(gp(Aw + size_t(off) * 4)); off = (off + WG) & wm;
                    a2 ^= sg.load<4>(gp(Aw + size_t(off) * 4)); off = (off + WG) & wm;
                    a3 ^= sg.load<4>(gp(Aw + size_t(off) * 4)); off = (off + WG) & wm;
                    a0 ^= sg.load<4>(gp(Aw + size_t(off) * 4)); off = (off + WG) & wm;
                    a1 ^= sg.load<4>(gp(Aw + size_t(off) * 4)); off = (off + WG) & wm;
                    a2 ^= sg.load<4>(gp(Aw + size_t(off) * 4)); off = (off + WG) & wm;
                    a3 ^= sg.load<4>(gp(Aw + size_t(off) * 4)); off = (off + WG) & wm;
                }
                auto acc = a0 ^ a1 ^ a2 ^ a3;
                if (acc.x() == 0xdeadbeefu && acc.y() == 0x1u) out[it.get_global_id(0)] = u4(acc.x(), acc.y(), acc.z(), acc.w());
            } else if constexpr (MODE == 1) {
                const uint32_t g = uint32_t(it.get_global_id(0));
                for (uint32_t k = 0; k < K; ++k) {
                    sg.store<4>(gp(Aw + size_t(off) * 4), vec<uint32_t, 4>(k, g, k ^ g, 1u));
                    off = (off + WG) & wm;
                }
            } else if constexpr (MODE == 2) {
                for (uint32_t k = 0; k < K; k += 8) {
                    uint32_t i0 = off; off = (off + WG) & wm; uint32_t i1 = off; off = (off + WG) & wm;
                    uint32_t i2 = off; off = (off + WG) & wm; uint32_t i3 = off; off = (off + WG) & wm;
                    uint32_t i4 = off; off = (off + WG) & wm; uint32_t i5 = off; off = (off + WG) & wm;
                    uint32_t i6 = off; off = (off + WG) & wm; uint32_t i7 = off; off = (off + WG) & wm;
                    auto t0 = sg.load<4>(gp(Aw + size_t(i0) * 4)); auto t1 = sg.load<4>(gp(Aw + size_t(i1) * 4));
                    auto t2 = sg.load<4>(gp(Aw + size_t(i2) * 4)); auto t3 = sg.load<4>(gp(Aw + size_t(i3) * 4));
                    auto t4 = sg.load<4>(gp(Aw + size_t(i4) * 4)); auto t5 = sg.load<4>(gp(Aw + size_t(i5) * 4));
                    auto t6 = sg.load<4>(gp(Aw + size_t(i6) * 4)); auto t7 = sg.load<4>(gp(Aw + size_t(i7) * 4));
                    sg.store<4>(gp(Bw + size_t(i0) * 4), t0); sg.store<4>(gp(Bw + size_t(i1) * 4), t1);
                    sg.store<4>(gp(Bw + size_t(i2) * 4), t2); sg.store<4>(gp(Bw + size_t(i3) * 4), t3);
                    sg.store<4>(gp(Bw + size_t(i4) * 4), t4); sg.store<4>(gp(Bw + size_t(i5) * 4), t5);
                    sg.store<4>(gp(Bw + size_t(i6) * 4), t6); sg.store<4>(gp(Bw + size_t(i7) * 4), t7);
                }
            } else {  // triad A = B + 0.5*C (float): 16 block loads, then 8 block stores
                for (uint32_t k = 0; k < K; k += 8) {
                    uint32_t i0 = off; off = (off + WG) & wm; uint32_t i1 = off; off = (off + WG) & wm;
                    uint32_t i2 = off; off = (off + WG) & wm; uint32_t i3 = off; off = (off + WG) & wm;
                    uint32_t i4 = off; off = (off + WG) & wm; uint32_t i5 = off; off = (off + WG) & wm;
                    uint32_t i6 = off; off = (off + WG) & wm; uint32_t i7 = off; off = (off + WG) & wm;
                    auto b0 = sg.load<4>(fp(Bw + size_t(i0) * 4)); auto c0 = sg.load<4>(fp(Cw + size_t(i0) * 4));
                    auto b1 = sg.load<4>(fp(Bw + size_t(i1) * 4)); auto c1 = sg.load<4>(fp(Cw + size_t(i1) * 4));
                    auto b2 = sg.load<4>(fp(Bw + size_t(i2) * 4)); auto c2 = sg.load<4>(fp(Cw + size_t(i2) * 4));
                    auto b3 = sg.load<4>(fp(Bw + size_t(i3) * 4)); auto c3 = sg.load<4>(fp(Cw + size_t(i3) * 4));
                    auto b4 = sg.load<4>(fp(Bw + size_t(i4) * 4)); auto c4 = sg.load<4>(fp(Cw + size_t(i4) * 4));
                    auto b5 = sg.load<4>(fp(Bw + size_t(i5) * 4)); auto c5 = sg.load<4>(fp(Cw + size_t(i5) * 4));
                    auto b6 = sg.load<4>(fp(Bw + size_t(i6) * 4)); auto c6 = sg.load<4>(fp(Cw + size_t(i6) * 4));
                    auto b7 = sg.load<4>(fp(Bw + size_t(i7) * 4)); auto c7 = sg.load<4>(fp(Cw + size_t(i7) * 4));
                    sg.store<4>(fp(Aw + size_t(i0) * 4), b0 + 0.5f * c0); sg.store<4>(fp(Aw + size_t(i1) * 4), b1 + 0.5f * c1);
                    sg.store<4>(fp(Aw + size_t(i2) * 4), b2 + 0.5f * c2); sg.store<4>(fp(Aw + size_t(i3) * 4), b3 + 0.5f * c3);
                    sg.store<4>(fp(Aw + size_t(i4) * 4), b4 + 0.5f * c4); sg.store<4>(fp(Aw + size_t(i5) * 4), b5 + 0.5f * c5);
                    sg.store<4>(fp(Aw + size_t(i6) * 4), b6 + 0.5f * c6); sg.store<4>(fp(Aw + size_t(i7) * 4), b7 + 0.5f * c7);
                }
            }
        });
    }
    // gather: per-lane 16 B accesses; lane l of sub-group s accesses element (s*16 + l + k*wg) mod Nw at step k
    return q.parallel_for(r, [=](nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
        const size_t w = it.get_group(0);
        u4* Aw = A + w * Nw; u4* Bw = B ? B + w * Nw : nullptr; u4* Cw = C ? C + w * Nw : nullptr;
        uint32_t off = uint32_t(it.get_local_id(0));
        if constexpr (MODE == 0) {
            u4 a0(0), a1(0), a2(0), a3(0);
            for (uint32_t k = 0; k < K; k += 8) {
                a0 ^= Aw[off]; off = (off + WG) & wm; a1 ^= Aw[off]; off = (off + WG) & wm;
                a2 ^= Aw[off]; off = (off + WG) & wm; a3 ^= Aw[off]; off = (off + WG) & wm;
                a0 ^= Aw[off]; off = (off + WG) & wm; a1 ^= Aw[off]; off = (off + WG) & wm;
                a2 ^= Aw[off]; off = (off + WG) & wm; a3 ^= Aw[off]; off = (off + WG) & wm;
            }
            u4 acc = a0 ^ a1 ^ a2 ^ a3;
            if (acc.x() == 0xdeadbeefu && acc.y() == 0x1u) out[it.get_global_id(0)] = acc;
        } else if constexpr (MODE == 1) {
            const uint32_t g = uint32_t(it.get_global_id(0));
            for (uint32_t k = 0; k < K; ++k) { Aw[off] = u4(k, g, k ^ g, 1u); off = (off + WG) & wm; }
        } else if constexpr (MODE == 2) {
            for (uint32_t k = 0; k < K; k += 8) {
                uint32_t i0 = off; off = (off + WG) & wm; uint32_t i1 = off; off = (off + WG) & wm;
                uint32_t i2 = off; off = (off + WG) & wm; uint32_t i3 = off; off = (off + WG) & wm;
                uint32_t i4 = off; off = (off + WG) & wm; uint32_t i5 = off; off = (off + WG) & wm;
                uint32_t i6 = off; off = (off + WG) & wm; uint32_t i7 = off; off = (off + WG) & wm;
                u4 t0 = Aw[i0], t1 = Aw[i1], t2 = Aw[i2], t3 = Aw[i3], t4 = Aw[i4], t5 = Aw[i5], t6 = Aw[i6], t7 = Aw[i7];
                Bw[i0] = t0; Bw[i1] = t1; Bw[i2] = t2; Bw[i3] = t3; Bw[i4] = t4; Bw[i5] = t5; Bw[i6] = t6; Bw[i7] = t7;
            }
        } else {
            f4* Af = reinterpret_cast<f4*>(Aw);
            const f4* Bf = reinterpret_cast<const f4*>(Bw);
            const f4* Cf = reinterpret_cast<const f4*>(Cw);
            for (uint32_t k = 0; k < K; k += 8) {
                uint32_t i0 = off; off = (off + WG) & wm; uint32_t i1 = off; off = (off + WG) & wm;
                uint32_t i2 = off; off = (off + WG) & wm; uint32_t i3 = off; off = (off + WG) & wm;
                uint32_t i4 = off; off = (off + WG) & wm; uint32_t i5 = off; off = (off + WG) & wm;
                uint32_t i6 = off; off = (off + WG) & wm; uint32_t i7 = off; off = (off + WG) & wm;
                f4 b0 = Bf[i0], b1 = Bf[i1], b2 = Bf[i2], b3 = Bf[i3], b4 = Bf[i4], b5 = Bf[i5], b6 = Bf[i6], b7 = Bf[i7];
                f4 c0 = Cf[i0], c1 = Cf[i1], c2 = Cf[i2], c3 = Cf[i3], c4 = Cf[i4], c5 = Cf[i5], c6 = Cf[i6], c7 = Cf[i7];
                Af[i0] = b0 + 0.5f * c0; Af[i1] = b1 + 0.5f * c1; Af[i2] = b2 + 0.5f * c2; Af[i3] = b3 + 0.5f * c3;
                Af[i4] = b4 + 0.5f * c4; Af[i5] = b5 + 0.5f * c5; Af[i6] = b6 + 0.5f * c6; Af[i7] = b7 + 0.5f * c7;
            }
        }
    });
}

static void test_bw(sycl::queue& q, const Opt& o) {
    std::printf("hdr,test,op,mapping,load,device,ws_bytes,per_wg_bytes,aggregate_bytes,wg,nwg,accesses_per_item,"
                "GBps_min,GBps_med,GBps_max,n,clk_min,clk_med,clk_max,B_per_clk_per_core_med,check\n");
    const int narr = o.op == "read" || o.op == "write" ? 1 : (o.op == "copy" ? 2 : 3);
    const int mode = o.op == "read" ? 0 : o.op == "write" ? 1 : o.op == "copy" ? 2 : 3;
    const bool priv = o.mapping == "private", block = o.load == "block";
    const size_t P = size_t(o.nwg), unit = 16 * size_t(narr);
    const size_t ncores = q.get_device().get_info<sycl::info::device::max_compute_units>() / 8;  // 8 XVE per Xe core
    const int cores = int(std::min(P, ncores));
    for (size_t Nw = size_t(o.wg); ; Nw <<= 1) {  // a slice must hold at least one work-group step
        const size_t per_wg = Nw * unit, agg = per_wg * P, ws = priv ? per_wg : agg;
        if (ws > o.max_bytes) break;
        if (ws < o.min_bytes) continue;
        const size_t N = Nw * P;  // elements per array
        const size_t Kz = size_t(o.target_gb * 1e9 / (double(o.wg) * double(P) * double(unit)));
        const uint32_t K = uint32_t(std::min<size_t>(size_t(1) << 31, std::max<size_t>(8, Kz / 8 * 8)));
        const double bytes = double(K) * o.wg * P * unit;
        u4* A = sycl::malloc_device<u4>(N, q);
        u4* B = narr > 1 ? sycl::malloc_device<u4>(N, q) : nullptr;
        u4* C = narr > 2 ? sycl::malloc_device<u4>(N, q) : nullptr;
        u4* out = sycl::malloc_device<u4>(size_t(o.wg) * P, q);
        if (!A || (narr > 1 && !B) || (narr > 2 && !C) || !out) { std::fprintf(stderr, "alloc failed at %zu\n", ws); break; }
        if (mode == 3) {
            fill_random_float(q, reinterpret_cast<f4*>(A), N, 1); fill_random_float(q, reinterpret_cast<f4*>(B), N, 2);
            fill_random_float(q, reinterpret_cast<f4*>(C), N, 3);
        } else { fill_random(q, A, N, 1); if (B) fill_random(q, B, N, 2); }
        spin(q, o);
        std::vector<double> gbs;
        g_clk.start();
        for (int rep = 0; rep <= o.reps; ++rep) {
            sycl::event e = mode == 0 ? bw_kernel<0>(q, o, block, A, B, C, out, Nw, K)
                          : mode == 1 ? bw_kernel<1>(q, o, block, A, B, C, out, Nw, K)
                          : mode == 2 ? bw_kernel<2>(q, o, block, A, B, C, out, Nw, K)
                                      : bw_kernel<3>(q, o, block, A, B, C, out, Nw, K);
            e.wait();
            if (rep) gbs.push_back(bytes / (ev_ms(e) * 1e-3) / 1e9);
        }
        std::string clk = g_clk.stop();
        std::string check = "na";  // copy: B == A; triad: A == B + 0.5*C (sampled)
        if (mode >= 2) {
            const size_t ns = std::min<size_t>(N, 4096), at = N / 2 - ns / 2;
            std::vector<u4> ha(ns), hb(ns), hc(ns);
            q.memcpy(ha.data(), A + at, ns * 16).wait(); q.memcpy(hb.data(), B + at, ns * 16).wait();
            if (C) q.memcpy(hc.data(), C + at, ns * 16).wait();
            size_t bad = 0;
            for (size_t i = 0; i < ns; ++i)
                for (int c = 0; c < 4; ++c) {
                    uint32_t ua = ha[i][c], ub = hb[i][c], uc = hc[i][c];
                    if (mode == 2) { bad += ua != ub; continue; }
                    float a, b, cc; std::memcpy(&a, &ua, 4); std::memcpy(&b, &ub, 4); std::memcpy(&cc, &uc, 4);
                    bad += std::fabs(a - (b + 0.5f * cc)) > 1e-6f * std::fabs(a);
                }
            check = bad ? "FAIL" : "ok";
        }
        auto s = stats(gbs);
        const double mhz = g_clk.median();
        const double bpc = mhz > 0 ? s.med * 1e9 / (mhz * 1e6) / cores : 0;
        std::printf("csv,bw,%s,%s,%s,%d,%zu,%zu,%zu,%d,%d,%u,%s,%s,%.1f,%s\n", o.op.c_str(), o.mapping.c_str(), o.load.c_str(), o.dev,
                    ws, per_wg, agg, o.wg, o.nwg, K, fmt(s, "%.1f").c_str(), clk.c_str(), bpc, check.c_str());
        std::fflush(stdout);
        sycl::free(A, q); if (B) sycl::free(B, q); if (C) sycl::free(C, q); sycl::free(out, q);
    }
}

// ------------------------------------------------------------------------------------------------ SLM bandwidth
static void test_slmbw(sycl::queue& q, const Opt& o) {
    std::printf("hdr,test,device,slm_bytes_per_wg,wg,nwg,GBps_min,GBps_med,GBps_max,n,clk_min,clk_med,clk_max,B_per_clk_per_core_med\n");
    const size_t slm_max = q.get_device().get_info<sycl::info::device::local_mem_size>();
    const size_t G = size_t(o.wg) * o.nwg;
    const size_t ncores = q.get_device().get_info<sycl::info::device::max_compute_units>() / 8;
    const int cores = int(std::min(size_t(o.nwg), ncores));
    u4* out = sycl::malloc_device<u4>(G, q);
    for (size_t bytes = std::max<size_t>(o.min_bytes, size_t(o.wg) * 16); bytes <= std::min(slm_max, o.max_bytes); bytes *= 2) {
        const size_t N = bytes / 16;
        const uint32_t mask = uint32_t(N - 1), wg = uint32_t(o.wg), st = wg + 16, Nn = uint32_t(N);
        const uint32_t iters = uint32_t(std::max<size_t>(16, size_t(o.target_gb * 1e9 / (double(G) * 16.0)) / 8 * 8));
        auto run = [&](uint32_t it_n) {
            return q.submit([&](sycl::handler& h) {
                sycl::local_accessor<u4, 1> L(sycl::range<1>(N), h);
                h.parallel_for(sycl::nd_range<1>(G, wg), [=](sycl::nd_item<1> it) [[sycl::reqd_sub_group_size(16)]] {
                    const uint32_t lid = uint32_t(it.get_local_id(0));
                    for (uint32_t i = lid; i < Nn; i += wg) L[i] = u4(i, i * 3u, i ^ 0x5a5a5a5au, 1u);
                    sycl::group_barrier(it.get_group());
                    u4 a0(0), a1(0), a2(0), a3(0);
                    uint32_t off = lid;
                    for (uint32_t j = 0; j < it_n; j += 8) {
                        a0 ^= L[off & mask]; off += st; a1 ^= L[off & mask]; off += st;
                        a2 ^= L[off & mask]; off += st; a3 ^= L[off & mask]; off += st;
                        a0 ^= L[off & mask]; off += st; a1 ^= L[off & mask]; off += st;
                        a2 ^= L[off & mask]; off += st; a3 ^= L[off & mask]; off += st;
                    }
                    u4 acc = a0 ^ a1 ^ a2 ^ a3;
                    if (acc.x() == 0xdeadbeefu && acc.y() == 0x1u) out[it.get_global_id(0)] = acc;
                });
            });
        };
        spin(q, o);
        std::vector<double> full, base;
        g_clk.start();
        for (int rep = 0; rep <= o.reps; ++rep) {
            auto e = run(iters); e.wait(); if (rep) full.push_back(ev_ms(e));
            auto b = run(8); b.wait(); if (rep) base.push_back(ev_ms(b));
        }
        std::string clk = g_clk.stop();
        const double b0 = stats(base).med;
        std::vector<double> gbs;
        for (double t : full) gbs.push_back(double(iters - 8) * double(G) * 16.0 / ((t - b0) * 1e-3) / 1e9);
        auto s = stats(gbs);
        const double mhz = g_clk.median();
        std::printf("csv,slmbw,%d,%zu,%d,%d,%s,%s,%.1f\n", o.dev, bytes, o.wg, o.nwg, fmt(s, "%.1f").c_str(), clk.c_str(),
                    mhz > 0 ? s.med * 1e9 / (mhz * 1e6) / cores : 0.0);
        std::fflush(stdout);
    }
    sycl::free(out, q);
}

// ------------------------------------------------------------------------------------------------ host <-> device
static void test_xfer(sycl::queue& q, sycl::queue& q2, const Opt& o) {
    std::printf("hdr,test,op,host_mem,device,bytes,GBps_event_min,GBps_event_med,GBps_event_max,n,"
                "GBps_wall_min,GBps_wall_med,GBps_wall_max,n,check\n");
    const size_t maxb = o.max_bytes;
    const bool two = o.op == "bidir" || o.op == "bidir_ccs";
    char* d = sycl::malloc_device<char>(maxb, q);
    char* d2 = two ? sycl::malloc_device<char>(maxb, q) : nullptr;
    auto halloc = [&](size_t b) -> char* {
        if (o.pinned) return sycl::malloc_host<char>(b, q);
        return static_cast<char*>(std::aligned_alloc(4096, (b + 4095) / 4096 * 4096));
    };
    auto hfree = [&](char* p) { if (o.pinned) sycl::free(p, q); else std::free(p); };
    char* h = halloc(maxb);
    char* h2 = two ? halloc(maxb) : nullptr;
    {   // random data everywhere (also touches every host page)
        std::mt19937_64 rng(7);
        for (size_t i = 0; i + 8 <= maxb; i += 8) { uint64_t x = rng(); std::memcpy(h + i, &x, 8); }
        if (h2) std::memset(h2, 0, maxb);
        fill_random(q, reinterpret_cast<u4*>(d), maxb / 16, 11);
        if (d2) fill_random(q, reinterpret_cast<u4*>(d2), maxb / 16, 12);
    }
    for (size_t b = o.min_bytes; b <= maxb; b *= 2) {
        std::vector<double> ge, gw;
        for (int rep = 0; rep <= o.reps; ++rep) {
            double ms_e, ms_w;
            auto t0 = std::chrono::steady_clock::now();
            if (o.op == "h2d") { auto e = q.memcpy(d, h, b); e.wait(); ms_w = ms_since(t0); ms_e = ev_ms(e); }
            else if (o.op == "d2h") { auto e = q.memcpy(h, d, b); e.wait(); ms_w = ms_since(t0); ms_e = ev_ms(e); }
            else if (o.op == "bidir") {
                auto e1 = q.memcpy(d, h, b); auto e2 = q2.memcpy(h2, d2, b);
                e1.wait(); e2.wait(); ms_w = ms_since(t0); ms_e = span_ms(e1, e2);
            } else {  // bidir_ccs
                auto e1 = q.memcpy(d, h, b);
                const u4* src = reinterpret_cast<const u4*>(d2); u4* dst = reinterpret_cast<u4*>(h2);
                const size_t n16 = b / 16, gsz = std::min<size_t>(n16, size_t(1) << 20);
                auto e2 = q2.parallel_for(sycl::range<1>(gsz), [=](sycl::id<1> i) {
                    for (size_t k = i; k < n16; k += gsz) dst[k] = src[k];
                });
                e1.wait(); e2.wait(); ms_w = ms_since(t0); ms_e = span_ms(e1, e2);
            }
            const double mult = two ? 2.0 : 1.0;
            if (rep) { ge.push_back(double(b) * mult / (ms_e * 1e-3) / 1e9); gw.push_back(double(b) * mult / (ms_w * 1e-3) / 1e9); }
        }
        std::string check = "ok";  // the copied prefix matches its source
        {
            std::vector<char> t(std::min<size_t>(b, 4096));
            q.memcpy(t.data(), d, t.size()).wait();
            if (std::memcmp(t.data(), h, t.size())) check = "FAIL";
            if (two) { q.memcpy(t.data(), d2, t.size()).wait(); if (std::memcmp(t.data(), h2, t.size())) check = "FAIL"; }
        }
        std::printf("csv,xfer,%s,%s,%d,%zu,%s,%s,%s\n", o.op.c_str(), o.pinned ? "pinned" : "pageable", o.dev, b,
                    fmt(stats(ge)).c_str(), fmt(stats(gw)).c_str(), check.c_str());
        std::fflush(stdout);
    }
    sycl::free(d, q); if (d2) sycl::free(d2, q);
    hfree(h); if (h2) hfree(h2);
}

// ------------------------------------------------------------------------------------------------ device <-> device
static void test_d2d(const std::vector<sycl::device>& devs, const Opt& o) {
    std::printf("hdr,test,src,dst,peer_supported,peer_enabled,mode,bytes,GBps_min,GBps_med,GBps_max,n,GBps_wall_med,traffic_GBps_med,check\n");
    sycl::device a = devs.at(o.dev);
    const bool two = o.dev2 >= 0 && o.dev2 < int(devs.size()) && o.dev2 != o.dev;
    std::vector<sycl::device> cd{a};
    if (two) cd.push_back(devs.at(o.dev2));
    sycl::context ctx(cd);
    sycl::queue qa(ctx, a, {sycl::property::queue::enable_profiling{}, sycl::property::queue::in_order{}});
    int sup_ab = 0, sup_ba = 0, en_ab = 0, en_ba = 0;
    sycl::device b = two ? devs.at(o.dev2) : a;
    if (two) {
        sup_ab = a.ext_oneapi_can_access_peer(b, sycl::ext::oneapi::peer_access::access_supported) ? 1 : 0;
        sup_ba = b.ext_oneapi_can_access_peer(a, sycl::ext::oneapi::peer_access::access_supported) ? 1 : 0;
        if (sup_ab) { try { a.ext_oneapi_enable_peer_access(b); en_ab = 1; } catch (const std::exception& e) { std::printf("info,enable %d->%d failed: %s\n", o.dev, o.dev2, e.what()); } }
        if (sup_ba) { try { b.ext_oneapi_enable_peer_access(a); en_ba = 1; } catch (const std::exception& e) { std::printf("info,enable %d->%d failed: %s\n", o.dev2, o.dev, e.what()); } }
        std::printf("info,peer %d->%d supported=%d enabled=%d; %d->%d supported=%d enabled=%d\n", o.dev, o.dev2, sup_ab, en_ab,
                    o.dev2, o.dev, sup_ba, en_ba);
    }
    sycl::queue qb = two ? sycl::queue(ctx, b, {sycl::property::queue::enable_profiling{}, sycl::property::queue::in_order{}}) : qa;
    const size_t maxb = o.max_bytes;
    char* x = sycl::malloc_device<char>(maxb, a, ctx);
    char* y = sycl::malloc_device<char>(maxb, a, ctx);
    char* z = two ? sycl::malloc_device<char>(maxb, b, ctx) : nullptr;
    char* z2 = two ? sycl::malloc_device<char>(maxb, b, ctx) : nullptr;
    fill_random(qa, reinterpret_cast<u4*>(x), maxb / 16, 21);
    if (two) fill_random(qb, reinterpret_cast<u4*>(z2), maxb / 16, 22);
    struct Case { std::string mode; int s, t; };
    std::vector<Case> cases{{"same_device_memcpy", o.dev, o.dev}};
    const std::string pfx = (en_ab && en_ba) ? "peer" : "cross_device";
    if (two) {
        cases.push_back({pfx + "_memcpy_push", o.dev, o.dev2});
        cases.push_back({pfx + "_memcpy_pull", o.dev, o.dev2});
        cases.push_back({pfx + "_memcpy_both_directions", o.dev, o.dev2});
    }
    for (auto& c : cases) {
        for (size_t by = o.min_bytes; by <= maxb; by *= 2) {
            std::vector<double> g, gw;
            for (int rep = 0; rep <= o.reps; ++rep) {
                auto t0 = std::chrono::steady_clock::now();
                double ms, mult = 1;
                if (c.mode == "same_device_memcpy") { auto e = qa.memcpy(y, x, by); e.wait(); ms = ev_ms(e); }
                else if (c.mode.find("push") != std::string::npos) { auto e = qa.memcpy(z, x, by); e.wait(); ms = ev_ms(e); }
                else if (c.mode.find("pull") != std::string::npos) { auto e = qb.memcpy(z, x, by); e.wait(); ms = ev_ms(e); }
                else { auto e1 = qa.memcpy(z, x, by); auto e2 = qb.memcpy(y, z2, by); e1.wait(); e2.wait(); ms = ms_since(t0); mult = 2; }  // two devices: timestamps not comparable, wall clock
                const double w = ms_since(t0);
                if (rep) { g.push_back(double(by) * mult / (ms * 1e-3) / 1e9); gw.push_back(double(by) * mult / (w * 1e-3) / 1e9); }
            }
            std::vector<char> s1(std::min<size_t>(by, 4096)), s2(s1.size());
            const bool same = c.mode == "same_device_memcpy";
            qa.memcpy(s1.data(), x, s1.size()).wait();
            (same ? qa : qb).memcpy(s2.data(), same ? y : z, s2.size()).wait();
            std::string check = std::memcmp(s1.data(), s2.data(), s1.size()) ? "FAIL" : "ok";
            auto s = stats(g);
            const double traffic = same ? 2 * s.med : s.med;  // same device: read + write of device memory
            std::printf("csv,d2d,%d,%d,%d,%d,%s,%zu,%s,%.2f,%.2f,%s\n", c.s, c.t, sup_ab && sup_ba, en_ab && en_ba, c.mode.c_str(), by,
                        fmt(s).c_str(), stats(gw).med, traffic, check.c_str());
            std::fflush(stdout);
        }
    }
    sycl::free(x, ctx); sycl::free(y, ctx); if (z) sycl::free(z, ctx); if (z2) sycl::free(z2, ctx);
}

int main(int argc, char** argv) {
    Opt o = parse(argc, argv);
    auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
    if (devs.empty() || o.dev >= int(devs.size())) { std::fprintf(stderr, "no GPU %d\n", o.dev); return 1; }
    const auto& d = devs[o.dev];
    std::string bdf;
    std::string card = card_dir_for(d, &bdf);
    if (!card.empty()) g_clk.path = card + "/tile0/gt0/freq0/act_freq";
    auto env = [](const char* k) { const char* v = std::getenv(k); return std::string(v ? v : "-"); };
    std::printf("info,device %d: %s, pci %s, %u compute units, max clock %u MHz, SLM %zu B, global mem %zu B, max alloc %zu B, "
                "global_mem_cache_size %zu B (driver-reported), cache line %u B\n",
                o.dev, d.get_info<sycl::info::device::name>().c_str(), bdf.c_str(), d.get_info<sycl::info::device::max_compute_units>(),
                d.get_info<sycl::info::device::max_clock_frequency>(), size_t(d.get_info<sycl::info::device::local_mem_size>()),
                size_t(d.get_info<sycl::info::device::global_mem_size>()), size_t(d.get_info<sycl::info::device::max_mem_alloc_size>()),
                size_t(d.get_info<sycl::info::device::global_mem_cache_size>()), d.get_info<sycl::info::device::global_mem_cache_line_size>());
    std::printf("info,run state: %zu GPU(s) visible; ONEAPI_DEVICE_SELECTOR=%s ZE_AFFINITY_MASK=%s NEOReadDebugKeys=%s "
                "RenderCompressedBuffersEnabled=%s; clock file %s; min_freq %s max_freq %s\n",
                devs.size(), env("ONEAPI_DEVICE_SELECTOR").c_str(), env("ZE_AFFINITY_MASK").c_str(), env("NEOReadDebugKeys").c_str(),
                env("RenderCompressedBuffersEnabled").c_str(), g_clk.path.empty() ? "none" : g_clk.path.c_str(),
                card.empty() ? "-" : read_file(card + "/tile0/gt0/freq0/min_freq").c_str(),
                card.empty() ? "-" : read_file(card + "/tile0/gt0/freq0/max_freq").c_str());
    if (devs.size() > 1) {
        sycl::device d0 = devs[0], d1 = devs[1];
        std::printf("info,peer access dev0<->dev1 supported: %d/%d (gates USM compression in NEO)\n",
                    d0.ext_oneapi_can_access_peer(d1, sycl::ext::oneapi::peer_access::access_supported) ? 1 : 0,
                    d1.ext_oneapi_can_access_peer(d0, sycl::ext::oneapi::peer_access::access_supported) ? 1 : 0);
    }
    std::fflush(stdout);
    if (o.test == "d2d") { test_d2d(devs, o); return 0; }
    sycl::queue q(d, {sycl::property::queue::enable_profiling{}, sycl::property::queue::in_order{}});
    sycl::queue q2(q.get_context(), d, {sycl::property::queue::enable_profiling{}, sycl::property::queue::in_order{}});
    if (o.test == "latency") test_latency(q, o);
    else if (o.test == "slmlat") test_slmlat(q, o);
    else if (o.test == "bw") test_bw(q, o);
    else if (o.test == "slmbw") test_slmbw(q, o);
    else if (o.test == "xfer") test_xfer(q, q2, o);
    else { usage(); return 1; }
    return 0;
}
