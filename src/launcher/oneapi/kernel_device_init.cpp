#include <iostream>
#include <vector>
#include <string>
#include <sycl/sycl.hpp>
#include <GPU_Roofline_Tools/launcher/oneapi/kernel_device_init.sycl.h>
#include <GPU_Roofline_Tools/utils/oneapi/syclcheck.sycl.h>
#include <GPU_Roofline_Tools/utils/oneapi/syclinfo.sycl.h>

// Intel ARC Pro B70 (Xe2-HPG, Device ID 0xE223):
//   32 Xe-cores, 256 Xe Vector Engines (XVEs), 256 XMX engines
//   Each XVE executes SIMD16 → sub-group size 16
//   Peak clock: 2800 MHz (boost) / 2280 MHz (base)
#define INTEL_B70_SG_SIZE 16

static std::vector<sycl::device> g_intel_gpus;
static sycl::queue*              g_queue  = nullptr;
static sycl::device*             g_device = nullptr;

static std::vector<sycl::device> enumerate_intel_gpus()
{
    std::vector<sycl::device> result;
    syclErrchk(
        auto all = sycl::device::get_devices(sycl::info::device_type::gpu);
        for (auto& d : all) {
            std::string vendor = d.get_info<sycl::info::device::vendor>();
            if (vendor.find("Intel") != std::string::npos)
                result.push_back(d);
        }
    );
    return result;
}

void initSYCLDevice()
{
    g_intel_gpus = enumerate_intel_gpus();
    if (g_intel_gpus.empty())
        print_no_sycl_devices();
    else
        print_sycl_device_info(g_intel_gpus);

    std::cout << "[WARN] This program does not currently support Multi-GPU run.\n";
}

void setSYCLDevice(uint32_t device_index)
{
    if (g_intel_gpus.empty())
        g_intel_gpus = enumerate_intel_gpus();

    if (device_index >= g_intel_gpus.size()) {
        std::cerr << "[ERR!] GPU index out of bound!\n";
        exit(1);
    }

    delete g_queue;
    g_device = &g_intel_gpus[device_index];

    syclErrchk(
        g_queue = new sycl::queue(*g_device,
                                  sycl_exception_handler,
                                  {sycl::property::queue::enable_profiling{}});
    );
    std::cout << "[INFO] Set default GPU to GPU index " << device_index << "\n";
}

sycl::queue& getSYCLQueue()
{
    if (!g_queue) {
        std::cerr << "[ERR!] SYCL queue not initialized. Call setSYCLDevice() first.\n";
        exit(1);
    }
    return *g_queue;
}

uint32_t getMaxWorkgroupSize()
{
    if (!g_device) {
        std::cerr << "[ERR!] SYCL device not initialized. Call setSYCLDevice() first.\n";
        exit(1);
    }
    return (uint32_t)g_device->get_info<sycl::info::device::max_work_group_size>();
}

// Returns the sub-group size for Intel ARC Pro B70.
// Xe2-HPG XVE executes SIMD16; 256 XVEs across 32 Xe-cores (8 Render Slices).
uint32_t getSubGroupSize()
{
    return INTEL_B70_SG_SIZE;
}
