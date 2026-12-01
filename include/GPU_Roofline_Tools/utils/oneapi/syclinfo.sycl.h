#pragma once
#include <sycl/sycl.hpp>
#include <iostream>
#include <iomanip>
#include <sstream>
#include <string>
#include <vector>

template<typename T>
inline void printSYCLDeviceTable(T t, const int& width)
{
    std::stringstream ss;
    ss << t;
    std::cout << std::left << std::setw(width) << std::setfill(' ')
              << ss.str().substr(0, width);
}

inline void print_sycl_device_info(const std::vector<sycl::device>& devices)
{
    std::cout << "[INFO] Detected " << devices.size() << " Intel GPU device(s)\n";
    std::cout << "[INFO] +---+------------------------+-----+------+-----------+--------------+\n";
    printSYCLDeviceTable("[INFO] |", 8);
    printSYCLDeviceTable("#",            3);  printSYCLDeviceTable("|", 1);
    printSYCLDeviceTable("Device Name",  24); printSYCLDeviceTable("|", 1);
    printSYCLDeviceTable("SG",           5);  printSYCLDeviceTable("|", 1);
    printSYCLDeviceTable("#EU",          6);  printSYCLDeviceTable("|", 1);
    printSYCLDeviceTable("Freq. (MHz)",  11); printSYCLDeviceTable("|", 1);
    printSYCLDeviceTable("Mem. Size (MB)", 14); printSYCLDeviceTable("|", 1);
    printSYCLDeviceTable("\n", 1);
    std::cout << "[INFO] +---+------------------------+-----+------+-----------+--------------+\n";

    for (size_t i = 0; i < devices.size(); i++) {
        const auto& dev = devices[i];
        std::string name     = dev.get_info<sycl::info::device::name>();
        uint32_t    eu_count = dev.get_info<sycl::info::device::max_compute_units>();
        uint32_t    freq_mhz = dev.get_info<sycl::info::device::max_clock_frequency>();
        uint64_t    mem_b    = dev.get_info<sycl::info::device::global_mem_size>();
        std::vector<size_t> sg_sizes =
            dev.get_info<sycl::info::device::sub_group_sizes>();

        // Build sub-group size string (e.g. "8,16,32")
        std::string sg_str;
        for (size_t j = 0; j < sg_sizes.size(); j++) {
            if (j) sg_str += ",";
            sg_str += std::to_string(sg_sizes[j]);
        }

        printSYCLDeviceTable("[INFO] |", 8);
        printSYCLDeviceTable(i,             3);  printSYCLDeviceTable("|", 1);
        printSYCLDeviceTable(name,          24); printSYCLDeviceTable("|", 1);
        printSYCLDeviceTable(sg_str,         5);  printSYCLDeviceTable("|", 1);
        printSYCLDeviceTable(eu_count,       6);  printSYCLDeviceTable("|", 1);
        printSYCLDeviceTable(freq_mhz,      11); printSYCLDeviceTable("|", 1);
        printSYCLDeviceTable(mem_b/1048576, 14); printSYCLDeviceTable("|", 1);
        printSYCLDeviceTable("\n", 1);
        std::cout << "[INFO] +---+------------------------+-----+------+-----------+--------------+\n";
    }
}

inline void print_no_sycl_devices()
{
    std::cerr << "--------------------------------------------------------------------\n";
    std::cerr << "[ERR!]: No Intel GPU devices detected. Program will now exit.\n";
    std::cerr << "        Ensure Intel GPU drivers and oneAPI runtime are installed.\n";
    std::cerr << "--------------------------------------------------------------------\n";
    exit(1);
}
