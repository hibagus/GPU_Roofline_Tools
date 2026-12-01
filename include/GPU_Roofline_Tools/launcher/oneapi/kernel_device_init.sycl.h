#pragma once
#include <sycl/sycl.hpp>
#include <cstdint>

void     initSYCLDevice();
void     setSYCLDevice(uint32_t device_index);
sycl::queue& getSYCLQueue();
uint32_t getMaxWorkgroupSize();
uint32_t getSubGroupSize();
