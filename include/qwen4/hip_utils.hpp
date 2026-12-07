#pragma once

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <string>

#define HIP_CHECK(call)                                                                          \
    do {                                                                                         \
        hipError_t err__ = (call);                                                               \
        if (err__ != hipSuccess) {                                                               \
            std::fprintf(stderr, "HIP error %d (%s) at %s:%d: %s\n", static_cast<int>(err__),    \
                         hipGetErrorName(err__), __FILE__, __LINE__, hipGetErrorString(err__));  \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

namespace qwen4 {

struct GpuInfo {
    int         device_id  = -1;
    std::string name;
    std::string gcn_arch;
    size_t      total_vram = 0;
    size_t      free_vram  = 0;
    int         cu_count   = 0;
    int         warp_size  = 0;
    int         pci_bus_id = 0;
};

GpuInfo query_gpu_info(int device_id);
void    run_dual_gpu_probe();

} // namespace qwen4
