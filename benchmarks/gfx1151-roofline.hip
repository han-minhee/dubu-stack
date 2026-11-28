#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>

#define HIP(call) do { \
    hipError_t result = (call); \
    if (result != hipSuccess) { \
        std::fprintf(stderr, "%s: %s\n", #call, hipGetErrorString(result)); \
        std::exit(1); \
    } \
} while (0)

template <int loads>
__global__ void read_lanes(const uint4 *__restrict__ data, uint32_t *__restrict__ sink, size_t count) {
    const size_t lane = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t stride = size_t(gridDim.x) * blockDim.x;
    uint32_t sums[loads] = {};
    for (size_t base = lane; base < count; base += loads * stride) {
#pragma unroll
        for (int slot = 0; slot < loads; ++slot) {
            const size_t index = base + size_t(slot) * stride;
            if (index < count) {
                const uint4 v = data[index];
                sums[slot] += v.x + v.y + v.z + v.w;
            }
        }
    }
    uint32_t sum = 0;
    for (int slot = 0; slot < loads; ++slot) {
        sum += sums[slot];
    }
    sink[lane] = sum;
}

int main() {
    hipDeviceProp_t props{};
    HIP(hipGetDeviceProperties(&props, 0));
    std::fprintf(stderr, "%s %s, %d HIP multiprocessors\n", props.name, props.gcnArchName, props.multiProcessorCount);
    constexpr size_t max_bytes = size_t(1024) * 1024 * 1024;
    uint4 * data = nullptr;
    uint32_t * sink = nullptr;
    HIP(hipMalloc(&data, max_bytes));
    HIP(hipMalloc(&sink, 1024 * 256 * sizeof(*sink)));
    HIP(hipMemset(data, 0x11, max_bytes));
    hipEvent_t start{}, stop{};
    HIP(hipEventCreate(&start));
    HIP(hipEventCreate(&stop));
    std::puts("mib,blocks,threads,loads,median_gbps");
    for (const size_t mib : {512, 1024}) {
        const size_t bytes = mib * 1024 * 1024;
        for (const int blocks : {160, 320, 640, 960}) {
            for (const int threads : {128, 256}) {
                for (const int loads : {4, 8}) {
                    const auto launch = [&] {
                        if (loads == 4) {
                            read_lanes<4><<<blocks, threads>>>(data, sink, bytes / sizeof(uint4));
                        } else {
                            read_lanes<8><<<blocks, threads>>>(data, sink, bytes / sizeof(uint4));
                        }
                        HIP(hipGetLastError());
                    };
                    launch();
                    std::vector<double> samples;
                    for (int sample = 0; sample < 7; ++sample) {
                        HIP(hipEventRecord(start));
                        for (int repeat = 0; repeat < 8; ++repeat) {
                            launch();
                        }
                        HIP(hipEventRecord(stop));
                        HIP(hipEventSynchronize(stop));
                        float ms = 0;
                        HIP(hipEventElapsedTime(&ms, start, stop));
                        samples.push_back(8.0 * bytes / (1e6 * ms));
                    }
                    std::sort(samples.begin(), samples.end());
                    std::printf("%zu,%d,%d,%d,%.4f\n", mib, blocks, threads, loads, samples[3]);
                }
            }
        }
    }
    HIP(hipEventDestroy(start));
    HIP(hipEventDestroy(stop));
    HIP(hipFree(sink));
    HIP(hipFree(data));
}
