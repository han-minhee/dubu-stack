#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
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

template <int format>
__global__ void wmma_loop(float * sink, int iterations) {
#if defined(__gfx1151__)
    using half16 = _Float16 __attribute__((ext_vector_type(16)));
    using short16 = short __attribute__((ext_vector_type(16)));
    using float8 = float __attribute__((ext_vector_type(8)));
    using int8 = int __attribute__((ext_vector_type(8)));
    using int4 = int __attribute__((ext_vector_type(4)));
    using accum = std::conditional_t<format == 2, int8, float8>;
    const int value = 1 + int((blockIdx.x + threadIdx.x % 16) % 3);
    half16 half;
    short16 bf16;
    for (int i = 0; i < 16; ++i) {
        half[i] = value;
        bf16[i] = short(0x3f80 + (value - 1) * 0x40);
    }
    const int v = value * 0x01010101;
    const int4 bytes = {v, v, v, v};
    accum fragments[4] = {};
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        for (int lane = 0; lane < 8; ++lane) {
            fragments[j][lane] = j + 1;
        }
    }
    for (int i = 0; i < iterations; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            if constexpr (format == 0) {
                fragments[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(half, half, fragments[j]);
            } else if constexpr (format == 1) {
                fragments[j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bf16, bf16, fragments[j]);
            } else {
                fragments[j] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, bytes, false, bytes, fragments[j], false);
            }
        }
    }
    const size_t lane = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        sink[4 * lane + j] = fragments[j][0];
    }
#endif
}

static void compute_roofline() {
    constexpr int iterations = 2048;
    float * sink = nullptr;
    HIP(hipMalloc(&sink, 960 * 256 * 4 * sizeof(*sink)));
    hipEvent_t start{}, stop{};
    HIP(hipEventCreate(&start));
    HIP(hipEventCreate(&stop));
    std::puts("format,blocks,threads,median_tops");
    for (int format = 0; format < 3; ++format) {
        for (const int blocks : {160, 320, 640, 960}) {
            for (const int threads : {128, 256}) {
                const auto launch = [&] {
                    switch (format) {
                        case 0: wmma_loop<0><<<blocks, threads>>>(sink, iterations); break;
                        case 1: wmma_loop<1><<<blocks, threads>>>(sink, iterations); break;
                        case 2: wmma_loop<2><<<blocks, threads>>>(sink, iterations); break;
                    }
                    HIP(hipGetLastError());
                };
                launch();
                std::vector<double> samples;
                for (int sample = 0; sample < 7; ++sample) {
                    HIP(hipEventRecord(start));
                    launch();
                    HIP(hipEventRecord(stop));
                    HIP(hipEventSynchronize(stop));
                    float ms = 0;
                    HIP(hipEventElapsedTime(&ms, start, stop));
                    const double ops = double(blocks * threads / 32) * iterations * 4 * (2 * 16 * 16 * 16);
                    samples.push_back(ops / (1e9 * ms));
                }
                std::sort(samples.begin(), samples.end());
                const char * names[] = {"fp16", "bf16", "uint8"};
                std::printf("%s,%d,%d,%.4f\n", names[format], blocks, threads, samples[3]);
            }
        }
    }
    HIP(hipEventDestroy(start));
    HIP(hipEventDestroy(stop));
    HIP(hipFree(sink));
}

int main(int argc, char ** argv) {
    hipDeviceProp_t props{};
    HIP(hipGetDeviceProperties(&props, 0));
    std::fprintf(stderr, "%s %s, %d HIP multiprocessors\n", props.name, props.gcnArchName, props.multiProcessorCount);
    if (argc > 1) {
        if (argc != 2 || std::strcmp(argv[1], "--wmma") != 0 || std::strncmp(props.gcnArchName, "gfx1151", 7) != 0) {
            std::fprintf(stderr, "usage: %s [--wmma] (WMMA requires gfx1151)\n", argv[0]);
            return 2;
        }
        compute_roofline();
        return 0;
    }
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
