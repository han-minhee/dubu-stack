#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

void check(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void measure(ggml_backend_t backend, ggml_type type, int rows, int cols) {
    constexpr int experts = 128;
    constexpr int routed = 4;
    constexpr int repetitions = 7;
    constexpr int batch = 128;
    const ggml_init_params params = {ggml_tensor_overhead()*8 + ggml_graph_overhead(), nullptr, true};
    ggml_context *context = ggml_init(params);
    check(context != nullptr, "could not allocate graph");
    ggml_tensor *weights = ggml_new_tensor_3d(context, type, cols, rows, experts);
    ggml_tensor *input = ggml_new_tensor_3d(context, GGML_TYPE_F32, cols, routed, 1);
    ggml_tensor *ids = ggml_new_tensor_2d(context, GGML_TYPE_I32, routed, 1);
    ggml_tensor *result = ggml_mul_mat_id(context, weights, input, ids);
    ggml_cgraph *graph = ggml_new_graph(context);
    ggml_build_forward_expand(graph, result);
    check(ggml_backend_supports_op(backend, result), "ROCm does not support the indexed shape");
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(context, backend);
    check(buffer != nullptr, "could not allocate accelerator tensors");

    // Populate only the four selected experts. Their rows contain deterministic values.
    const std::array<int32_t, routed> routes{5, 31, 73, 119};
    ggml_backend_tensor_set(ids, routes.data(), 0, sizeof(routes));

    const auto row_bytes = ggml_row_size(type, cols);
    std::vector<unsigned char> tile(row_bytes*rows);
    std::vector<float> unit(cols), significance(cols, 1.0f), reconstructed(cols);
    std::vector<float> activations(cols*routed), obtained(rows*routed);
    std::array<double, routed> expected{};
    const auto *type_traits = ggml_get_type_traits(type);
    check(type_traits->to_float != nullptr, "type requires a row decoder");
    for (int expert = 0; expert < routed; ++expert) {
        for (int i = 0; i < cols; ++i) {
            unit[i] = std::sin(0.027f*i + 0.41f*expert) + 0.2f*std::cos(0.014f*i);
            activations[expert*cols + i] = 0.6f*unit[i] + std::sin(0.047f*i + 0.22f*expert);
        }
        check(ggml_quantize_chunk(type, unit.data(), tile.data(), 0, 1, cols, significance.data()) == row_bytes,
              "row quantization produced an unexpected byte count");
        type_traits->to_float(tile.data(), reconstructed.data(), cols);
        for (int i = 0; i < cols; ++i) {
            expected[expert] += double(reconstructed[i])*activations[expert*cols + i];
        }
        for (int i = 1; i < rows; ++i) {
            std::memcpy(tile.data() + row_bytes*i, tile.data(), row_bytes);
        }
        ggml_backend_tensor_set(weights, tile.data(), weights->nb[2]*routes[expert], tile.size());
    }
    ggml_backend_tensor_set(input, activations.data(), 0, activations.size()*sizeof(float));

    for (int i = 0; i < 8; ++i) {
        check(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS, "warm-up failed");
    }
    ggml_backend_tensor_get(result, obtained.data(), 0, obtained.size()*sizeof(float));
    double squared_error = 0.0, squared_expected = 0.0;
    for (int expert = 0; expert < routed; ++expert) {
        for (int row = 0; row < rows; ++row) {
            const double value = obtained[expert*rows + row];
            squared_error += (value - expected[expert])*(value - expected[expert]);
            squared_expected += expected[expert]*expected[expert];
        }
    }
    const double nmse = squared_error / squared_expected;
    check(std::isfinite(nmse) && nmse <= 5.0e-4, "indexed matvec disagrees with CPU dot products");
    for (int trial = 0; trial < repetitions; ++trial) {
        const auto beginning = std::chrono::steady_clock::now();
        for (int i = 0; i < batch; ++i) {
            check(ggml_backend_graph_compute_async(backend, graph) == GGML_STATUS_SUCCESS, "matvec failed");
        }
        ggml_backend_synchronize(backend);
        const auto elapsed = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now()-beginning).count();
        std::printf("%s,%d,%d,%d,%zu,%.6f,%.9g\n", ggml_type_name(type), rows, cols, trial, row_bytes*rows*routed,
                    elapsed / batch, nmse);
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(context);
}

int main(int argc, char **argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s BACKEND_LIBRARY_DIRECTORY\n", argv[0]);
        return 2;
    }
    ggml_backend_load_all_from_path(argv[1]);
    ggml_backend_t backend = ggml_backend_init_by_name("ROCm0", nullptr);
    check(backend != nullptr, "ROCm0 did not initialize");
    std::printf("type,rows,columns,trial,active_weight_bytes,microseconds,nmse\n");
    for (auto type : {GGML_TYPE_Q3_K, GGML_TYPE_IQ3_XXS, GGML_TYPE_IQ3_S, GGML_TYPE_Q4_K}) {
        measure(backend, type, 3072, 6144);
        measure(backend, type, 6144, 3072);
    }
    ggml_backend_free(backend);
}
