// Dynamic C-ABI runtime shim over XRT 2.21+ for AMD XDNA 2 (AIE2P) NPU GEMM dispatch.
// Loaded at runtime via dlopen by `dubu-npu` (`AmdXrtGemmExecutor`); zero compile-time link in Rust.
//
// Build with `build-xrt-bridge.sh` (or manually with g++ against `$XILINX_XRT/include` and `-lxrt_coreutil`).

#include <cstdint>
#include <cstring>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>

#include <chrono>

namespace {

struct DubuXrtCtx {
    xrt::device device;
    xrt::xclbin xclbin;
    xrt::uuid uuid;
    xrt::hw_context hwctx;
    xrt::kernel kernel;
    std::unordered_map<uint64_t, xrt::bo> instr_bos;
    int group_ids[4] = {0, 0, 0, 0};
};

struct DubuXrtBo {
    xrt::bo bo;
    void* mapped = nullptr;
    size_t size_bytes = 0;
};

}  // namespace

extern "C" {

void* dubu_xrt_open(uint32_t dev_index, const char* xclbin_path, const char* kernel_name) {
    if (!xclbin_path || !kernel_name) {
        return nullptr;
    }
    try {
        auto ctx = std::make_unique<DubuXrtCtx>();
        ctx->device = xrt::device(dev_index);
        ctx->xclbin = xrt::xclbin(std::string(xclbin_path));
        ctx->uuid = ctx->device.register_xclbin(ctx->xclbin);
        ctx->hwctx = xrt::hw_context(ctx->device, ctx->uuid);
        ctx->kernel = xrt::kernel(ctx->hwctx, std::string(kernel_name));
        // Cache group IDs for standard kernel arguments:
        // FastFlowLM MLIR_AIE uses opcode=0, instr=1, ninstr=2, Y=3, X=4, W=5.
        // Fall back to direct arg index if group_id(i) throws on older XRT layouts.
        for (int i = 0; i < 4; ++i) {
            try {
                ctx->group_ids[i] = ctx->kernel.group_id(3 + i);
            } catch (...) {
                try {
                    ctx->group_ids[i] = ctx->kernel.group_id(i);
                } catch (...) {
                    ctx->group_ids[i] = 0;
                }
            }
        }
        return ctx.release();
    } catch (...) {
        return nullptr;
    }
}

void dubu_xrt_close(void* raw_ctx) {
    if (!raw_ctx) {
        return;
    }
    try {
        auto* ctx = static_cast<DubuXrtCtx*>(raw_ctx);
        delete ctx;
    } catch (...) {
    }
}

int dubu_xrt_group_id(void* raw_ctx, int arg_idx) {
    if (!raw_ctx) {
        return -1;
    }
    auto* ctx = static_cast<DubuXrtCtx*>(raw_ctx);
    if (arg_idx >= 0 && arg_idx < 4) {
        return ctx->group_ids[arg_idx];
    }
    try {
        return ctx->kernel.group_id(arg_idx);
    } catch (...) {
        return -1;
    }
}

void* dubu_xrt_bo_alloc(void* raw_ctx, size_t size_bytes, int group_id) {
    if (!raw_ctx || size_bytes == 0) {
        return nullptr;
    }
    try {
        auto* ctx = static_cast<DubuXrtCtx*>(raw_ctx);
        auto bo = std::make_unique<DubuXrtBo>();
        bo->bo = xrt::bo(ctx->device, size_bytes, xrt::bo::flags::host_only, group_id);
        bo->size_bytes = size_bytes;
        bo->mapped = bo->bo.map<void*>();
        return bo.release();
    } catch (...) {
        return nullptr;
    }
}

void* dubu_xrt_bo_map(void* raw_bo) {
    if (!raw_bo) {
        return nullptr;
    }
    auto* bo = static_cast<DubuXrtBo*>(raw_bo);
    if (!bo->mapped) {
        try {
            bo->mapped = bo->bo.map<void*>();
        } catch (...) {
            return nullptr;
        }
    }
    return bo->mapped;
}

int dubu_xrt_bo_export_dmabuf(void* raw_bo) {
    if (!raw_bo) {
        return -1;
    }
    try {
        auto* bo = static_cast<DubuXrtBo*>(raw_bo);
        return bo->bo.export_buffer();
    } catch (...) {
        return -1;
    }
}

// Direction matches `dubu-npu` call sites:
//   1 -> XCL_BO_SYNC_BO_TO_DEVICE
//   0 -> XCL_BO_SYNC_BO_FROM_DEVICE
int dubu_xrt_bo_sync(void* raw_bo, int direction) {
    if (!raw_bo) {
        return -1;
    }
    try {
        auto* bo = static_cast<DubuXrtBo*>(raw_bo);
        const auto dir = (direction != 0)
            ? xclBOSyncDirection::XCL_BO_SYNC_BO_TO_DEVICE
            : xclBOSyncDirection::XCL_BO_SYNC_BO_FROM_DEVICE;
        bo->bo.sync(dir);
        return 0;
    } catch (...) {
        return -2;
    }
}

void dubu_xrt_bo_free(void* raw_bo) {
    if (!raw_bo) {
        return;
    }
    try {
        auto* bo = static_cast<DubuXrtBo*>(raw_bo);
        delete bo;
    } catch (...) {
    }
}

int dubu_xrt_run_gemm(
    void* raw_ctx,
    uint64_t instr_key,
    const uint32_t* instr,
    size_t instr_words,
    void* raw_bo_y,
    void* raw_bo_x,
    void* raw_bo_w,
    uint32_t timeout_ms
) {
    if (!raw_ctx || !instr || instr_words == 0 || !raw_bo_y || !raw_bo_x || !raw_bo_w) {
        return -1;
    }
    try {
        auto* ctx = static_cast<DubuXrtCtx*>(raw_ctx);
        auto* bo_y = static_cast<DubuXrtBo*>(raw_bo_y);
        auto* bo_x = static_cast<DubuXrtBo*>(raw_bo_x);
        auto* bo_w = static_cast<DubuXrtBo*>(raw_bo_w);

        const size_t instr_bytes = instr_words * sizeof(uint32_t);
        auto it = ctx->instr_bos.find(instr_key);
        if (it == ctx->instr_bos.end() || it->second.size() < instr_bytes) {
            xrt::bo instr_bo(ctx->device, instr_bytes, xrt::bo::flags::cacheable, ctx->kernel.group_id(1));
            std::memcpy(instr_bo.map<void*>(), instr, instr_bytes);
            instr_bo.sync(xclBOSyncDirection::XCL_BO_SYNC_BO_TO_DEVICE);
            it = ctx->instr_bos.insert_or_assign(instr_key, std::move(instr_bo)).first;
        }

        const unsigned int opcode = 3;
        auto run = ctx->kernel(
            opcode,
            it->second,
            static_cast<uint32_t>(instr_words),
            bo_y->bo,
            bo_x->bo,
            bo_w->bo
        );
        const auto wait_ms = std::chrono::milliseconds(timeout_ms > 0 ? timeout_ms : 10000u);
        auto state = run.wait(wait_ms);
        return (state == ERT_CMD_STATE_COMPLETED) ? 0 : static_cast<int>(state) + 100;
    } catch (...) {
        return -2;
    }
}

}  // extern "C"
