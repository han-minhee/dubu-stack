// Apple Silicon CoreML / Neural Engine (ANE) FFI bridge for DUBU.
// Compiled only on macOS (`target_os = "macos"`) via `crates/dubu/build.rs`.
// Uses CoreML.framework, Foundation.framework, CoreVideo.framework, and IOSurface.framework
// directly in-process with zero runtime Python dependency.

#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <IOSurface/IOSurface.h>
#import <Metal/Metal.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

static inline void convert_f32_to_f16_row(_Float16 *dst, const float *src, size_t n) {
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 8u <= n; i += 8u) {
        float16x4_t lo = vcvt_f16_f32(vld1q_f32(src + i));
        float16x4_t hi = vcvt_f16_f32(vld1q_f32(src + i + 4u));
        vst1q_f16((float16_t *)(dst + i), vcombine_f16(lo, hi));
    }
#endif
    for (; i < n; i++) {
        dst[i] = (_Float16)src[i];
    }
}

static inline void convert_f16_to_f32_row(float *dst, const _Float16 *src, size_t n) {
    size_t i = 0;
#if defined(__aarch64__)
    for (; i + 8u <= n; i += 8u) {
        float16x8_t v = vld1q_f16((const float16_t *)(src + i));
        vst1q_f32(dst + i, vcvt_f32_f16(vget_low_f16(v)));
        vst1q_f32(dst + i + 4u, vcvt_f32_f16(vget_high_f16(v)));
    }
#endif
    for (; i < n; i++) {
        dst[i] = (float)src[i];
    }
}

static void set_err(char *err_buf, size_t err_cap, NSString *msg) {
    if (!err_buf || err_cap == 0) {
        return;
    }
    const char *utf8 = msg ? [msg UTF8String] : "unknown CoreML error";
    if (!utf8) {
        utf8 = "unknown CoreML error";
    }
    snprintf(err_buf, err_cap, "%s", utf8);
}

typedef struct {
    CVPixelBufferRef pb;
    MLMultiArray *arr;
    int64_t rows;
    int64_t cols;
    size_t bpr;
} DubuAneSurface;

static int surface_init(DubuAneSurface *s, int64_t rows, int64_t cols, char *err_buf, size_t err_cap) {
    memset(s, 0, sizeof(*s));
    s->rows = rows;
    s->cols = cols;
    size_t raw_bpr = (size_t)cols * 2u;
    size_t bpr = (raw_bpr + 63u) & ~(size_t)63u;
    if (bpr < 64u) {
        bpr = 64u;
    }
    s->bpr = bpr;

    NSDictionary *props = @{
        (id)kIOSurfaceWidth : @(cols),
        (id)kIOSurfaceHeight : @(rows),
        (id)kIOSurfaceBytesPerElement : @(2),
        (id)kIOSurfaceBytesPerRow : @(bpr),
        (id)kIOSurfaceAllocSize : @(bpr * (size_t)rows),
        (id)kIOSurfacePixelFormat : @(kCVPixelFormatType_OneComponent16Half),
    };
    IOSurfaceRef surf = IOSurfaceCreate((__bridge CFDictionaryRef)props);
    if (!surf) {
        set_err(err_buf, err_cap, @"IOSurfaceCreate returned NULL");
        return -1;
    }
    CVPixelBufferRef pb = NULL;
    CVReturn cr = CVPixelBufferCreateWithIOSurface(kCFAllocatorDefault, surf, NULL, &pb);
    CFRelease(surf);
    if (cr != kCVReturnSuccess || !pb) {
        set_err(err_buf, err_cap, [NSString stringWithFormat:@"CVPixelBufferCreateWithIOSurface failed (%d)", cr]);
        return -1;
    }
    MLMultiArray *arr = [[MLMultiArray alloc] initWithPixelBuffer:pb shape:@[ @(rows), @(cols) ]];
    if (!arr) {
        CVPixelBufferRelease(pb);
        set_err(err_buf, err_cap, @"MLMultiArray initWithPixelBuffer returned nil");
        return -1;
    }
    s->pb = pb;
    s->arr = arr;
    return 0;
}

static void surface_destroy(DubuAneSurface *s) {
    if (!s) {
        return;
    }
    s->arr = nil;
    if (s->pb) {
        CVPixelBufferRelease(s->pb);
        s->pb = NULL;
    }
}

static void surface_write_f16(const DubuAneSurface *s, const uint16_t *src) {
    CVPixelBufferLockBaseAddress(s->pb, 0);
    uint8_t *dst = (uint8_t *)CVPixelBufferGetBaseAddress(s->pb);
    size_t row_bytes = (size_t)s->cols * 2u;
    if (s->bpr == row_bytes) {
        memcpy(dst, src, (size_t)s->rows * row_bytes);
    } else {
        for (int64_t r = 0; r < s->rows; r++) {
            memcpy(dst + (size_t)r * s->bpr, src + (size_t)r * (size_t)s->cols, row_bytes);
        }
    }
    CVPixelBufferUnlockBaseAddress(s->pb, 0);
}

static void surface_write_f32_as_f16(const DubuAneSurface *s, const float *src) {
    CVPixelBufferLockBaseAddress(s->pb, 0);
    uint8_t *dst = (uint8_t *)CVPixelBufferGetBaseAddress(s->pb);
    size_t row_bytes = (size_t)s->cols * 2u;
    if (s->bpr == row_bytes) {
        convert_f32_to_f16_row((_Float16 *)dst, src, (size_t)s->rows * (size_t)s->cols);
    } else {
        for (int64_t r = 0; r < s->rows; r++) {
            convert_f32_to_f16_row(
                (_Float16 *)(dst + (size_t)r * s->bpr),
                src + (size_t)r * (size_t)s->cols,
                (size_t)s->cols);
        }
    }
    CVPixelBufferUnlockBaseAddress(s->pb, 0);
}

static void surface_read_f16(const DubuAneSurface *s, uint16_t *dst) {
    CVPixelBufferLockBaseAddress(s->pb, kCVPixelBufferLock_ReadOnly);
    const uint8_t *src = (const uint8_t *)CVPixelBufferGetBaseAddress(s->pb);
    size_t row_bytes = (size_t)s->cols * 2u;
    if (s->bpr == row_bytes) {
        memcpy(dst, src, (size_t)s->rows * row_bytes);
    } else {
        for (int64_t r = 0; r < s->rows; r++) {
            memcpy(dst + (size_t)r * (size_t)s->cols, src + (size_t)r * s->bpr, row_bytes);
        }
    }
    CVPixelBufferUnlockBaseAddress(s->pb, kCVPixelBufferLock_ReadOnly);
}

static void surface_read_f16_as_f32(const DubuAneSurface *s, float *dst) {
    CVPixelBufferLockBaseAddress(s->pb, kCVPixelBufferLock_ReadOnly);
    const uint8_t *src = (const uint8_t *)CVPixelBufferGetBaseAddress(s->pb);
    size_t row_bytes = (size_t)s->cols * 2u;
    if (s->bpr == row_bytes) {
        convert_f16_to_f32_row(dst, (const _Float16 *)src, (size_t)s->rows * (size_t)s->cols);
    } else {
        for (int64_t r = 0; r < s->rows; r++) {
            convert_f16_to_f32_row(
                dst + (size_t)r * (size_t)s->cols,
                (const _Float16 *)(src + (size_t)r * s->bpr),
                (size_t)s->cols);
        }
    }
    CVPixelBufferUnlockBaseAddress(s->pb, kCVPixelBufferLock_ReadOnly);
}

typedef struct DubuAneCompiledPlan {
    MLModel *model;
    MLDictionaryFeatureProvider *inputs;
    MLPredictionOptions *options;
    NSURL *compiled_url;
    MLModelConfiguration *config;
    DubuAneSurface x;
    DubuAneSurface w0;
    DubuAneSurface w1;
    DubuAneSurface y0;
    DubuAneSurface y1;
    int32_t is_dual;
    int32_t owns_compiled_url;
} DubuAneCompiledPlan;

static MLComputeUnits map_compute_units(int32_t mode) {
    if (mode == 1) {
        return MLComputeUnitsCPUOnly;
    }
    if (mode == 2) {
        return MLComputeUnitsAll;
    }
    if (@available(macOS 13.0, *)) {
        return MLComputeUnitsCPUAndNeuralEngine;
    }
    return MLComputeUnitsAll;
}

DubuAneCompiledPlan *dubu_ane_plan_create(
    const uint8_t *mlmodel_bytes,
    size_t mlmodel_len,
    const char *cache_dir_utf8,
    const char *cache_key_utf8,
    int64_t m,
    int64_t k,
    int64_t n,
    int32_t is_dual,
    int32_t compute_units_mode,
    int32_t *out_cache_hit,
    char *err_buf,
    size_t err_cap
) {
    @autoreleasepool {
        if (out_cache_hit) {
            *out_cache_hit = 0;
        }
        if (!mlmodel_bytes || mlmodel_len == 0 || m <= 0 || k <= 0 || n <= 0) {
            set_err(err_buf, err_cap, @"invalid CoreML plan arguments");
            return NULL;
        }

        NSFileManager *fm = [NSFileManager defaultManager];
        NSURL *compiledURL = nil;
        int32_t ownsCompiledURL = 0;

        if (cache_dir_utf8 && cache_key_utf8 && cache_dir_utf8[0] != '\0' && cache_key_utf8[0] != '\0') {
            NSString *cacheDir = [[NSString stringWithUTF8String:cache_dir_utf8]
                stringByAppendingPathComponent:@"coreml"];
            [fm createDirectoryAtPath:cacheDir withIntermediateDirectories:YES attributes:nil error:nil];
            NSString *cachedPath = [cacheDir
                stringByAppendingPathComponent:[NSString stringWithFormat:@"%s.mlmodelc", cache_key_utf8]];
            BOOL isDir = NO;
            if ([fm fileExistsAtPath:cachedPath isDirectory:&isDir] && isDir) {
                compiledURL = [NSURL fileURLWithPath:cachedPath isDirectory:YES];
                if (out_cache_hit) {
                    *out_cache_hit = 1;
                }
            } else {
                NSString *tmpSrcPath = [cacheDir
                    stringByAppendingPathComponent:[NSString stringWithFormat:@"%s.%@.mlmodel",
                                                                              cache_key_utf8,
                                                                              [[NSUUID UUID] UUIDString]]];
                NSData *modelData = [NSData dataWithBytes:mlmodel_bytes length:mlmodel_len];
                NSError *err = nil;
                if (![modelData writeToFile:tmpSrcPath options:NSDataWritingAtomic error:&err]) {
                    set_err(err_buf, err_cap, [NSString stringWithFormat:@"write .mlmodel failed: %@", err]);
                    return NULL;
                }
                NSURL *srcURL = [NSURL fileURLWithPath:tmpSrcPath];
                NSURL *tmpCompiled = [MLModel compileModelAtURL:srcURL error:&err];
                [fm removeItemAtURL:srcURL error:nil];
                if (!tmpCompiled) {
                    set_err(err_buf, err_cap, [NSString stringWithFormat:@"MLModel compileModelAtURL failed: %@", err]);
                    return NULL;
                }
                NSURL *dstURL = [NSURL fileURLWithPath:cachedPath isDirectory:YES];
                NSError *mvErr = nil;
                if ([fm moveItemAtURL:tmpCompiled toURL:dstURL error:&mvErr]) {
                    compiledURL = dstURL;
                } else if ([fm fileExistsAtPath:cachedPath isDirectory:&isDir] && isDir) {
                    [fm removeItemAtURL:tmpCompiled error:nil];
                    compiledURL = dstURL;
                } else {
                    compiledURL = tmpCompiled;
                    ownsCompiledURL = 1;
                }
            }
        } else {
            NSString *tmpDir = NSTemporaryDirectory();
            NSString *tmpSrcPath = [tmpDir
                stringByAppendingPathComponent:[NSString stringWithFormat:@"dubu_ane_%@.mlmodel",
                                                                          [[NSUUID UUID] UUIDString]]];
            NSData *modelData = [NSData dataWithBytes:mlmodel_bytes length:mlmodel_len];
            NSError *err = nil;
            if (![modelData writeToFile:tmpSrcPath options:NSDataWritingAtomic error:&err]) {
                set_err(err_buf, err_cap, [NSString stringWithFormat:@"write temp .mlmodel failed: %@", err]);
                return NULL;
            }
            NSURL *srcURL = [NSURL fileURLWithPath:tmpSrcPath];
            compiledURL = [MLModel compileModelAtURL:srcURL error:&err];
            [fm removeItemAtURL:srcURL error:nil];
            if (!compiledURL) {
                set_err(err_buf, err_cap, [NSString stringWithFormat:@"MLModel compileModelAtURL failed: %@", err]);
                return NULL;
            }
            ownsCompiledURL = 1;
        }

        MLModelConfiguration *cfg = [[MLModelConfiguration alloc] init];
        cfg.computeUnits = map_compute_units(compute_units_mode);

        NSError *loadErr = nil;
        MLModel *model = [MLModel modelWithContentsOfURL:compiledURL configuration:cfg error:&loadErr];
        if (!model) {
            if (ownsCompiledURL && compiledURL) {
                [fm removeItemAtURL:compiledURL error:nil];
            }
            set_err(err_buf, err_cap, [NSString stringWithFormat:@"MLModel load failed: %@", loadErr]);
            return NULL;
        }

        DubuAneCompiledPlan *plan = (DubuAneCompiledPlan *)calloc(1, sizeof(DubuAneCompiledPlan));
        if (!plan) {
            if (ownsCompiledURL && compiledURL) {
                [fm removeItemAtURL:compiledURL error:nil];
            }
            set_err(err_buf, err_cap, @"calloc DubuAneCompiledPlan failed");
            return NULL;
        }
        plan->model = model;
        plan->compiled_url = compiledURL;
        plan->config = cfg;
        plan->is_dual = is_dual ? 1 : 0;
        plan->owns_compiled_url = ownsCompiledURL;

        if (surface_init(&plan->x, m, k, err_buf, err_cap) != 0 ||
            surface_init(&plan->w0, k, n, err_buf, err_cap) != 0 ||
            surface_init(&plan->y0, m, n, err_buf, err_cap) != 0) {
            surface_destroy(&plan->x);
            surface_destroy(&plan->w0);
            surface_destroy(&plan->y0);
            if (plan->owns_compiled_url && plan->compiled_url) {
                [fm removeItemAtURL:plan->compiled_url error:nil];
            }
            plan->model = nil;
            plan->compiled_url = nil;
            plan->config = nil;
            free(plan);
            return NULL;
        }
        if (plan->is_dual) {
            if (surface_init(&plan->w1, k, n, err_buf, err_cap) != 0 ||
                surface_init(&plan->y1, m, n, err_buf, err_cap) != 0) {
                surface_destroy(&plan->x);
                surface_destroy(&plan->w0);
                surface_destroy(&plan->w1);
                surface_destroy(&plan->y0);
                surface_destroy(&plan->y1);
                if (plan->owns_compiled_url && plan->compiled_url) {
                    [fm removeItemAtURL:plan->compiled_url error:nil];
                }
                plan->model = nil;
                plan->compiled_url = nil;
                plan->config = nil;
                free(plan);
                return NULL;
            }
        }

        NSError *fpErr = nil;
        NSDictionary *inDict = plan->is_dual
            ? @{ @"X" : plan->x.arr, @"W0" : plan->w0.arr, @"W1" : plan->w1.arr }
            : @{ @"X" : plan->x.arr, @"W" : plan->w0.arr };
        plan->inputs = [[MLDictionaryFeatureProvider alloc] initWithDictionary:inDict error:&fpErr];
        if (!plan->inputs) {
            set_err(err_buf, err_cap, [NSString stringWithFormat:@"MLDictionaryFeatureProvider failed: %@", fpErr]);
            surface_destroy(&plan->x);
            surface_destroy(&plan->w0);
            surface_destroy(&plan->w1);
            surface_destroy(&plan->y0);
            surface_destroy(&plan->y1);
            if (plan->owns_compiled_url && plan->compiled_url) {
                [fm removeItemAtURL:plan->compiled_url error:nil];
            }
            plan->model = nil;
            plan->compiled_url = nil;
            plan->config = nil;
            free(plan);
            return NULL;
        }

        plan->options = [[MLPredictionOptions alloc] init];
        plan->options.outputBackings = plan->is_dual
            ? @{ @"Y0" : plan->y0.arr, @"Y1" : plan->y1.arr }
            : @{ @"Y" : plan->y0.arr };

        return plan;
    }
}

void dubu_ane_plan_destroy(DubuAneCompiledPlan *plan) {
    if (!plan) {
        return;
    }
    @autoreleasepool {
        surface_destroy(&plan->x);
        surface_destroy(&plan->w0);
        surface_destroy(&plan->w1);
        surface_destroy(&plan->y0);
        surface_destroy(&plan->y1);
        if (plan->owns_compiled_url && plan->compiled_url) {
            [[NSFileManager defaultManager] removeItemAtURL:plan->compiled_url error:nil];
        }
        plan->inputs = nil;
        plan->options = nil;
        plan->model = nil;
        plan->compiled_url = nil;
        plan->config = nil;
        free(plan);
    }
}

int32_t dubu_ane_plan_run_f16(
    DubuAneCompiledPlan *plan,
    const uint16_t *x_f16,
    const uint16_t *w_f16,
    uint16_t *y_f16,
    char *err_buf,
    size_t err_cap
) {
    if (!plan || plan->is_dual || !x_f16 || !w_f16 || !y_f16) {
        set_err(err_buf, err_cap, @"invalid arguments to dubu_ane_plan_run_f16");
        return -1;
    }
    @autoreleasepool {
        surface_write_f16(&plan->x, x_f16);
        surface_write_f16(&plan->w0, w_f16);
        NSError *err = nil;
        id<MLFeatureProvider> outp = [plan->model predictionFromFeatures:plan->inputs
                                                                 options:plan->options
                                                                   error:&err];
        if (!outp) {
            set_err(err_buf, err_cap, [NSString stringWithFormat:@"CoreML prediction failed: %@", err]);
            return -2;
        }
        surface_read_f16(&plan->y0, y_f16);
        return 0;
    }
}

int32_t dubu_ane_plan_run_f32_f16(
    DubuAneCompiledPlan *plan,
    const float *x_f32,
    const uint16_t *w_f16,
    float *y_f32,
    char *err_buf,
    size_t err_cap
) {
    if (!plan || plan->is_dual || !x_f32 || !w_f16 || !y_f32) {
        set_err(err_buf, err_cap, @"invalid arguments to dubu_ane_plan_run_f32_f16");
        return -1;
    }
    @autoreleasepool {
        surface_write_f32_as_f16(&plan->x, x_f32);
        surface_write_f16(&plan->w0, w_f16);
        NSError *err = nil;
        id<MLFeatureProvider> outp = [plan->model predictionFromFeatures:plan->inputs
                                                                 options:plan->options
                                                                   error:&err];
        if (!outp) {
            set_err(err_buf, err_cap, [NSString stringWithFormat:@"CoreML prediction failed: %@", err]);
            return -2;
        }
        surface_read_f16_as_f32(&plan->y0, y_f32);
        return 0;
    }
}

int32_t dubu_ane_plan_run_f32_f16_resident_w(
    DubuAneCompiledPlan *plan,
    const float *x_f32,
    float *y_f32,
    char *err_buf,
    size_t err_cap
) {
    if (!plan || plan->is_dual || !x_f32 || !y_f32) {
        set_err(err_buf, err_cap, @"invalid arguments to dubu_ane_plan_run_f32_f16_resident_w");
        return -1;
    }
    @autoreleasepool {
        surface_write_f32_as_f16(&plan->x, x_f32);
        NSError *err = nil;
        id<MLFeatureProvider> outp = [plan->model predictionFromFeatures:plan->inputs
                                                                 options:plan->options
                                                                   error:&err];
        if (!outp) {
            set_err(err_buf, err_cap, [NSString stringWithFormat:@"CoreML resident-W prediction failed: %@", err]);
            return -2;
        }
        surface_read_f16_as_f32(&plan->y0, y_f32);
        return 0;
    }
}

int32_t dubu_ane_plan_upload_w_f16(
    DubuAneCompiledPlan *plan,
    int32_t slot,
    const uint16_t *w_f16,
    char *err_buf,
    size_t err_cap
) {
    if (!plan || !w_f16) {
        set_err(err_buf, err_cap, @"invalid arguments to dubu_ane_plan_upload_w_f16");
        return -1;
    }
    DubuAneSurface *s = &plan->w0;
    if (slot == 3 && plan->is_dual) {
        s = &plan->w1;
    } else if (slot != 1) {
        set_err(err_buf, err_cap, @"dubu_ane_plan_upload_w_f16: bad slot");
        return -1;
    }
    surface_write_f16(s, w_f16);
    return 0;
}

int32_t dubu_ane_plan_predict_surfaces_only(
    DubuAneCompiledPlan *plan,
    char *err_buf,
    size_t err_cap
) {
    if (!plan) {
        set_err(err_buf, err_cap, @"dubu_ane_plan_predict_surfaces_only: null plan");
        return -1;
    }
    @autoreleasepool {
        NSError *err = nil;
        id<MLFeatureProvider> outp = [plan->model predictionFromFeatures:plan->inputs
                                                                 options:plan->options
                                                                   error:&err];
        if (!outp) {
            set_err(err_buf, err_cap, [NSString stringWithFormat:@"CoreML surface prediction failed: %@", err]);
            return -2;
        }
        return 0;
    }
}

int32_t dubu_ane_plan_run_dual_f32_f16(
    DubuAneCompiledPlan *plan,
    const float *x_f32,
    const uint16_t *w0_f16,
    const uint16_t *w1_f16,
    float *y0_f32,
    float *y1_f32,
    char *err_buf,
    size_t err_cap
) {
    if (!plan || !plan->is_dual || !x_f32 || !w0_f16 || !w1_f16 || !y0_f32 || !y1_f32) {
        set_err(err_buf, err_cap, @"invalid arguments to dubu_ane_plan_run_dual_f32_f16");
        return -1;
    }
    @autoreleasepool {
        surface_write_f32_as_f16(&plan->x, x_f32);
        surface_write_f16(&plan->w0, w0_f16);
        surface_write_f16(&plan->w1, w1_f16);
        NSError *err = nil;
        id<MLFeatureProvider> outp = [plan->model predictionFromFeatures:plan->inputs
                                                                 options:plan->options
                                                                   error:&err];
        if (!outp) {
            set_err(err_buf, err_cap, [NSString stringWithFormat:@"CoreML dual prediction failed: %@", err]);
            return -2;
        }
        surface_read_f16_as_f32(&plan->y0, y0_f32);
        surface_read_f16_as_f32(&plan->y1, y1_f32);
        return 0;
    }
}

int32_t dubu_ane_plan_preferred_device(
    DubuAneCompiledPlan *plan,
    char *out_buf,
    size_t out_cap
) {
    if (!plan || !out_buf || out_cap == 0) {
        return -1;
    }
    out_buf[0] = '\0';
    @autoreleasepool {
        if (@available(macOS 14.4, *)) {
            __block NSString *result = @"unknown";
            dispatch_semaphore_t sem = dispatch_semaphore_create(0);
            [MLComputePlan loadContentsOfURL:plan->compiled_url
                               configuration:plan->config
                           completionHandler:^(MLComputePlan *cplan, NSError *perr) {
                               if (!perr && cplan && cplan.modelStructure.program) {
                                   MLModelStructureProgramFunction *fn =
                                       cplan.modelStructure.program.functions[@"main"];
                                   NSString *fallback_dev = nil;
                                   for (MLModelStructureProgramOperation *op in fn.block.operations) {
                                       MLComputePlanDeviceUsage *du =
                                           [cplan computeDeviceUsageForMLProgramOperation:op];
                                       if (!du || !du.preferredComputeDevice) {
                                           continue;
                                       }
                                       NSString *desc = [du.preferredComputeDevice description];
                                       if ([op.operatorName isEqualToString:@"matmul"] ||
                                           [op.operatorName hasSuffix:@".matmul"]) {
                                           result = desc;
                                           break;
                                       }
                                       if (!fallback_dev) {
                                           fallback_dev = desc;
                                       }
                                   }
                                   if ([result isEqualToString:@"unknown"] && fallback_dev) {
                                       result = fallback_dev;
                                   }
                               }
                               dispatch_semaphore_signal(sem);
                           }];
            dispatch_semaphore_wait(sem, DISPATCH_TIME_FOREVER);
            snprintf(out_buf, out_cap, "%s", [result UTF8String]);
            return 0;
        }
        snprintf(out_buf, out_cap, "unknown");
        return 0;
    }
}

// Create a zero-copy Metal texture backed directly by the plan's 64B-aligned IOSurface
// so Metal GPU pre/post-processing shaders share activation memory with ANE with zero copy.
void *dubu_ane_surface_metal_texture(
    DubuAneCompiledPlan *plan,
    void *mtl_device_ptr,
    int32_t slot
) {
    if (!plan || !mtl_device_ptr) {
        return NULL;
    }
    @autoreleasepool {
        DubuAneSurface *s = &plan->x;
        if (slot == 1) s = &plan->w0;
        else if (slot == 2) s = &plan->y0;
        else if (slot == 3 && plan->is_dual) s = &plan->w1;
        else if (slot == 4 && plan->is_dual) s = &plan->y1;
        if (!s->pb) {
            return NULL;
        }
        IOSurfaceRef surf = CVPixelBufferGetIOSurface(s->pb);
        if (!surf) {
            return NULL;
        }
        id<MTLDevice> dev = (__bridge id<MTLDevice>)mtl_device_ptr;
        MTLTextureDescriptor *desc =
            [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR16Float
                                                               width:(NSUInteger)s->cols
                                                              height:(NSUInteger)s->rows
                                                           mipmapped:NO];
        desc.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
        desc.storageMode = MTLStorageModeShared;
        id<MTLTexture> tex = [dev newTextureWithDescriptor:desc iosurface:surf plane:0];
        return (__bridge_retained void *)tex;
    }
}

void dubu_ane_release_objc_object(void *obj) {
    if (obj) {
        CFRelease(obj);
    }
}
