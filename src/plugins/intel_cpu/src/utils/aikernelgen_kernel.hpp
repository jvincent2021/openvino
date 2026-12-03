// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "openvino/core/type/element_type.hpp"

namespace ov::intel_cpu {

/**
 * Thread pool interface handed to ABI v2 kernels (layout fixed by the aikernelgen contract v2).
 * parallel_for(pool, n, fn, arg) runs fn(i, arg) for i in [0, n) on up to nthreads workers and returns when all are
 * done; n <= nthreads.
 */
extern "C" {
struct aikg_threads {
    int nthreads;
    void* pool;
    void (*parallel_for)(void* pool, int n, void (*fn)(int i, void* arg), void* arg);
};

/**
 * ABI v3 (contract v3, LLM FullyConnected kernels): constant inputs handed to aikg_prepare by pointer. `data` is
 * nullptr for an absent input; `dtype` uses the aikg_dtype codes below.
 */
struct aikg_const {
    const void* data;
    int64_t dims[4];
    int ndim;
    int dtype;
};
struct aikg_fc_consts {
    aikg_const weights;
    aikg_const scale;
    aikg_const zero_point;
    aikg_const bias;
};
}

// dtype codes of aikg_const::dtype (ABI v3, identical to ovaikg/runtime3.hpp)
enum aikg_dtype : int {
    AIKG_DT_NONE = 0,
    AIKG_DT_F32 = 1,
    AIKG_DT_F16 = 2,
    AIKG_DT_BF16 = 3,
    AIKG_DT_I8 = 4,
    AIKG_DT_U8 = 5,
    AIKG_DT_I32 = 6,
};

/**
 * A loaded aikernelgen kernel.so. Common symbols:
 *   int aikg_abi_version(void);   // 1 or 2
 *   const char* aikg_info(void);
 * ABI v1: void aikg_run(const int8_t* in, int8_t* out);
 * ABI v2: void aikg_run2(const void* const* inputs, void* const* outputs, const aikg_threads* thr);
 * ABI v3: void* aikg_prepare(const aikg_fc_consts* c, int threads, int64_t* extra_bytes);
 *         void aikg_run3(void* handle, const void* x, int64_t M, void* y, const aikg_threads* thr);
 *         void aikg_release(void* handle);
 * All run entry points are re-entrant. The library stays loaded as long as any copy of `handle` is alive.
 */
struct AiKgKernel {
    using run_fn = void (*)(const int8_t*, int8_t*);
    using run2_fn = void (*)(const void* const*, void* const*, const aikg_threads*);
    using prepare_fn = void* (*)(const aikg_fc_consts*, int, int64_t*);
    using run3_fn = void (*)(void*, const void*, int64_t, void*, const aikg_threads*);
    using release_fn = void (*)(void*);

    std::shared_ptr<void> handle;
    int abi = 0;
    run_fn run = nullptr;
    run2_fn run2 = nullptr;
    prepare_fn prepare = nullptr;
    run3_fn run3 = nullptr;
    release_fn release = nullptr;
    std::string info;
};

/**
 * Loads `so_path` with dlopen(RTLD_NOW | RTLD_LOCAL), resolves the ABI symbols and checks that the ABI version equals
 * `expected_abi`. Returns nullptr and fills `error` on failure (always fails on non-Linux platforms).
 */
std::shared_ptr<AiKgKernel> load_aikg_kernel(const std::string& so_path, int expected_abi, std::string& error);

/**
 * Same as load_aikg_kernel, but returns the already loaded kernel if `so_path` is loaded in this process (one dlopen
 * per kernel file, shared by every node using it).
 */
std::shared_ptr<AiKgKernel> load_aikg_kernel_shared(const std::string& so_path, int expected_abi, std::string& error);

// aikg_dtype code of an element type (AIKG_DT_NONE if the type has no code)
int aikg_dtype_code(const ov::element::Type& type);

}  // namespace ov::intel_cpu
