// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <memory>
#include <string>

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
}

/**
 * A loaded aikernelgen kernel.so. Common symbols:
 *   int aikg_abi_version(void);   // 1 or 2
 *   const char* aikg_info(void);
 * ABI v1: void aikg_run(const int8_t* in, int8_t* out);
 * ABI v2: void aikg_run2(const void* const* inputs, void* const* outputs, const aikg_threads* thr);
 * Both entry points are re-entrant. The library stays loaded as long as any copy of `handle` is alive.
 */
struct AiKgKernel {
    using run_fn = void (*)(const int8_t*, int8_t*);
    using run2_fn = void (*)(const void* const*, void* const*, const aikg_threads*);

    std::shared_ptr<void> handle;
    int abi = 0;
    run_fn run = nullptr;
    run2_fn run2 = nullptr;
    std::string info;
};

/**
 * Loads `so_path` with dlopen(RTLD_NOW | RTLD_LOCAL), resolves the ABI symbols and checks that the ABI version equals
 * `expected_abi`. Returns nullptr and fills `error` on failure (always fails on non-Linux platforms).
 */
std::shared_ptr<AiKgKernel> load_aikg_kernel(const std::string& so_path, int expected_abi, std::string& error);

}  // namespace ov::intel_cpu
