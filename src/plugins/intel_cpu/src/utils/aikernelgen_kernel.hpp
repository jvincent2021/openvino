// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <memory>
#include <string>

namespace ov::intel_cpu {

/**
 * A loaded aikernelgen kernel.so (ABI v1):
 *   int aikg_abi_version(void);             // == 1
 *   void aikg_run(const int8_t*, int8_t*);  // re-entrant
 *   const char* aikg_info(void);
 * The library stays loaded as long as any copy of `handle` is alive.
 */
struct AiKgKernel {
    static constexpr int abi_version = 1;
    using run_fn = void (*)(const int8_t*, int8_t*);

    std::shared_ptr<void> handle;
    run_fn run = nullptr;
    std::string info;
};

/**
 * Loads `so_path` with dlopen(RTLD_NOW | RTLD_LOCAL), resolves the ABI symbols and checks the ABI version.
 * Returns nullptr and fills `error` on failure (always fails on non-Linux platforms).
 */
std::shared_ptr<AiKgKernel> load_aikg_kernel(const std::string& so_path, std::string& error);

}  // namespace ov::intel_cpu
