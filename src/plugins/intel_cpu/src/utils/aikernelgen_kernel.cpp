// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "aikernelgen_kernel.hpp"

#include <memory>
#include <string>

#if defined(__linux__)
#    include <dlfcn.h>
#endif

namespace ov::intel_cpu {

std::shared_ptr<AiKgKernel> load_aikg_kernel(const std::string& so_path, int expected_abi, std::string& error) {
#if defined(__linux__)
    void* raw = dlopen(so_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (raw == nullptr) {
        const char* msg = dlerror();
        error = "dlopen(" + so_path + ") failed: " + (msg != nullptr ? msg : "unknown error");
        return nullptr;
    }
    auto kernel = std::make_shared<AiKgKernel>();
    kernel->handle = std::shared_ptr<void>(raw, [](void* h) {
        dlclose(h);
    });

    using version_fn = int (*)();
    using info_fn = const char* (*)();
    auto* version = reinterpret_cast<version_fn>(dlsym(raw, "aikg_abi_version"));
    auto* info = reinterpret_cast<info_fn>(dlsym(raw, "aikg_info"));
    if (version == nullptr || info == nullptr) {
        error = so_path + ": missing ABI symbol(s) aikg_abi_version/aikg_info";
        return nullptr;
    }
    kernel->abi = version();
    if (kernel->abi != expected_abi) {
        error = so_path + ": ABI version " + std::to_string(kernel->abi) + " != " + std::to_string(expected_abi);
        return nullptr;
    }
    if (kernel->abi == 1) {
        kernel->run = reinterpret_cast<AiKgKernel::run_fn>(dlsym(raw, "aikg_run"));
    } else if (kernel->abi == 2) {
        kernel->run2 = reinterpret_cast<AiKgKernel::run2_fn>(dlsym(raw, "aikg_run2"));
    }
    if (kernel->run == nullptr && kernel->run2 == nullptr) {
        error = so_path + ": missing entry point " + (kernel->abi == 1 ? "aikg_run" : "aikg_run2");
        return nullptr;
    }
    const char* info_str = info();
    kernel->info = info_str != nullptr ? info_str : "";
    return kernel;
#else
    error = "aikernelgen kernels are only supported on Linux (" + so_path + ")";
    return nullptr;
#endif
}

}  // namespace ov::intel_cpu
