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

std::shared_ptr<AiKgKernel> load_aikg_kernel(const std::string& so_path, std::string& error) {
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
    kernel->run = reinterpret_cast<AiKgKernel::run_fn>(dlsym(raw, "aikg_run"));
    auto* info = reinterpret_cast<info_fn>(dlsym(raw, "aikg_info"));
    if (version == nullptr || kernel->run == nullptr || info == nullptr) {
        error = so_path + ": missing ABI symbol(s) aikg_abi_version/aikg_run/aikg_info";
        return nullptr;
    }
    if (const int v = version(); v != AiKgKernel::abi_version) {
        error = so_path + ": ABI version " + std::to_string(v) + " != " + std::to_string(AiKgKernel::abi_version);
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
