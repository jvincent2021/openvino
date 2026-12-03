// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "aikernelgen_kernel.hpp"

#include <map>
#include <memory>
#include <mutex>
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
    } else if (kernel->abi == 3) {
        kernel->prepare = reinterpret_cast<AiKgKernel::prepare_fn>(dlsym(raw, "aikg_prepare"));
        kernel->run3 = reinterpret_cast<AiKgKernel::run3_fn>(dlsym(raw, "aikg_run3"));
        kernel->release = reinterpret_cast<AiKgKernel::release_fn>(dlsym(raw, "aikg_release"));
        if (kernel->prepare == nullptr || kernel->run3 == nullptr || kernel->release == nullptr) {
            error = so_path + ": missing entry point(s) aikg_prepare/aikg_run3/aikg_release";
            return nullptr;
        }
    }
    if (kernel->run == nullptr && kernel->run2 == nullptr && kernel->run3 == nullptr) {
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

std::shared_ptr<AiKgKernel> load_aikg_kernel_shared(const std::string& so_path, int expected_abi, std::string& error) {
    static std::mutex mutex;
    static std::map<std::string, std::weak_ptr<AiKgKernel>> loaded;
    std::lock_guard<std::mutex> lock(mutex);
    auto& slot = loaded[so_path];
    if (auto kernel = slot.lock()) {
        if (kernel->abi != expected_abi) {
            error = so_path + ": ABI version " + std::to_string(kernel->abi) + " != " + std::to_string(expected_abi);
            return nullptr;
        }
        return kernel;
    }
    auto kernel = load_aikg_kernel(so_path, expected_abi, error);
    slot = kernel;
    return kernel;
}

int aikg_dtype_code(const ov::element::Type& type) {
    switch (type) {
    case ov::element::f32:
        return AIKG_DT_F32;
    case ov::element::f16:
        return AIKG_DT_F16;
    case ov::element::bf16:
        return AIKG_DT_BF16;
    case ov::element::u8:
        return AIKG_DT_U8;
    case ov::element::i8:
        return AIKG_DT_I8;
    case ov::element::i32:
        return AIKG_DT_I32;
    default:
        return AIKG_DT_NONE;
    }
}

}  // namespace ov::intel_cpu
