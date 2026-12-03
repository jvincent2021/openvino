// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

#include "config.h"

/**
 * Helpers shared by the aikernelgen passes (contract v1 int8 chains, v2 float plans, v3 LLM FC kernels): cache
 * directory handling, the FNV-1a 64 key, atomic file publication and the bridge process management (fork/exec with an
 * argv array, never via a shell).
 */
namespace ov::intel_cpu::aikg {

namespace fs = std::filesystem;

constexpr int template_timeout_s = 600;
constexpr int default_agent_budget_s = 900;
constexpr int agent_timeout_margin_s = 300;

void log_warning(const std::string& msg);
void log_info(const std::string& msg);
const char* mode_name(Config::AiKernelGenMode mode);

uint64_t fnv1a64(const uint8_t* data, size_t size, uint64_t h = 0xcbf29ce484222325ULL);
uint64_t fnv1a64(const std::string& data, uint64_t h = 0xcbf29ce484222325ULL);
std::string hex16(uint64_t v);

bool read_file(const fs::path& path, std::string& out);
// Writes `path` atomically (temp file + rename) unless it already exists.
void write_file_once(const fs::path& path, const void* data, size_t size);
// Writes `path` atomically (temp file + rename), replacing an existing file.
void write_file_atomic(const fs::path& path, const void* data, size_t size);
// Minimal extraction of a top-level string field from <dir>/meta.json.
std::string meta_string(const fs::path& dir, const std::string& field);
std::string env_or(const char* name, const std::string& fallback);
fs::path resolve_cache_dir(const Config::AiKernelGenConfig& cfg);

struct Bridge {
    std::string python;
    std::string requant;
    std::string openvino_pythonpath;  // exported to the bridge as OVAIKG_OPENVINO_PYTHONPATH
    std::vector<std::string> env;     // full child environment

    // v1: python -m ovaikg build --dir <dir> --mode <mode> [--requant R]
    std::vector<std::string> build_argv(const fs::path& dir, const char* mode) const;
    // v2: python -m ovaikg plan --dir <dir> --mode <mode>
    std::vector<std::string> plan_argv(const fs::path& dir, const char* mode) const;
    // v3: python -m ovaikg kernel3 --dir <dir> --mode <mode>
    std::vector<std::string> kernel3_argv(const fs::path& dir, const char* mode) const;
    // appends --model / --max-attempts / --time-budget-s
    static void add_agent_args(std::vector<std::string>& argv, const Config::AiKernelGenConfig& cfg);
};

/**
 * Child environment: the current environment with
 *  - PYTHONPATH prefixed by the bridge home,
 *  - OVAIKG_OPENVINO_PYTHONPATH = the Python bindings of the running OpenVINO build (property / env override, else
 *    derived from the location of this plugin library),
 *  - LD_LIBRARY_PATH prefixed by the directories of the loaded OpenVINO and TBB libraries.
 */
Bridge make_bridge(const Config::AiKernelGenConfig& cfg);

// Runs the bridge synchronously; stdout/stderr are appended to `log_path`. Returns an empty string on success.
std::string run_sync(std::vector<std::string> argv,
                     std::vector<std::string> env,
                     const fs::path& log_path,
                     int timeout_s);

// Launches the bridge fully detached (double fork + setsid). The child keeps an flock on `lock_path` for its whole
// lifetime, so at most one detached build runs per directory; a directory whose `log_path` already exists (and is not
// locked) is considered done. Returns an empty string on success.
std::string spawn_detached(std::vector<std::string> argv,
                           std::vector<std::string> env,
                           const fs::path& log_path,
                           const fs::path& lock_path,
                           const fs::path& pid_path,
                           bool& already_running,
                           bool& already_finished);

/**
 * Copies `so_path` to a content-addressed private file <dir>/loaded/kernel-<fnv>.so (dlopen() caches libraries by
 * path, so loading kernel.so directly would keep returning a stale library after the bridge atomically replaced it).
 * Returns the copy's path; throws std::runtime_error if the source is missing or empty.
 */
fs::path private_kernel_copy(const fs::path& so_path, const fs::path& dir);

}  // namespace ov::intel_cpu::aikg
