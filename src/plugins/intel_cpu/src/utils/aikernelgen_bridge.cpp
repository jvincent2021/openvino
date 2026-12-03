// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "aikernelgen_bridge.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <set>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "config.h"

#if defined(__linux__)
#    include <dlfcn.h>
#    include <fcntl.h>
#    include <link.h>
#    include <signal.h>
#    include <sys/file.h>
#    include <sys/stat.h>
#    include <sys/wait.h>
#    include <unistd.h>

extern char** environ;  // NOLINT(readability-redundant-declaration)
#endif

namespace ov::intel_cpu::aikg {

void log_warning(const std::string& msg) {
    std::cerr << "[AIKERNELGEN] WARNING: " << msg << " -> using the stock CPU plugin path" << '\n';
}

void log_info(const std::string& msg) {
    std::cerr << "[AIKERNELGEN] " << msg << '\n';
}

const char* mode_name(Config::AiKernelGenMode mode) {
    switch (mode) {
    case Config::AiKernelGenMode::Template:
        return "TEMPLATE";
    case Config::AiKernelGenMode::Async:
        return "ASYNC";
    case Config::AiKernelGenMode::Agent:
        return "AGENT";
    default:
        return "OFF";
    }
}

uint64_t fnv1a64(const uint8_t* data, size_t size, uint64_t h) {
    for (size_t i = 0; i < size; ++i) {
        h ^= data[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

uint64_t fnv1a64(const std::string& data, uint64_t h) {
    return fnv1a64(reinterpret_cast<const uint8_t*>(data.data()), data.size(), h);
}

std::string hex16(uint64_t v) {
    char buf[17];
    std::snprintf(buf, sizeof(buf), "%016llx", static_cast<unsigned long long>(v));
    return buf;
}

bool read_file(const fs::path& path, std::string& out) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        return false;
    }
    out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
    return static_cast<bool>(f) || f.eof();
}

void write_file_atomic(const fs::path& path, const void* data, size_t size) {
    std::error_code ec;
    const auto tmp = path.string() + ".tmp." + std::to_string(::getpid()) + "." +
                     std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        f.write(static_cast<const char*>(data), static_cast<std::streamsize>(size));
        if (!f) {
            fs::remove(tmp, ec);
            throw std::runtime_error("cannot write " + tmp);
        }
    }
    fs::rename(tmp, path, ec);
    if (ec) {
        fs::remove(tmp, ec);
        throw std::runtime_error("cannot rename " + tmp + " -> " + path.string());
    }
}

void write_file_once(const fs::path& path, const void* data, size_t size) {
    std::error_code ec;
    if (fs::exists(path, ec)) {
        return;
    }
    write_file_atomic(path, data, size);
}

std::string meta_string(const fs::path& dir, const std::string& field) {
    std::string meta;
    if (!read_file(dir / "meta.json", meta)) {
        return {};
    }
    const auto pos = meta.find("\"" + field + "\"");
    if (pos == std::string::npos) {
        return {};
    }
    const auto colon = meta.find(':', pos);
    const auto q1 = colon == std::string::npos ? colon : meta.find_first_not_of(" \t\r\n", colon + 1);
    if (q1 == std::string::npos || meta[q1] != '"') {
        return {};
    }
    const auto q2 = meta.find('"', q1 + 1);
    return q2 == std::string::npos ? std::string{} : meta.substr(q1 + 1, q2 - q1 - 1);
}

std::string env_or(const char* name, const std::string& fallback) {
    const char* v = std::getenv(name);
    return (v != nullptr && *v != '\0') ? std::string(v) : fallback;
}

fs::path resolve_cache_dir(const Config::AiKernelGenConfig& cfg) {
    fs::path dir = cfg.cacheDir;
    if (dir.empty()) {
        dir = env_or("OVAIKG_CACHE_DIR", "");
    }
    if (dir.empty()) {
        dir = fs::path(env_or("HOME", ".")) / ".cache" / "ov_aikernelgen";
    }
    std::error_code ec;
    const auto abs = fs::absolute(dir, ec);
    return ec ? dir : abs.lexically_normal();
}

std::vector<std::string> Bridge::build_argv(const fs::path& dir, const char* mode) const {
    std::vector<std::string> argv{python, "-m", "ovaikg", "build", "--dir", dir.string(), "--mode", mode};
    if (!requant.empty()) {
        argv.insert(argv.end(), {"--requant", requant});
    }
    return argv;
}

std::vector<std::string> Bridge::plan_argv(const fs::path& dir, const char* mode) const {
    return {python, "-m", "ovaikg", "plan", "--dir", dir.string(), "--mode", mode};
}

std::vector<std::string> Bridge::kernel3_argv(const fs::path& dir, const char* mode) const {
    return {python, "-m", "ovaikg", "kernel3", "--dir", dir.string(), "--mode", mode};
}

void Bridge::add_agent_args(std::vector<std::string>& argv, const Config::AiKernelGenConfig& cfg) {
    argv.insert(argv.end(), {"--model", cfg.agentModel});
    if (cfg.agentMaxAttempts > 0) {
        argv.insert(argv.end(), {"--max-attempts", std::to_string(cfg.agentMaxAttempts)});
    }
    if (cfg.agentTimeBudgetS > 0) {
        argv.insert(argv.end(), {"--time-budget-s", std::to_string(cfg.agentTimeBudgetS)});
    }
}

#if defined(__linux__)
namespace {

fs::path this_library_dir() {
    Dl_info info{};
    if (::dladdr(reinterpret_cast<const void*>(&this_library_dir), &info) == 0 || info.dli_fname == nullptr) {
        return {};
    }
    std::error_code ec;
    const auto p = fs::canonical(info.dli_fname, ec);
    return ec ? fs::path(info.dli_fname).parent_path() : p.parent_path();
}

// Directories of the loaded OpenVINO and TBB libraries, in load order.
std::vector<std::string> runtime_library_dirs() {
    std::vector<std::string> dirs{this_library_dir().string()};
    ::dl_iterate_phdr(
        [](struct dl_phdr_info* info, size_t, void* data) -> int {
            if (info->dlpi_name == nullptr || *info->dlpi_name == '\0') {
                return 0;
            }
            const fs::path p(info->dlpi_name);
            const auto name = p.filename().string();
            if (name.rfind("libopenvino", 0) == 0 || name.rfind("libtbb", 0) == 0) {
                auto* out = static_cast<std::vector<std::string>*>(data);
                out->push_back(p.parent_path().string());
            }
            return 0;
        },
        &dirs);
    std::vector<std::string> unique;
    for (const auto& d : dirs) {
        if (!d.empty() && std::find(unique.begin(), unique.end(), d) == unique.end()) {
            unique.push_back(d);
        }
    }
    return unique;
}

std::string derive_openvino_pythonpath() {
    const auto lib_dir = this_library_dir();
    if (lib_dir.empty()) {
        return {};
    }
    std::error_code ec;
    // build tree: <bin>/intel64/<cfg>/python ; install tree: <root>/runtime/lib/intel64 -> <root>/python
    for (const auto& cand : {lib_dir / "python", lib_dir / ".." / ".." / ".." / "python"}) {
        if (fs::exists(cand / "openvino" / "__init__.py", ec)) {
            const auto c = fs::canonical(cand, ec);
            return ec ? cand.string() : c.string();
        }
    }
    return {};
}

}  // namespace
#endif

Bridge make_bridge(const Config::AiKernelGenConfig& cfg) {
    Bridge b;
    b.requant = cfg.requant;
    const std::string home = cfg.home.empty() ? env_or("OVAIKG_HOME", "") : cfg.home;
    b.python = cfg.python.empty() ? env_or("OVAIKG_PYTHON", "") : cfg.python;
    if (b.python.empty()) {
        std::error_code ec;
        const auto venv_python = fs::path(home) / ".venv" / "bin" / "python";
        b.python = (!home.empty() && fs::exists(venv_python, ec)) ? venv_python.string() : "python3";
    }
#if defined(__linux__)
    b.openvino_pythonpath = !cfg.openvinoPythonPath.empty()
                                ? cfg.openvinoPythonPath
                                : env_or("OVAIKG_OPENVINO_PYTHONPATH", derive_openvino_pythonpath());
    std::string lib_prefix;
    for (const auto& d : runtime_library_dirs()) {
        lib_prefix += (lib_prefix.empty() ? "" : ":") + d;
    }
    bool has_pythonpath = false;
    bool has_ld_path = false;
    for (char** e = environ; e != nullptr && *e != nullptr; ++e) {
        std::string kv(*e);
        if (kv.rfind("PYTHONPATH=", 0) == 0) {
            has_pythonpath = true;
            if (!home.empty()) {
                kv = "PYTHONPATH=" + home + (kv.size() > 11 ? ":" + kv.substr(11) : "");
            }
        } else if (kv.rfind("LD_LIBRARY_PATH=", 0) == 0) {
            has_ld_path = true;
            if (!lib_prefix.empty()) {
                kv = "LD_LIBRARY_PATH=" + lib_prefix + (kv.size() > 16 ? ":" + kv.substr(16) : "");
            }
        } else if (kv.rfind("OVAIKG_OPENVINO_PYTHONPATH=", 0) == 0) {
            continue;
        }
        b.env.push_back(std::move(kv));
    }
    if (!has_pythonpath && !home.empty()) {
        b.env.push_back("PYTHONPATH=" + home);
    }
    if (!has_ld_path && !lib_prefix.empty()) {
        b.env.push_back("LD_LIBRARY_PATH=" + lib_prefix);
    }
    if (!b.openvino_pythonpath.empty()) {
        b.env.push_back("OVAIKG_OPENVINO_PYTHONPATH=" + b.openvino_pythonpath);
    }
#endif
    return b;
}

#if defined(__linux__)
namespace {

std::vector<char*> to_cstrings(std::vector<std::string>& v) {
    std::vector<char*> res;
    res.reserve(v.size() + 1);
    for (auto& s : v) {
        res.push_back(s.data());
    }
    res.push_back(nullptr);
    return res;
}

struct Fd {
    int fd = -1;
    explicit Fd(int f) : fd(f) {}
    Fd(const Fd&) = delete;
    Fd& operator=(const Fd&) = delete;
    ~Fd() {
        if (fd >= 0) {
            ::close(fd);
        }
    }
};

std::string describe(const std::vector<std::string>& argv) {
    std::string s = argv.empty() ? std::string("?") : argv[0];
    for (size_t i = 1; i < argv.size() && i < 8; ++i) {
        if (argv[i] == "--dir" && i + 1 < argv.size()) {
            ++i;
            continue;
        }
        s += " " + argv[i];
    }
    return s;
}

}  // namespace

std::string run_sync(std::vector<std::string> argv,
                     std::vector<std::string> env,
                     const fs::path& log_path,
                     int timeout_s) {
    const auto what = describe(argv);
    auto c_argv = to_cstrings(argv);
    auto c_env = to_cstrings(env);
    Fd log_fd(::open(log_path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644));
    Fd null_fd(::open("/dev/null", O_RDONLY | O_CLOEXEC));
    if (log_fd.fd < 0 || null_fd.fd < 0) {
        return "cannot open " + log_path.string();
    }
    const pid_t pid = ::fork();
    if (pid < 0) {
        return std::string("fork failed: ") + std::strerror(errno);
    }
    if (pid == 0) {
        ::setpgid(0, 0);  // own process group so that a timeout kills the bridge and its compilers
        ::dup2(null_fd.fd, STDIN_FILENO);
        ::dup2(log_fd.fd, STDOUT_FILENO);
        ::dup2(log_fd.fd, STDERR_FILENO);
        ::execvpe(c_argv[0], c_argv.data(), c_env.data());
        _exit(127);
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
    int status = 0;
    while (true) {
        const pid_t r = ::waitpid(pid, &status, WNOHANG);
        if (r == pid) {
            break;
        }
        if (r < 0 && errno != EINTR) {
            return std::string("waitpid failed: ") + std::strerror(errno);
        }
        if (std::chrono::steady_clock::now() > deadline) {
            ::kill(-pid, SIGKILL);
            ::waitpid(pid, &status, 0);
            return "bridge timed out after " + std::to_string(timeout_s) + " s (see " + log_path.string() + ")";
        }
        ::usleep(10000);
    }
    if (WIFEXITED(status) && WEXITSTATUS(status) == 0) {
        return {};
    }
    const std::string how = WIFEXITED(status) ? "exit code " + std::to_string(WEXITSTATUS(status))
                                              : "signal " + std::to_string(WTERMSIG(status));
    return "bridge '" + what + "' failed with " + how +
           (WIFEXITED(status) && WEXITSTATUS(status) == 127 ? " (python not found?)" : "") + " (see " +
           log_path.string() + ")";
}

std::string spawn_detached(std::vector<std::string> argv,
                           std::vector<std::string> env,
                           const fs::path& log_path,
                           const fs::path& lock_path,
                           const fs::path& pid_path,
                           bool& already_running,
                           bool& already_finished) {
    already_running = false;
    already_finished = false;
    auto c_argv = to_cstrings(argv);
    auto c_env = to_cstrings(env);
    Fd lock_fd(::open(lock_path.c_str(), O_RDWR | O_CREAT | O_CLOEXEC, 0644));
    if (lock_fd.fd < 0) {
        return "cannot open " + lock_path.string();
    }
    if (::flock(lock_fd.fd, LOCK_EX | LOCK_NB) != 0) {
        already_running = true;
        return {};
    }
    std::error_code ec;
    if (fs::exists(log_path, ec)) {
        already_finished = true;
        return {};
    }
    Fd log_fd(::open(log_path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0644));
    Fd null_fd(::open("/dev/null", O_RDONLY | O_CLOEXEC));
    Fd pid_fd(::open(pid_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0644));
    if (log_fd.fd < 0 || null_fd.fd < 0 || pid_fd.fd < 0) {
        return "cannot open " + log_path.string() + " / " + pid_path.string();
    }
    const pid_t pid = ::fork();
    if (pid < 0) {
        return std::string("fork failed: ") + std::strerror(errno);
    }
    if (pid == 0) {
        ::setsid();
        const pid_t grandchild = ::fork();
        if (grandchild != 0) {
            _exit(grandchild > 0 ? 0 : 1);
        }
        ::dup2(null_fd.fd, STDIN_FILENO);
        ::dup2(log_fd.fd, STDOUT_FILENO);
        ::dup2(log_fd.fd, STDERR_FILENO);
        ::fcntl(lock_fd.fd, F_SETFD, 0);  // keep holding the lock across exec
        char buf[24];
        int n = 0;
        for (auto v = static_cast<unsigned long>(::getpid()); v != 0 || n == 0; v /= 10) {
            buf[n++] = static_cast<char>('0' + v % 10);
        }
        char line[24];
        for (int i = 0; i < n; ++i) {
            line[i] = buf[n - 1 - i];
        }
        line[n] = '\n';
        [[maybe_unused]] auto written = ::write(pid_fd.fd, line, n + 1);
        ::execvpe(c_argv[0], c_argv.data(), c_env.data());
        _exit(127);
    }
    int status = 0;
    while (::waitpid(pid, &status, 0) < 0 && errno == EINTR) {
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        return "detached launch failed";
    }
    return {};
}
#else
std::string run_sync(std::vector<std::string>, std::vector<std::string>, const fs::path&, int) {
    return "aikernelgen is only supported on Linux";
}

std::string spawn_detached(std::vector<std::string>,
                           std::vector<std::string>,
                           const fs::path&,
                           const fs::path&,
                           const fs::path&,
                           bool&,
                           bool&) {
    return "aikernelgen is only supported on Linux";
}
#endif

fs::path private_kernel_copy(const fs::path& so_path, const fs::path& dir) {
    std::string so_bytes;
    if (!read_file(so_path, so_bytes) || so_bytes.empty()) {
        throw std::runtime_error("missing or empty " + so_path.string());
    }
    std::error_code ec;
    const fs::path loaded_dir = dir / "loaded";
    fs::create_directories(loaded_dir, ec);
    const auto loaded = loaded_dir / ("kernel-" + hex16(fnv1a64(so_bytes)) + ".so");
    write_file_once(loaded, so_bytes.data(), so_bytes.size());
    return loaded;
}

}  // namespace ov::intel_cpu::aikg
