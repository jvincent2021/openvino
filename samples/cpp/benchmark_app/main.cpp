// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <utility>
#include <vector>

// clang-format off
#include <nlohmann/json.hpp>

#include "openvino/openvino.hpp"
#include "openvino/pass/serialize.hpp"

#ifndef IN_OV_COMPONENT
#    define IN_OV_COMPONENT
#    define WAS_OV_LIBRARY_DEFINED
#endif

#ifdef WAS_OV_LIBRARY_DEFINED
#    undef IN_OV_COMPONENT
#    undef WAS_OV_LIBRARY_DEFINED
#endif

#include "samples/args_helper.hpp"
#include "samples/common.hpp"
#include "samples/slog.hpp"

#include "benchmark_app.hpp"
#include "infer_request_wrap.hpp"
#include "inputs_filling.hpp"
#include "remote_tensors_filling.hpp"
#include "statistics_report.hpp"
#include "utils.hpp"

#if defined(_WIN32)
#include <windows.h>
#include <psapi.h>
#elif defined(__APPLE__)
#include <sys/resource.h>
#elif defined(__linux__)
#include <sched.h>

#include <fstream>
#include <iomanip>
#include <regex>
#include <sstream>
#else
#error "unsupported OS"
#endif

// clang-format on

namespace {

#if defined(_WIN32)

int64_t get_peak_memory_usage() {
    PROCESS_MEMORY_COUNTERS mem_counters;
    if (!GetProcessMemoryInfo(GetCurrentProcess(), &mem_counters, sizeof(mem_counters))) {
        throw std::runtime_error("Can't get system memory values");
    }

    // Linux tracks memory usage in pages and then converts them to kB.
    // Thus, there is always some room for inaccuracy as pages are not guaranteed to be fully used.
    // In Windows, the situation is different: the system returns the memory usage in bytes, not in pages.
    // To align the output between the two operating systems as closely as possible, we have two options:
    //     1. Use rounding to the nearest integer.
    //     2. Try to estimate the number of pages used in Windows. However,
    //         this approach is likely to be inaccurate as well, so option 1 was chosen.
    static constexpr double bytes_in_kilobyte = 1024.0;

    // please note then we calculate difference
    // to get peak memory increment value, so we return int64, not size_t
    return static_cast<int64_t>(std::round(mem_counters.PeakWorkingSetSize / bytes_in_kilobyte));
}

#elif defined(__APPLE__)

int64_t get_peak_memory_usage() {
    struct rusage usage;
    // There is no VmPeak on macOS, so the only way is to use ru_maxrss.
    // Please note, there's a difference between ru_maxrss and VmPeak:
    // ru_maxrss is the maximum amount of physical memory (RAM) occupied by the process
    // which, does not include memory-mapped files, pages reserved but not used, etc.
    if (getrusage(RUSAGE_SELF, &usage) != 0) {
        throw std::runtime_error("Can't get system memory values");
    }

    // in kilobytes
    return static_cast<int64_t>(usage.ru_maxrss);
}

#else

int64_t get_peak_memory_usage() {
    size_t peak_mem_usage_kB = 0;

    std::ifstream status_file("/proc/self/status");
    std::string line;
    std::regex vm_peak_regex("VmPeak:");
    std::smatch vm_match;
    bool mem_values_found = false;
    while (std::getline(status_file, line)) {
        if (std::regex_search(line, vm_match, vm_peak_regex)) {
            std::istringstream iss(vm_match.suffix());
            iss >> peak_mem_usage_kB;
            mem_values_found = true;
        }
    }

    if (!mem_values_found) {
        throw std::runtime_error("Can't get system memory values");
    }

    // please note then we calculate difference
    // to get peak memory increment value, so we return int64, not size_t
    return static_cast<int64_t>(peak_mem_usage_kB);
}

#endif

bool parse_and_check_command_line(int argc, char* argv[]) {
    // ---------------------------Parsing and validating input
    // arguments--------------------------------------
    slog::info << "Parsing input parameters" << slog::endl;
    gflags::ParseCommandLineNonHelpFlags(&argc, &argv, true);
    if (FLAGS_help || FLAGS_h) {
        show_usage();
        showAvailableDevices();
        return false;
    }

    if (FLAGS_m.empty()) {
        show_usage();
        throw std::logic_error("Model is required but not set. Please set -m option.");
    }

    if (FLAGS_latency_percentile > 100 || FLAGS_latency_percentile < 1) {
        show_usage();
        throw std::logic_error("The percentile value is incorrect. The applicable values range is [1, 100].");
    }
    if (FLAGS_api == "") {
        FLAGS_api = FLAGS_hint == "latency" ? "sync" : "async";
    }
    if (FLAGS_api != "async" && FLAGS_api != "sync") {
        throw std::logic_error("Incorrect API. Please set -api option to `sync` or `async` value.");
    }
    if (FLAGS_api == "sync") {
        if ((FLAGS_t == 0) && FLAGS_niter != 0 && (FLAGS_nireq > FLAGS_niter)) {
            throw std::logic_error(
                "Number of iterations should be greater than number of infer requests when using sync API.");
        }
    }
    if (!FLAGS_hint.empty() && FLAGS_hint != "throughput" && FLAGS_hint != "tput" && FLAGS_hint != "latency" &&
        FLAGS_hint != "cumulative_throughput" && FLAGS_hint != "ctput" && FLAGS_hint != "none") {
        throw std::logic_error("Incorrect performance hint. Please set -hint option to"
                               "`throughput`(tput), `latency', 'cumulative_throughput'(ctput) value or 'none'.");
    }
    if (FLAGS_hint != "none" && (FLAGS_nstreams != "" || FLAGS_nthreads != 0 || FLAGS_pin != "")) {
        throw std::logic_error("-nstreams, -nthreads and -pin options are fine tune options. To use them you "
                               "should explicitly set -hint option to none. This is not OpenVINO limitation "
                               "(those options can be used in OpenVINO together), but a benchmark_app UI rule.");
    }
    if (!FLAGS_report_type.empty() && FLAGS_report_type != noCntReport && FLAGS_report_type != averageCntReport &&
        FLAGS_report_type != detailedCntReport && FLAGS_report_type != sortDetailedCntReport) {
        std::string err = "only " + std::string(noCntReport) + "/" + std::string(averageCntReport) + "/" +
                          std::string(detailedCntReport) + "/" + std::string(sortDetailedCntReport) +
                          " report types are supported (invalid -report_type option value)";
        throw std::logic_error(err);
    }

    if ((FLAGS_report_type == averageCntReport) && ((FLAGS_d.find("MULTI") != std::string::npos))) {
        throw std::logic_error("only " + std::string(detailedCntReport) + " report type is supported for MULTI device");
    }

    if (!FLAGS_pcsort.empty() && FLAGS_pcsort != "sort" && FLAGS_pcsort != "no_sort" && FLAGS_pcsort != "simple_sort") {
        std::string pcsort_err = std::string("Incorrect performance count sort . Please set -pcsort option to ") +
                                 std::string("'sort', 'no_sort', 'simple_sort'.");
        throw std::logic_error(pcsort_err);
    }

    bool isNetworkCompiled = fileExt(FLAGS_m) == "blob";
    bool isPrecisionSet = !(FLAGS_ip.empty() && FLAGS_op.empty() && FLAGS_iop.empty());
    if (isNetworkCompiled && isPrecisionSet) {
        std::string err = std::string("Cannot set precision for a compiled model. ") +
                          std::string("Please re-compile your model with required precision.");

        throw std::logic_error(err);
    }
    return true;
}

void next_step(const std::string additional_info = "") {
    static size_t step_id = 0;
    static const std::map<size_t, std::string> step_names = {{1, "Parsing and validating input arguments"},
                                                             {2, "Loading OpenVINO Runtime"},
                                                             {3, "Setting device configuration"},
                                                             {4, "Reading model files"},
                                                             {5, "Resizing model to match image sizes and given batch"},
                                                             {6, "Configuring input of the model"},
                                                             {7, "Loading the model to the device"},
                                                             {8, "Querying optimal runtime parameters"},
                                                             {9, "Creating infer requests and preparing input tensors"},
                                                             {10, "Measuring performance"},
                                                             {11, "Dumping statistics report"}};

    step_id++;

    OPENVINO_ASSERT(step_names.count(step_id) != 0,
                    "Step ID ",
                    step_id,
                    " is out of total steps number ",
                    step_names.size());

    std::cout << "[Step " << step_id << "/" << step_names.size() << "] " << step_names.at(step_id)
              << (additional_info.empty() ? "" : " (" + additional_info + ")") << std::endl;
}

void handle_performance_hint(const std::string& device, const ov::Core& core, ov::AnyMap& config) {
    ov::hint::PerformanceMode ov_perf_hint = ov::hint::PerformanceMode::THROUGHPUT;
    auto supported_properties = core.get_property(device, ov::supported_properties);
    if (std::find(supported_properties.begin(), supported_properties.end(), ov::hint::performance_mode) !=
        supported_properties.end()) {
        // Use FLAGS_hint to decide performance mode:
        //
        // "throughput" or "tput": THROUGHPUT mode
        // "cumulative_throughput" or "ctput": CUMULATIVE_THROUGHPUT mode
        // "latency": LATENCY mode
        // "none": not set ov::hint::performance_mode, let plugin use its default performance mode
        // ""    : use default THROUGHPUT mode, if FLAG_api="sync" then set LATENCY mode
        if (FLAGS_hint != "" && FLAGS_hint != "none") {
            if (FLAGS_hint == "throughput" || FLAGS_hint == "tput") {
                ov_perf_hint = ov::hint::PerformanceMode::THROUGHPUT;
            } else if (FLAGS_hint == "latency") {
                ov_perf_hint = ov::hint::PerformanceMode::LATENCY;
            } else if (FLAGS_hint == "cumulative_throughput" || FLAGS_hint == "ctput") {
                ov_perf_hint = ov::hint::PerformanceMode::CUMULATIVE_THROUGHPUT;
            } else {
                throw std::logic_error(
                    "Incorrect performance hint. Please set -hint option to"
                    "`throughput`(tput), `latency', 'cumulative_throughput'(ctput) value or 'none'.");
            }
        } else if (FLAGS_hint == "") {
            ov_perf_hint = ov::hint::PerformanceMode::THROUGHPUT;
            if (FLAGS_api == "sync") {
                ov_perf_hint = ov::hint::PerformanceMode::LATENCY;
            }
            slog::warn << "Performance hint was not explicitly specified in command line. "
                          "Device("
                       << device << ") performance hint will be set to " << ov_perf_hint << "." << slog::endl;
        }

        if (FLAGS_hint != "none") {
            // apply command line hint setting and override if hint exists
            config[ov::hint::performance_mode.name()] = ov_perf_hint;
        } else {
            config.erase(ov::hint::performance_mode.name());
        }
    } else {
        if (FLAGS_hint != "none" && FLAGS_hint != "") {
            slog::warn << "Device(" << device << ") does not support performance hint property(-hint)." << slog::endl;
        }
    }
    return;
}

void setDeviceProperty(ov::Core& core,
                       std::string& device,
                       ov::AnyMap& device_config,
                       const std::pair<std::string, ov::Any>& property,
                       const std::pair<std::string, ov::Any>& config = {}) {
    auto supported_properties = core.get_property(device, ov::supported_properties);
    auto supported = [&](const std::string& key) {
        return std::find(std::begin(supported_properties), std::end(supported_properties), key) !=
               std::end(supported_properties);
    };
    // check if the HW device supported this property
    std::pair<std::string, ov::Any> device_property;
    if (!config.first.empty() && supported(config.first)) {
        device_property = config;
    } else if (supported(property.first))
        device_property = property;

    if (device_property.first.empty())
        return;

    update_device_properties_setting(device, device_config, device_property);
}

void warn_if_no_batch(const benchmark_app::InputsInfo& first_inputs) {
    if (!std::any_of(first_inputs.begin(),
                     first_inputs.end(),
                     [](const std::pair<const std::string, benchmark_app::InputInfo>& info) {
                         return ov::layout::has_batch(info.second.layout);
                     })) {
        slog::warn << "No batch dimension was found, assuming batch to be 1. Beware: this might affect FPS calculation."
                   << slog::endl;
    }
}

void fuse_mean_scale(ov::preprocess::PrePostProcessor& preproc, const benchmark_app::InputsInfo& app_inputs_info) {
    // TODO: remove warning after 23.3 release
    bool warned = false;
    constexpr char warn_msg[] = "Mean/scale values are fused into the model. This slows down performance compared to "
                                "--imean and --iscale which existed before";
    for (const std::pair<std::string, benchmark_app::InputInfo> input_info : app_inputs_info) {
        if (!input_info.second.mean.empty()) {
            if (!warned) {
                slog::warn << warn_msg << slog::endl;
                warned = true;
            }
            preproc.input(input_info.first)
                .preprocess()
                .convert_element_type(ov::element::f32)
                .mean(input_info.second.mean);
        }
        if (!input_info.second.scale.empty()) {
            if (!warned) {
                slog::warn << warn_msg << slog::endl;
                warned = true;
            }
            preproc.input(input_info.first)
                .preprocess()
                .convert_element_type(ov::element::f32)
                .scale(input_info.second.scale);
        }
    }
}

std::string to_upper(std::string s) {
    std::transform(s.begin(), s.end(), s.begin(), [](unsigned char c) {
        return static_cast<char>(std::toupper(c));
    });
    return s;
}

bool aikernelgen_enabled() {
    return !FLAGS_aikernelgen.empty() && to_upper(FLAGS_aikernelgen) != "OFF";
}

void set_aikernelgen_config(ov::AnyMap& device_config) {
    if (FLAGS_aikernelgen.empty()) {
        return;
    }
    device_config["AIKERNELGEN_MODE"] = to_upper(FLAGS_aikernelgen);
    if (!FLAGS_aikernelgen_cache.empty())
        device_config["AIKERNELGEN_CACHE_DIR"] = FLAGS_aikernelgen_cache;
    if (!FLAGS_aikernelgen_home.empty())
        device_config["AIKERNELGEN_HOME"] = FLAGS_aikernelgen_home;
    if (!FLAGS_aikernelgen_python.empty())
        device_config["AIKERNELGEN_PYTHON"] = FLAGS_aikernelgen_python;
    if (!FLAGS_aikernelgen_granularity.empty())
        device_config["AIKERNELGEN_GRANULARITY"] = to_upper(FLAGS_aikernelgen_granularity);
    if (!FLAGS_aikernelgen_requant.empty())
        device_config["AIKERNELGEN_REQUANT"] = FLAGS_aikernelgen_requant;
}

struct LatencyStats {
    double median_us = 0.0;
    double min_us = 0.0;
    double avg_us = 0.0;
    double p99_us = 0.0;
    size_t count = 0;
};

LatencyStats get_latency_stats(std::vector<double> lat_us) {
    LatencyStats st;
    if (lat_us.empty())
        return st;
    std::sort(lat_us.begin(), lat_us.end());
    st.count = lat_us.size();
    st.min_us = lat_us.front();
    st.median_us = st.count % 2 ? lat_us[st.count / 2] : (lat_us[st.count / 2 - 1] + lat_us[st.count / 2]) / 2;
    st.p99_us = lat_us[std::min(st.count - 1, static_cast<size_t>(std::ceil(0.99 * st.count)) - 1)];
    double sum = 0.0;
    for (auto v : lat_us)
        sum += v;
    st.avg_us = sum / st.count;
    return st;
}

// element access as double; returns false for unsupported element types
bool tensor_values(const ov::Tensor& t, std::vector<double>& out) {
    out.resize(t.get_size());
    auto copy = [&](const auto* p) {
        for (size_t i = 0; i < out.size(); ++i)
            out[i] = static_cast<double>(static_cast<float>(p[i]));
    };
    const auto type = t.get_element_type();
    if (type == ov::element::f32) {
        copy(t.data<const float>());
    } else if (type == ov::element::f16) {
        copy(t.data<const ov::float16>());
    } else if (type == ov::element::bf16) {
        copy(t.data<const ov::bfloat16>());
    } else if (type == ov::element::i8) {
        copy(t.data<const int8_t>());
    } else if (type == ov::element::u8) {
        copy(t.data<const uint8_t>());
    } else if (type == ov::element::i32) {
        copy(t.data<const int32_t>());
    } else {
        return false;
    }
    return true;
}

// Accumulated difference of output `a` against reference `b`:
//   max_abs = max|a-b|, max_rel = max(|a-b| / max(|b|, 1e-6)), global_rel = max|a-b| / max|b|,
//   top1 = fraction of rows of a 2-D [rows, classes>1] output whose argmax agrees.
struct DiffStats {
    bool supported = true;
    bool float_type = false;
    double max_abs = 0.0;
    double max_rel = 0.0;
    double max_ref = 0.0;
    size_t top1_rows = 0;
    size_t top1_agree = 0;

    double global_rel() const {
        return max_ref > 0 ? max_abs / max_ref : (max_abs > 0 ? std::numeric_limits<double>::infinity() : 0.0);
    }
    void update(const ov::Tensor& a, const ov::Tensor& b) {
        std::vector<double> va, vb;
        if (!supported || a.get_size() != b.get_size() || !tensor_values(a, va) || !tensor_values(b, vb)) {
            supported = false;
            return;
        }
        float_type = b.get_element_type().is_real();
        for (size_t i = 0; i < va.size(); ++i) {
            const double d = std::abs(va[i] - vb[i]);
            max_abs = std::max(max_abs, d);
            max_rel = std::max(max_rel, d / std::max(std::abs(vb[i]), 1e-6));
            max_ref = std::max(max_ref, std::abs(vb[i]));
        }
        const auto& shape = b.get_shape();
        if (shape.size() == 2 && shape[1] > 1) {
            for (size_t r = 0; r < shape[0]; ++r) {
                const auto ra = va.begin() + r * shape[1];
                const auto rb = vb.begin() + r * shape[1];
                top1_agree += std::max_element(ra, ra + shape[1]) - ra == std::max_element(rb, rb + shape[1]) - rb;
                ++top1_rows;
            }
        }
    }
    nlohmann::json to_json() const {
        if (!supported)
            return nlohmann::json{{"supported", false}};
        nlohmann::json j{{"max_abs", max_abs}};
        if (float_type) {
            j["max_rel"] = max_rel;
            j["global_rel"] = global_rel();
        }
        if (top1_rows)
            j["top1"] = static_cast<double>(top1_agree) / static_cast<double>(top1_rows);
        return j;
    }
    std::string to_string() const {
        if (!supported)
            return "n/a (unsupported output type)";
        std::ostringstream s;
        s << "max abs " << std::setprecision(4) << max_abs;
        if (float_type)
            s << ", max rel " << max_rel << ", global rel " << global_rel();
        if (top1_rows)
            s << ", top-1 agreement " << top1_agree << "/" << top1_rows;
        return s.str();
    }
};

struct AikgGraphInfo {
    size_t aikg_nodes = 0;
    size_t other_nodes = 0;
    std::vector<std::string> kernel_dirs;
    std::vector<std::string> kernel_names;
    std::map<std::string, size_t> layer_types;
};

AikgGraphInfo inspect_runtime_graph(const ov::CompiledModel& compiled) {
    AikgGraphInfo info;
    for (const auto& op : compiled.get_runtime_model()->get_ordered_ops()) {
        const auto& rt = op->get_rt_info();
        const auto layer_type = rt.at("layerType").as<std::string>();
        if (layer_type == "AiKernelGen") {
            ++info.aikg_nodes;
            info.kernel_dirs.push_back(rt.count("aikernelgen_dir") ? rt.at("aikernelgen_dir").as<std::string>()
                                                                   : std::string("?"));
            info.kernel_names.push_back(op->get_friendly_name());
        } else if (layer_type != "Input" && layer_type != "Output" && layer_type != "Const") {
            ++info.other_nodes;
        }
        if (layer_type != "Input" && layer_type != "Output" && layer_type != "Const")
            ++info.layer_types[layer_type];
    }
    return info;
}

nlohmann::json read_kernel_meta(const std::string& kernel_dir) {
    std::ifstream meta_file(kernel_dir + "/meta.json");
    if (!meta_file)
        return nlohmann::json();
    try {
        return nlohmann::json::parse(meta_file);
    } catch (const std::exception& ex) {
        slog::warn << "Cannot parse " << kernel_dir << "/meta.json: " << ex.what() << slog::endl;
        return nlohmann::json();
    }
}

void print_kernel_meta(const std::string& name, const std::string& kernel_dir, const nlohmann::json& meta) {
    if (meta.is_null()) {
        slog::info << "  " << name << " " << kernel_dir << ": meta.json not found" << slog::endl;
        return;
    }
    auto str = [&](const char* k) {
        return meta.contains(k) && !meta[k].is_null()
                   ? (meta[k].is_string() ? meta[k].get<std::string>() : meta[k].dump())
                   : std::string("n/a");
    };
    std::string standalone = "n/a (kernel built without bench)";
    const auto& lat = meta.contains("standalone_latency_ns") ? meta["standalone_latency_ns"] : nlohmann::json();
    if (lat.is_object()) {
        standalone = "p50 " + double_to_string(lat.value("p50", 0.0)) + " ns, min " +
                     double_to_string(lat.value("min", 0.0)) + " ns";
    }
    slog::info << "  " << name << " " << kernel_dir << ": source " << str("source") << ", requant " << str("requant")
               << ", info " << str("info") << ", standalone latency " << standalone << slog::endl;
}

std::string cpu_affinity_string() {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) != 0)
        return "n/a";
    std::string out;
    for (int c = 0; c < CPU_SETSIZE; ++c) {
        if (!CPU_ISSET(c, &set))
            continue;
        int e = c;
        while (e + 1 < CPU_SETSIZE && CPU_ISSET(e + 1, &set))
            ++e;
        out += (out.empty() ? "" : ",") + std::to_string(c) + (e > c ? "-" + std::to_string(e) : "");
        c = e;
    }
    return out;
#else
    return "n/a";
#endif
}

template <class T>
T compiled_property_or(const ov::CompiledModel& compiled, const ov::Property<T>& property, T fallback) {
    try {
        return compiled.get_property(property);
    } catch (const std::exception&) {
        return fallback;
    }
}

struct CompareVariant {
    std::string name;
    ov::CompiledModel compiled;
    ov::InferRequest req;
    AikgGraphInfo graph;
    double compile_ms = 0.0;
    bool timed = true;
    std::vector<double> lat_us;
};

// Compares stock OpenVINO (AIKERNELGEN_MODE=OFF) with the aikernelgen-compiled model and, with
// -aikernelgen_compare_all, with both granularities: interleaved sync latency on the same inputs/thread settings and
// output differences. Float models are compared on their own fixed-seed inputs (see README) and additionally against
// stock OpenVINO at f32 when the inference precision is not f32. Optionally writes everything to -aikernelgen_json.
void compare_aikernelgen_with_stock(ov::Core& core,
                                    const std::shared_ptr<ov::Model>& model,
                                    const std::string& device_name,
                                    const ov::AnyMap& device_config,
                                    ov::CompiledModel& aikg_compiled,
                                    double aikg_compile_ms,
                                    const std::map<std::string, ov::TensorVector>& inputs_data,
                                    double duration_ms,
                                    double main_fps) {
    const std::string sep(78, '=');
    const auto granularity =
        FLAGS_aikernelgen_granularity.empty() ? std::string("STITCHED") : to_upper(FLAGS_aikernelgen_granularity);
    const auto precision = compiled_property_or(aikg_compiled, ov::hint::inference_precision, ov::element::dynamic);
    const auto threads = compiled_property_or(aikg_compiled, ov::inference_num_threads, -1);
    const auto streams = compiled_property_or(aikg_compiled, ov::num_streams, ov::streams::Num(-1));
    const auto affinity = cpu_affinity_string();
    const auto& first_shape = aikg_compiled.input(0).get_partial_shape();
    const int64_t batch =
        first_shape.rank().is_static() && first_shape.rank().get_length() > 0 && first_shape[0].is_static()
            ? first_shape[0].get_length()
            : -1;
    nlohmann::json report{{"model", FLAGS_m},
                          {"mode", to_upper(FLAGS_aikernelgen)},
                          {"granularity", granularity},
                          {"requant", FLAGS_aikernelgen_requant},
                          {"cache_dir", FLAGS_aikernelgen_cache},
                          {"compare_all", FLAGS_aikernelgen_compare_all},
                          {"precision", precision.get_type_name()},
                          {"batch", batch},
                          {"threads", threads},
                          {"streams", streams.num},
                          {"cpu_affinity", affinity},
                          {"main_throughput_fps", main_fps}};
    nlohmann::json inputs_json = nlohmann::json::array();
    for (const auto& in : aikg_compiled.inputs())
        inputs_json.push_back({{"name", in.get_any_name()},
                               {"shape", in.get_partial_shape().to_string()},
                               {"type", in.get_element_type().get_type_name()}});
    report["inputs"] = inputs_json;
    auto write_json = [&]() {
        if (FLAGS_aikernelgen_json.empty())
            return;
        std::ofstream f(FLAGS_aikernelgen_json);
        f << report.dump(1) << std::endl;
        if (!f)
            slog::warn << "Cannot write " << FLAGS_aikernelgen_json << slog::endl;
        else
            slog::info << "aikernelgen summary written to " << FLAGS_aikernelgen_json << slog::endl;
    };

    slog::info << sep << slog::endl;
    slog::info << "aikernelgen vs stock OpenVINO (mode " << to_upper(FLAGS_aikernelgen) << ", granularity "
               << granularity << ")" << slog::endl;
    slog::info << "Precision " << precision << ", batch " << batch << ", threads " << threads << ", streams "
               << streams.num << ", CPU affinity of this process " << affinity << slog::endl;

    if (model == nullptr) {
        slog::warn << "No ov::Model available (compiled blob / -load_from_file), no comparison performed."
                   << slog::endl;
        report["error"] = "no ov::Model available";
        write_json();
        slog::info << sep << slog::endl;
        return;
    }

    std::vector<CompareVariant> variants;
    auto add_variant = [&](const std::string& name, ov::CompiledModel compiled, double compile_ms, bool timed) {
        CompareVariant
            v{name, compiled, compiled.create_infer_request(), inspect_runtime_graph(compiled), compile_ms, timed, {}};
        variants.push_back(std::move(v));
    };
    auto compile = [&](const ov::AnyMap& config, double& ms) {
        auto t0 = Time::now();
        auto compiled = core.compile_model(model, device_name, config);
        ms = get_duration_ms_till_now(t0);
        return compiled;
    };
    double ms = 0.0;
    auto stock_config = device_config;
    stock_config["AIKERNELGEN_MODE"] = std::string("OFF");
    auto stock = compile(stock_config, ms);
    add_variant("stock", stock, ms, true);
    if (FLAGS_aikernelgen_compare_all) {
        for (const std::string g : {"STITCHED", "PER_KERNEL"}) {
            if (g == granularity) {
                add_variant(g, aikg_compiled, aikg_compile_ms, true);
            } else {
                auto config = device_config;
                config["AIKERNELGEN_GRANULARITY"] = g;
                auto compiled = compile(config, ms);
                add_variant(g, compiled, ms, true);
            }
        }
    } else {
        add_variant(granularity, aikg_compiled, aikg_compile_ms, true);
    }
    const size_t num_aikg_variants = variants.size() - 1;
    const bool is_f32 = precision == ov::element::f32 || precision == ov::element::dynamic;
    const bool all_float_inputs =
        std::all_of(aikg_compiled.inputs().begin(), aikg_compiled.inputs().end(), [](const auto& in) {
            return in.get_element_type().is_real() && in.get_partial_shape().is_static();
        });
    if (!is_f32 && all_float_inputs) {
        auto config = stock_config;
        config[ov::hint::inference_precision.name()] = ov::element::f32;
        auto compiled = compile(config, ms);
        add_variant("stock_f32", compiled, ms, false);
    }
    for (size_t v = 1; v <= num_aikg_variants; ++v) {
        const auto& g = variants[v].graph;
        slog::info << "Runtime graph " << variants[v].name << ": " << g.aikg_nodes << " AiKernelGen node(s), "
                   << g.other_nodes << " other compute node(s)"
                   << (g.aikg_nodes == 0 ? " -- FELL BACK to the stock path (see the [AIKERNELGEN] warning above)" : "")
                   << slog::endl;
    }

    nlohmann::json variants_json = nlohmann::json::array();
    for (size_t v = 0; v < variants.size(); ++v) {
        const auto& g = variants[v].graph;
        nlohmann::json kernels = nlohmann::json::array();
        for (size_t k = 0; k < g.kernel_dirs.size(); ++k) {
            const auto meta = read_kernel_meta(g.kernel_dirs[k]);
            print_kernel_meta(g.kernel_names[k], g.kernel_dirs[k], meta);
            nlohmann::json kj{{"node", g.kernel_names[k]}, {"dir", g.kernel_dirs[k]}};
            for (const char* key : {"source", "requant", "validated", "info", "standalone_latency_ns", "max_abs_err"})
                if (meta.is_object() && meta.contains(key))
                    kj[key] = meta[key];
            kernels.push_back(kj);
        }
        variants_json.push_back({{"name", variants[v].name},
                                 {"aikg_nodes", g.aikg_nodes},
                                 {"other_nodes", g.other_nodes},
                                 {"fallback", v > 0 && v <= num_aikg_variants && g.aikg_nodes == 0},
                                 {"layer_types", g.layer_types},
                                 {"compile_ms", variants[v].compile_ms},
                                 {"kernels", kernels}});
    }

    // input sets: float models use their own fixed-seed uniform [-1, 1) inputs (benchmark_app's generic random fill is
    // uniform [0, 255], which saturates typical float networks); others use the benchmark inputs (+ int8 extremes)
    std::vector<std::vector<std::pair<ov::Output<const ov::Node>, ov::Tensor>>> sets;
    std::string inputs_desc;
    if (all_float_inputs) {
        constexpr size_t float_sets = 100;
        std::mt19937 gen(42);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        for (size_t i = 0; i < float_sets; ++i) {
            sets.emplace_back();
            for (const auto& in : aikg_compiled.inputs()) {
                ov::Tensor f32(ov::element::f32, in.get_shape());
                auto* p = f32.data<float>();
                for (size_t k = 0; k < f32.get_size(); ++k)
                    p[k] = dist(gen);
                ov::Tensor t(in.get_element_type(), in.get_shape());
                if (in.get_element_type() == ov::element::f32) {
                    t = f32;
                } else {
                    for (size_t k = 0; k < t.get_size(); ++k) {
                        if (in.get_element_type() == ov::element::f16)
                            t.data<ov::float16>()[k] = ov::float16(p[k]);
                        else if (in.get_element_type() == ov::element::bf16)
                            t.data<ov::bfloat16>()[k] = ov::bfloat16(p[k]);
                        else
                            throw std::runtime_error("unsupported float input type for the aikernelgen comparison");
                    }
                }
                sets.back().emplace_back(in, t);
            }
        }
        inputs_desc = std::to_string(float_sets) + " fixed-seed (42) uniform [-1, 1) float input sets";
    } else {
        size_t num_sets = 1;
        for (const auto& item : inputs_data)
            num_sets = std::max(num_sets, item.second.size());
        for (size_t i = 0; i < num_sets; ++i) {
            sets.emplace_back();
            for (const auto& item : inputs_data)
                sets.back().emplace_back(aikg_compiled.input(item.first), item.second[i % item.second.size()]);
        }
        inputs_desc = std::to_string(num_sets) + " benchmark input set(s)";
    }
    const size_t timing_sets = sets.size();
    const bool all_i8 = std::all_of(aikg_compiled.inputs().begin(), aikg_compiled.inputs().end(), [](const auto& in) {
        return in.get_element_type() == ov::element::i8 && in.get_partial_shape().is_static();
    });
    if (all_i8) {
        std::mt19937 gen(42);
        std::uniform_int_distribution<int> dist(-128, 127);
        for (size_t i = 0; i < 1002; ++i) {
            sets.emplace_back();
            for (const auto& in : aikg_compiled.inputs()) {
                ov::Tensor t(ov::element::i8, in.get_shape());
                auto* p = t.data<int8_t>();
                for (size_t k = 0; k < t.get_size(); ++k)
                    p[k] = static_cast<int8_t>(i == 0 ? -128 : (i == 1 ? 127 : dist(gen)));
                sets.back().emplace_back(in, t);
            }
        }
        inputs_desc += " + 2 extreme + 1000 random int8 inputs";
    }
    auto set_inputs = [&](size_t i) {
        for (const auto& [port, tensor] : sets[i % sets.size()])
            for (auto& v : variants)
                v.req.set_tensor(port.get_any_name(), tensor);
    };

    // output diffs: each aikernelgen variant vs stock (and vs stock_f32), PER_KERNEL vs STITCHED, stock vs stock_f32
    std::vector<std::pair<size_t, size_t>> pairs;
    const bool has_f32_ref = variants.size() > num_aikg_variants + 1;
    for (size_t v = 1; v <= num_aikg_variants; ++v) {
        pairs.emplace_back(v, 0);
        if (has_f32_ref)
            pairs.emplace_back(v, variants.size() - 1);
    }
    if (num_aikg_variants == 2)
        pairs.emplace_back(2, 1);
    if (has_f32_ref)
        pairs.emplace_back(0, variants.size() - 1);
    const size_t num_outputs = aikg_compiled.outputs().size();
    std::vector<std::vector<DiffStats>> diffs(pairs.size(), std::vector<DiffStats>(num_outputs));
    for (size_t i = 0; i < sets.size(); ++i) {
        set_inputs(i);
        for (auto& v : variants)
            v.req.infer();
        for (size_t p = 0; p < pairs.size(); ++p)
            for (size_t o = 0; o < num_outputs; ++o)
                diffs[p][o].update(variants[pairs[p].first].req.get_output_tensor(o),
                                   variants[pairs[p].second].req.get_output_tensor(o));
    }

    // interleave blocks of all timed variants (round robin) for the same total time as the main measurement
    constexpr size_t block = 100;
    const double budget_ms = std::max(duration_ms, 1000.0) * static_cast<double>(num_aikg_variants);
    auto t_start = Time::now();
    size_t iter = 0;
    while (get_duration_ms_till_now(t_start) < budget_ms) {
        set_inputs((iter / block) % timing_sets);
        for (auto& v : variants) {
            if (!v.timed)
                continue;
            for (size_t k = 0; k < block; ++k) {
                const auto t0 = std::chrono::steady_clock::now();
                v.req.infer();
                v.lat_us.push_back(
                    std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            }
        }
        iter += block;
    }
    const auto stock_stats = get_latency_stats(variants[0].lat_us);
    slog::info << "Latency (" << iter / block << " interleaved rounds of " << block
               << " sync infers per variant):" << slog::endl;
    for (size_t v = 0; v < variants.size(); ++v) {
        if (!variants[v].timed)
            continue;
        const auto s = get_latency_stats(variants[v].lat_us);
        const double speedup = s.median_us > 0 ? stock_stats.median_us / s.median_us : 0.0;
        std::ostringstream line;
        line << "  " << std::left << std::setw(11) << variants[v].name << " median " << std::right << std::setw(8)
             << double_to_string(s.median_us) << " us, min " << std::setw(8) << double_to_string(s.min_us)
             << " us, avg " << std::setw(8) << double_to_string(s.avg_us) << " us, p99 " << std::setw(8)
             << double_to_string(s.p99_us) << " us, speedup vs stock (median) " << double_to_string(speedup) << "x";
        slog::info << line.str() << slog::endl;
        variants_json[v]["latency_us"] = {{"median", s.median_us},
                                          {"min", s.min_us},
                                          {"avg", s.avg_us},
                                          {"p99", s.p99_us},
                                          {"count", s.count}};
        variants_json[v]["speedup_vs_stock_median"] = speedup;
    }
    slog::info << "Output differences over " << inputs_desc << ":" << slog::endl;
    nlohmann::json diffs_json = nlohmann::json::array();
    for (size_t p = 0; p < pairs.size(); ++p) {
        for (size_t o = 0; o < num_outputs; ++o) {
            const auto out_name = aikg_compiled.output(o).get_names().empty() ? "output" + std::to_string(o)
                                                                              : aikg_compiled.output(o).get_any_name();
            slog::info << "  " << variants[pairs[p].first].name << " vs " << variants[pairs[p].second].name << " ["
                       << out_name << "]: " << diffs[p][o].to_string() << slog::endl;
            auto j = diffs[p][o].to_json();
            j["a"] = variants[pairs[p].first].name;
            j["b"] = variants[pairs[p].second].name;
            j["output"] = out_name;
            diffs_json.push_back(j);
        }
    }
    report["variants"] = variants_json;
    report["diffs"] = diffs_json;
    report["diff_inputs"] = inputs_desc;
    report["interleaved_rounds"] = iter / block;
    report["block"] = block;
    write_json();
    slog::info << sep << slog::endl;
}
}  // namespace

/**
 * @brief The entry point of the benchmark application
 */
int main(int argc, char* argv[]) {
    std::shared_ptr<StatisticsReport> statistics;
    try {
        ov::CompiledModel compiledModel;

        // ----------------- 1. Parsing and validating input arguments
        // -------------------------------------------------
        next_step();

        if (!parse_and_check_command_line(argc, argv)) {
            return 0;
        }

        bool isNetworkCompiled = fileExt(FLAGS_m) == "blob";
        if (isNetworkCompiled) {
            slog::info << "Model is compiled" << slog::endl;
        }

        std::vector<gflags::CommandLineFlagInfo> flags;
        StatisticsReport::Parameters command_line_arguments;
        gflags::GetAllFlags(&flags);
        for (auto& flag : flags) {
            if (!flag.is_default) {
                command_line_arguments.emplace_back(flag.name, flag.name, flag.current_value);
            }
        }
        if (!FLAGS_report_type.empty()) {
            statistics = FLAGS_json_stats ? std::make_shared<StatisticsReportJSON>(
                                                StatisticsReport::Config{FLAGS_report_type, FLAGS_report_folder})
                                          : std::make_shared<StatisticsReport>(
                                                StatisticsReport::Config{FLAGS_report_type, FLAGS_report_folder});

            statistics->add_parameters(StatisticsReport::Category::COMMAND_LINE_PARAMETERS, command_line_arguments);
        }
        auto isFlagSetInCommandLine = [&command_line_arguments](const std::string& name) {
            return (std::find_if(command_line_arguments.begin(),
                                 command_line_arguments.end(),
                                 [name](const StatisticsVariant& p) {
                                     return p.json_name == name;
                                 }) != command_line_arguments.end());
        };

        std::string device_name = FLAGS_d;

        // Parse devices
        auto devices = parse_devices(device_name);

        // Parse nstreams per device
        std::map<std::string, std::string> device_nstreams = parse_value_per_device(devices, FLAGS_nstreams);
        std::map<std::string, std::string> device_infer_precision =
            parse_value_per_device(devices, FLAGS_infer_precision);

        // Load device config file if specified
        std::map<std::string, ov::AnyMap> config;
        if (!FLAGS_load_config.empty()) {
            load_config(FLAGS_load_config, config);
        }

        /** This vector stores paths to the processed images with input names**/
        auto inputFiles = parse_input_arguments(gflags::GetArgvs());

        // ----------------- 2. Loading the OpenVINO Runtime
        // -----------------------------------------------------------
        next_step();

        ov::Core core;

        if (!FLAGS_extensions.empty()) {
            // Extensions are loaded as a shared library
            core.add_extension(FLAGS_extensions);
            slog::info << "Extensions are loaded: " << FLAGS_extensions << slog::endl;
        }

        OPENVINO_SUPPRESS_DEPRECATED_START
        // Load clDNN Extensions
        if ((FLAGS_d.find("GPU") != std::string::npos) && !FLAGS_c.empty()) {
            // Override config if command line parameter is specified
            if (!config.count("GPU"))
                config["GPU"] = {};
            config["GPU"]["CONFIG_FILE"] = FLAGS_c;
        }
        if (config.count("GPU") && config.at("GPU").count("CONFIG_FILE")) {
            auto ext = config.at("GPU").at("CONFIG_FILE").as<std::string>();
            core.set_property("GPU", {{"CONFIG_FILE", ext}});
            slog::info << "GPU extensions are loaded: " << ext << slog::endl;
        }
        OPENVINO_SUPPRESS_DEPRECATED_END

        slog::info << "OpenVINO:" << slog::endl;
        slog::info << ov::get_openvino_version() << slog::endl;
        slog::info << "Device info:" << slog::endl;
        slog::info << core.get_versions(device_name) << slog::endl;

        // ----------------- 3. Setting device configuration
        // -----------------------------------------------------------
        next_step();

        auto getDeviceTypeFromName = [](std::string device) -> std::string {
            return device.substr(0, device.find_first_of(".("));
        };

        // Set default values from dumped config
        std::set<std::string> default_devices;
        for (auto& device : devices) {
            auto default_config = config.find(getDeviceTypeFromName(device));
            if (default_config != config.end()) {
                if (!config.count(device)) {
                    config[device] = default_config->second;
                    default_devices.emplace(default_config->first);
                }
            }
        }
        for (auto& device : default_devices) {
            config.erase(device);
        }

        bool perf_counts = false;
        // check if using the virtual device
        auto is_virtual = is_virtual_device_found(devices);
        auto hardware_devices = devices;
        // Remove the hardware devices if AUTO/MULTI/HETERO appears in the devices list.
        if (is_virtual) {
            devices.clear();
            // Parse out the current virtual device as the target device.
            std::string virtual_device = split(device_name, ':').at(0);
            auto iter_virtual = std::find(hardware_devices.begin(), hardware_devices.end(), virtual_device);
            hardware_devices.erase(iter_virtual);
            devices.push_back(virtual_device);
            parse_value_for_virtual_device(virtual_device, device_nstreams);
            parse_value_for_virtual_device(virtual_device, device_infer_precision);
        }

        // Update config per device according to command line parameters
        for (auto& device : devices) {
            auto& device_config = config[device];
            handle_performance_hint(device, core, device_config);

            if (FLAGS_nireq != 0)
                device_config[ov::hint::num_requests.name()] = unsigned(FLAGS_nireq);

            // Set performance counter
            if (isFlagSetInCommandLine("pc")) {
                // set to user defined value
                device_config[ov::enable_profiling.name()] = FLAGS_pc;
            } else if (device_config.count(ov::enable_profiling.name()) &&
                       (device_config.at(ov::enable_profiling.name()).as<bool>())) {
                slog::warn << "Performance counters for " << device
                           << " device is turned on. To print results use -pc option." << slog::endl;
            } else if (FLAGS_report_type == detailedCntReport || FLAGS_report_type == averageCntReport ||
                       FLAGS_report_type == sortDetailedCntReport) {
                slog::warn << "Turn on performance counters for " << device << " device since report type is "
                           << FLAGS_report_type << "." << slog::endl;
                device_config[ov::enable_profiling.name()] = true;
            } else if (!FLAGS_exec_graph_path.empty()) {
                slog::warn << "Turn on performance counters for " << device << " device due to execution graph dumping."
                           << slog::endl;
                device_config[ov::enable_profiling.name()] = true;
            } else if (!FLAGS_pcsort.empty()) {
                slog::warn << "Turn on sorted performance counters for " << device << " device since pcsort value is "
                           << FLAGS_pcsort << "." << slog::endl;
                device_config[ov::enable_profiling.name()] = true;
            } else {
                // set to default value
                device_config[ov::enable_profiling.name()] = FLAGS_pc;
            }
            perf_counts = (device_config.at(ov::enable_profiling.name()).as<bool>()) ? true : perf_counts;

            auto supported_properties = core.get_property(device, ov::supported_properties);

            auto supported = [&](const std::string& key) {
                return std::find(std::begin(supported_properties), std::end(supported_properties), key) !=
                       std::end(supported_properties);
            };
            OPENVINO_SUPPRESS_DEPRECATED_START
            // the rest are individual per-device settings (overriding the values set with perf modes)
            auto set_throughput_streams = [&]() {
                std::string key = ov::num_streams.name();
                auto it_device_nstreams = device_nstreams.find(device);
                if (it_device_nstreams != device_nstreams.end()) {
                    // set to user defined value
                    if (supported(ov::num_streams.name())) {
                        // Use OpenVINO API key for streams
                        device_config[key] = it_device_nstreams->second;
                    } else if (is_virtual_device(device)) {
                        update_device_config_for_virtual_device(it_device_nstreams->second,
                                                                device_config,
                                                                ov::num_streams);
                    } else {
                        throw std::logic_error("Device " + device + " doesn't support config key '" + key + "' " +
                                               "and '" + ov::num_streams.name() + "'!" +
                                               "Please specify -nstreams for correct devices in format  "
                                               "<dev1>:<nstreams1>,<dev2>:<nstreams2>" +
                                               " or via configuration file.");
                    }
                } else if (FLAGS_api == "none" && !device_config.count(key) && (FLAGS_api == "async")) {
                    slog::warn << "-nstreams default value is determined automatically for " << device
                               << " device. "
                                  "Although the automatic selection usually provides a "
                                  "reasonable performance, "
                                  "but it still may be non-optimal for some cases, for more "
                                  "information look at README."
                               << slog::endl;

                    if (supported(ov::num_streams.name())) {
                        // Use OpenVINO API key for streams
                        device_config[key] = ov::streams::AUTO;
                    } else if (is_virtual_device(device)) {
                        // Set nstreams to default value auto if no nstreams specified from cmd line.
                        for (auto& hwdevice : hardware_devices) {
                            ov::Any value = ov::streams::AUTO;
                            setDeviceProperty(core,
                                              hwdevice,
                                              device_config,
                                              ov::num_streams(ov::streams::AUTO),
                                              std::make_pair(key, value.as<std::string>()));
                        }
                    }
                }
                auto it_streams = device_config.find(ov::num_streams.name());
                if (it_streams != device_config.end())
                    device_nstreams[device] = it_streams->second.as<std::string>();
            };
            OPENVINO_SUPPRESS_DEPRECATED_END

            auto set_infer_precision = [&] {
                auto it_device_infer_precision = device_infer_precision.find(device);
                if (it_device_infer_precision != device_infer_precision.end()) {
                    // set to user defined value
                    if (supported(ov::hint::inference_precision.name())) {
                        device_config.emplace(ov::hint::inference_precision(it_device_infer_precision->second));
                    } else if (is_virtual_device(device)) {
                        update_device_config_for_virtual_device(it_device_infer_precision->second,
                                                                device_config,
                                                                ov::hint::inference_precision);
                    } else {
                        throw std::logic_error("Device " + device + " doesn't support config key '" +
                                               ov::hint::inference_precision.name() + "'! " +
                                               "Please specify -infer_precision for correct devices in format  "
                                               "<dev1>:<infer_precision1>,<dev2>:<infer_precision2>" +
                                               " or via configuration file.");
                    }
                }
            };

            auto set_nthreads_pin = [&](const std::string& str) {
                auto property_name =
                    str == "nthreads" ? ov::inference_num_threads.name() : ov::hint::enable_cpu_pinning.name();
                auto property = str == "nthreads" ? ov::inference_num_threads(int(FLAGS_nthreads))
                                                  : ov::hint::enable_cpu_pinning(FLAGS_pin);
                if (supported(property_name) || device_name == "AUTO") {
                    // create nthreads/pin primary property for HW device or AUTO if -d is AUTO directly.
                    device_config[property.first] = property.second;
                } else if (is_virtual) {
                    // Create secondary property of -nthreads/-pin only for CPU if CPU device appears in the devices
                    // list specified by -d.
                    for (auto& device : hardware_devices) {
                        if (device == "CPU")
                            setDeviceProperty(core, device, device_config, property);
                    }
                }
            };
            if (isFlagSetInCommandLine("nthreads"))
                set_nthreads_pin("nthreads");

            if (isFlagSetInCommandLine("pin"))
                set_nthreads_pin("pin");

            set_throughput_streams();
            set_infer_precision();

            if (is_virtual_device(device)) {
                device_nstreams.erase(device);
            }
        }
        auto result = std::find_if(config.begin(), config.end(), [&](const std::pair<std::string, ov::AnyMap>& item) {
            return device_name.find(item.first) == 0;
        });
        ov::AnyMap device_config = {};
        if (result != config.end())
            device_config = result->second;
        if (device_name == "CPU")
            set_aikernelgen_config(device_config);
        else if (aikernelgen_enabled())
            slog::warn << "-aikernelgen is only supported for -d CPU, ignored" << slog::endl;
        size_t batchSize = FLAGS_b;
        ov::element::Type type = ov::element::dynamic;
        std::string topology_name = "";
        std::vector<benchmark_app::InputsInfo> app_inputs_info;
        std::string output_name;

        // Takes priority over config from file
        if (!FLAGS_cache_dir.empty()) {
            core.set_property(ov::cache_dir(FLAGS_cache_dir));
        }

        // If set batch size, disable the auto batching
        if (FLAGS_b > 0) {
            slog::warn << "Batch size is set. Auto batching will be disabled" << slog::endl;
            device_config.insert(ov::hint::allow_auto_batching(false));
        }

        bool isDynamicNetwork = false;
        auto areNetworkInputsDynamic = [](const benchmark_app::InputsInfo& input_info) {
            return std::any_of(input_info.begin(), input_info.end(), [](const auto& info) {
                return info.second.partialShape.is_dynamic();
            });
        };

        // When -niter 0 is explicitly passed, compile the model and exit without running inference.
        // This is useful for validating compilation of models with dynamic shapes that would otherwise
        // require -shape, -data_shape, or -i to be specified.
        const bool compile_only = isFlagSetInCommandLine("niter") && FLAGS_niter == 0;

        std::shared_ptr<ov::Model> aikgModel;
        double aikgCompileMs = 0.0;
        if (FLAGS_load_from_file && !isNetworkCompiled) {
            if (!FLAGS_mean_values.empty() || !FLAGS_scale_values.empty()) {
                throw std::runtime_error("--mean_values and --scale_values aren't supported with --load_from_file. "
                                         "The values can be set via model_optimizer while generating xml");
            }
            next_step();
            slog::info << "Skipping the step for loading model from file" << slog::endl;
            next_step();
            slog::info << "Skipping the step for loading model from file" << slog::endl;
            next_step();
            slog::info << "Skipping the step for loading model from file" << slog::endl;
            auto compile_model_mem_start = get_peak_memory_usage();
            auto startTime = Time::now();
            compiledModel = core.compile_model(FLAGS_m, device_name, device_config);
            auto duration_ms = get_duration_ms_till_now(startTime);
            auto compile_model_mem_end = get_peak_memory_usage();
            slog::info << "Compile model took " << double_to_string(duration_ms) << " ms" << slog::endl;

            slog::info << "Start of compilation memory usage: Peak " << compile_model_mem_start << " KB" << slog::endl;
            slog::info << "End of compilation memory usage: Peak " << compile_model_mem_end << " KB" << slog::endl;
            slog::info << "Compile model ram used " << compile_model_mem_end - compile_model_mem_start << " KB"
                       << slog::endl;

            slog::info << "Original model I/O parameters:" << slog::endl;
            printInputAndOutputsInfoShort(compiledModel);

            if (statistics)
                statistics->add_parameters(
                    StatisticsReport::Category::EXECUTION_RESULTS,
                    {StatisticsVariant("compile model time (ms)", "load_model_time", duration_ms)});

            convert_io_names_in_map(inputFiles, compiledModel.inputs());
            app_inputs_info = get_inputs_info(FLAGS_shape,
                                              FLAGS_layout,
                                              batchSize,
                                              FLAGS_data_shape,
                                              inputFiles,
                                              FLAGS_scale_values,
                                              FLAGS_mean_values,
                                              compiledModel.inputs(),
                                              compile_only);
            if (batchSize == 0) {
                batchSize = 1;
            }

        } else if (!isNetworkCompiled) {
            // ----------------- 4. Reading the Intermediate Representation network
            // ----------------------------------------
            next_step();

            slog::info << "Loading model files" << slog::endl;

            auto startTime = Time::now();
            auto model = core.read_model(FLAGS_m);
            auto duration_ms = get_duration_ms_till_now(startTime);
            slog::info << "Read model took " << double_to_string(duration_ms) << " ms" << slog::endl;
            slog::info << "Original model I/O parameters:" << slog::endl;
            printInputAndOutputsInfoShort(*model);

            if (statistics)
                statistics->add_parameters(StatisticsReport::Category::EXECUTION_RESULTS,
                                           {StatisticsVariant("read model time (ms)", "read_model_time", duration_ms)});

            const auto& inputInfo = std::const_pointer_cast<const ov::Model>(model)->inputs();
            if (inputInfo.empty()) {
                throw std::logic_error("No inputs info is provided");
            }

            // ----------------- 5. Resizing network to match image sizes and given
            // batch ----------------------------------
            for (auto& item : model->inputs()) {
                if (item.get_tensor().get_names().empty()) {
                    item.get_tensor_ptr()->set_names(
                        std::unordered_set<std::string>{item.get_node_shared_ptr()->get_name()});
                }
            }
            next_step();
            convert_io_names_in_map(inputFiles, std::const_pointer_cast<const ov::Model>(model)->inputs());
            // Parse input shapes if specified
            bool reshape = false;
            app_inputs_info = get_inputs_info(FLAGS_shape,
                                              FLAGS_layout,
                                              FLAGS_b,
                                              FLAGS_data_shape,
                                              inputFiles,
                                              FLAGS_scale_values,
                                              FLAGS_mean_values,
                                              inputInfo,
                                              reshape,
                                              compile_only);
            if (reshape) {
                benchmark_app::PartialShapes shapes = {};
                for (auto& item : app_inputs_info[0])
                    shapes[item.first] = item.second.partialShape;
                slog::info << "Reshaping model: " << get_shapes_string(shapes) << slog::endl;
                startTime = Time::now();
                model->reshape(shapes);
                duration_ms = get_duration_ms_till_now(startTime);
                slog::info << "Reshape model took " << double_to_string(duration_ms) << " ms" << slog::endl;
                if (statistics)
                    statistics->add_parameters(
                        StatisticsReport::Category::EXECUTION_RESULTS,
                        {StatisticsVariant("reshape model time (ms)", "reshape_model_time", duration_ms)});
            }

            // ----------------- 6. Configuring inputs and outputs
            // ----------------------------------------------------------------------
            next_step();
            auto preproc = ov::preprocess::PrePostProcessor(model);

            std::map<std::string, std::string> user_precisions_map;
            if (!FLAGS_iop.empty()) {
                user_precisions_map = parseArgMap(FLAGS_iop);
                convert_io_names_in_map(user_precisions_map,
                                        std::const_pointer_cast<const ov::Model>(model)->inputs(),
                                        std::const_pointer_cast<const ov::Model>(model)->outputs());
            }

            const auto input_precision = FLAGS_ip.empty() ? ov::element::dynamic : getPrecision2(FLAGS_ip);
            const auto output_precision = FLAGS_op.empty() ? ov::element::dynamic : getPrecision2(FLAGS_op);

            const auto& inputs = model->inputs();
            for (size_t i = 0; i < inputs.size(); i++) {
                const auto& item = inputs[i];
                auto iop_precision = ov::element::dynamic;
                auto type_to_set = ov::element::dynamic;
                std::string name;
                try {
                    // Some tensors might have no names, get_any_name will throw exception in that case.
                    // -iop option will not work for those tensors.
                    name = item.get_any_name();
                } catch (...) {
                }
                const auto& prc = user_precisions_map.find(name);
                if (prc != user_precisions_map.end()) {
                    iop_precision = getPrecision2(prc->second);
                }

                if (iop_precision != ov::element::dynamic) {
                    type_to_set = iop_precision;
                } else if (input_precision != ov::element::dynamic) {
                    type_to_set = input_precision;
                } else if (!name.empty() && app_inputs_info[0].at(name).is_image()) {
                    // image input, set U8
                    type_to_set = ov::element::u8;
                }

                auto& in = preproc.input(item.get_any_name());
                if (type_to_set != ov::element::dynamic) {
                    in.tensor().set_element_type(type_to_set);

                    if (!name.empty()) {
                        for (auto& info : app_inputs_info) {
                            info.at(name).type = type_to_set;
                        }
                    }
                }
                // Explicitly set inputs layout.
                if (!name.empty() && !app_inputs_info[0].at(name).layout.empty()) {
                    in.model().set_layout(app_inputs_info[0].at(name).layout);
                }
            }

            fuse_mean_scale(preproc, app_inputs_info.at(0));

            const auto& outs = model->outputs();
            for (size_t i = 0; i < outs.size(); i++) {
                const auto& item = outs[i];
                auto iop_precision = ov::element::dynamic;
                std::string name;
                try {
                    // Some tensors might have no names, get_any_name will throw exception in that case.
                    // -iop option will not work for those tensors.
                    name = item.get_any_name();
                } catch (...) {
                }
                const auto& prc = user_precisions_map.find(name);
                if (prc != user_precisions_map.end()) {
                    iop_precision = getPrecision2(prc->second);
                }

                if (iop_precision != ov::element::dynamic) {
                    preproc.output(i).tensor().set_element_type(iop_precision);
                } else if (output_precision != ov::element::dynamic) {
                    preproc.output(i).tensor().set_element_type(output_precision);
                }
            }

            model = preproc.build();

            // Check if network has dynamic shapes
            isDynamicNetwork = areNetworkInputsDynamic(app_inputs_info.at(0));

            topology_name = model->get_friendly_name();

            // In compile_only mode dataShape is left empty (no inference will run), so
            // get_batch_size() would crash. batchSize is only needed for steps 8-10 anyway.
            if (!compile_only) {
                batchSize = get_batch_size(app_inputs_info.at(0));
                warn_if_no_batch(app_inputs_info.at(0));
                slog::info << "Model batch size: " << batchSize << slog::endl;
            }

            printInputAndOutputsInfoShort(*model);
            // ----------------- 7. Loading the model to the device
            // --------------------------------------------------------
            next_step();
            auto compile_model_mem_start = get_peak_memory_usage();
            startTime = Time::now();
            aikgModel = model;
            compiledModel = core.compile_model(model, device_name, device_config);
            duration_ms = get_duration_ms_till_now(startTime);
            aikgCompileMs = duration_ms;
            auto compile_model_mem_end = get_peak_memory_usage();
            slog::info << "Compile model took " << double_to_string(duration_ms) << " ms" << slog::endl;

            slog::info << "Start of compilation memory usage: Peak " << compile_model_mem_start << " KB" << slog::endl;
            slog::info << "End of compilation memory usage: Peak " << compile_model_mem_end << " KB" << slog::endl;
            slog::info << "Compile model ram used " << compile_model_mem_end - compile_model_mem_start << " KB"
                       << slog::endl;

            if (statistics)
                statistics->add_parameters(
                    StatisticsReport::Category::EXECUTION_RESULTS,
                    {StatisticsVariant("compile model time (ms)", "load_model_time", duration_ms)});
        } else {
            if (!FLAGS_mean_values.empty() || !FLAGS_scale_values.empty()) {
                throw std::runtime_error("--mean_values and --scale_values aren't supported for compiled model. "
                                         "The values can be set via model_optimizer while generating xml");
            }
            next_step();
            slog::info << "Skipping the step for compiled model" << slog::endl;
            next_step();
            slog::info << "Skipping the step for compiled model" << slog::endl;
            next_step();
            slog::info << "Skipping the step for compiled model" << slog::endl;
            // ----------------- 7. Loading the model to the device
            // --------------------------------------------------------
            next_step();
            auto import_model_mem_start = get_peak_memory_usage();
            auto startTime = Time::now();

            std::ifstream modelStream(FLAGS_m, std::ios_base::binary | std::ios_base::in);
            if (!modelStream.is_open()) {
                throw std::runtime_error("Cannot open model file " + FLAGS_m);
            }

            compiledModel = core.import_model(modelStream, device_name, device_config);
            modelStream.close();

            auto duration_ms = get_duration_ms_till_now(startTime);
            auto import_model_mem_end = get_peak_memory_usage();
            slog::info << "Import model took " << double_to_string(duration_ms) << " ms" << slog::endl;

            slog::info << "Start of import memory usage: Peak " << import_model_mem_start << " KB" << slog::endl;
            slog::info << "End of import memory usage: Peak " << import_model_mem_end << " KB" << slog::endl;
            slog::info << "Import model ram used " << import_model_mem_end - import_model_mem_start << " KB"
                       << slog::endl;

            slog::info << "Original model I/O paramteters:" << slog::endl;
            printInputAndOutputsInfoShort(compiledModel);

            if (statistics)
                statistics->add_parameters(
                    StatisticsReport::Category::EXECUTION_RESULTS,
                    {StatisticsVariant("import model time (ms)", "import_model_time", duration_ms)});

            convert_io_names_in_map(inputFiles, compiledModel.inputs());
            app_inputs_info = get_inputs_info(FLAGS_shape,
                                              FLAGS_layout,
                                              FLAGS_b,
                                              FLAGS_data_shape,
                                              inputFiles,
                                              FLAGS_scale_values,
                                              FLAGS_mean_values,
                                              compiledModel.inputs(),
                                              compile_only);
            isDynamicNetwork = areNetworkInputsDynamic(app_inputs_info.at(0));

            // In compile_only mode dataShape is left empty (no inference will run), so
            // get_batch_size() would crash. batchSize is only needed for steps 8-10 anyway.
            if (!compile_only) {
                batchSize = get_batch_size(app_inputs_info.at(0));
                warn_if_no_batch(app_inputs_info.at(0));
                slog::info << "Model batch size: " << batchSize << slog::endl;
            }

            if (batchSize == 0) {
                batchSize = 1;
            }
        }

        if (compile_only) {
            slog::info << "Model compiled successfully. Skipping inference due to -niter 0." << slog::endl;
            next_step("skipped");  // 8 - Querying optimal runtime parameters
            next_step("skipped");  // 9 - Creating infer requests and preparing input tensors
            next_step("skipped");  // 10 - Measuring performance
            // ----------------- 11. Dumping statistics report
            // -------------------------------------------------------------
            next_step();
            if (!FLAGS_dump_config.empty()) {
                dump_config(FLAGS_dump_config, config);
                slog::info << "OpenVINO Runtime configuration settings were dumped to " << FLAGS_dump_config
                           << slog::endl;
            }
            if (statistics)
                statistics->dump();
            return 0;
        }

        bool allow_inference_only_or_sync = can_measure_as_static(app_inputs_info);

        if (!allow_inference_only_or_sync && FLAGS_api == "sync") {
            throw std::logic_error("Benchmarking of the model with dynamic shapes is available for async API only. "
                                   "Please use -api async -hint latency -nireq 1 to emulate sync behavior");
        }

        // Defining of benchmark mode
        // for static models inference only mode is used as default one
        bool inferenceOnly = FLAGS_inference_only;
        if (isDynamicNetwork) {
            if (isFlagSetInCommandLine("inference_only") && inferenceOnly && !allow_inference_only_or_sync) {
                throw std::logic_error(
                    "Dynamic models with different input data shapes must be benchmarked only in full mode.");
            }
            inferenceOnly = isFlagSetInCommandLine("inference_only") && inferenceOnly && app_inputs_info.size() == 1;
        }

        // ----------------- 8. Querying optimal runtime parameters
        // -----------------------------------------------------
        next_step();

        // output of the actual settings that the device selected
        auto supported_properties = compiledModel.get_property(ov::supported_properties);
        slog::info << "Model:" << slog::endl;
        for (const auto& cfg : supported_properties) {
            if (cfg == ov::supported_properties)
                continue;
            auto prop = compiledModel.get_property(cfg);
            if (cfg == ov::device::properties) {
                auto devices_properties = prop.as<ov::AnyMap>();
                for (auto& item : devices_properties) {
                    slog::info << "  " << item.first << ": " << slog::endl;
                    for (auto& item2 : item.second.as<ov::AnyMap>()) {
                        slog::info << "    " << item2.first << ": " << item2.second.as<std::string>() << slog::endl;
                    }
                }
            } else {
                slog::info << "  " << cfg << ": " << prop.as<std::string>() << slog::endl;
            }
        }

        // Update number of streams
        for (auto&& ds : device_nstreams) {
            try {
                const std::string key = getDeviceTypeFromName(ds.first) + "_THROUGHPUT_STREAMS";
                device_nstreams[ds.first] = compiledModel.get_property(key).as<std::string>();
            } catch (const ov::Exception&) {
                device_nstreams[ds.first] = compiledModel.get_property(ov::num_streams.name()).as<std::string>();
            }
        }

        // Number of requests
        uint64_t nireq = FLAGS_nireq;
        if (nireq == 0) {
            if (FLAGS_api == "sync") {
                nireq = 1;
            } else {
                try {
                    nireq = compiledModel.get_property(ov::optimal_number_of_infer_requests);
                } catch (const std::exception& ex) {
                    OPENVINO_THROW("Every device used with the benchmark_app should support " +
                                   std::string(ov::optimal_number_of_infer_requests.name()) +
                                   " Failed to query the metric for the " + device_name + " with error: " + ex.what());
                }
            }
        }

        // Iteration limit
        uint64_t niter = FLAGS_niter;
        size_t shape_groups_num = app_inputs_info.size();
        if ((niter > 0) && (FLAGS_api == "async")) {
            if (shape_groups_num > nireq) {
                niter = ((niter + shape_groups_num - 1) / shape_groups_num) * shape_groups_num;
                if (FLAGS_niter != niter) {
                    slog::warn << "Number of iterations was aligned by data shape groups number from " << FLAGS_niter
                               << " to " << niter << " using number of possible input shapes " << shape_groups_num
                               << slog::endl;
                }
            } else {
                niter = ((niter + nireq - 1) / nireq) * nireq;
                if (FLAGS_niter != niter) {
                    slog::warn << "Number of iterations was aligned by request number from " << FLAGS_niter << " to "
                               << niter << " using number of requests " << nireq << slog::endl;
                }
            }
        }

        // Time limit
        uint64_t duration_seconds = 0;
        if (FLAGS_t != 0) {
            // time limit
            duration_seconds = FLAGS_t;
        } else if (FLAGS_niter == 0) {
            // default time limit
            duration_seconds = device_default_device_duration_in_seconds(device_name);
        }
        uint64_t duration_nanoseconds = get_duration_in_nanoseconds(duration_seconds);

        if (statistics) {
            statistics->add_parameters(
                StatisticsReport::Category::RUNTIME_CONFIG,
                StatisticsReport::Parameters(
                    {StatisticsVariant("benchmark mode", "benchmark_mode", inferenceOnly ? "inference only" : "full"),
                     StatisticsVariant("topology", "topology", topology_name),
                     StatisticsVariant("target device", "target_device", device_name),
                     StatisticsVariant("API", "api", FLAGS_api),
                     StatisticsVariant("precision", "precision", type.get_type_name()),
                     StatisticsVariant("batch size", "batch_size", batchSize),
                     StatisticsVariant("number of iterations", "iterations_num", niter),
                     StatisticsVariant("number of parallel infer requests", "nireq", nireq),
                     StatisticsVariant("duration (ms)", "duration", get_duration_in_milliseconds(duration_seconds))}));
            for (auto& nstreams : device_nstreams) {
                std::stringstream ss;
                ss << "number of " << nstreams.first << " streams";

                std::string dev_name = nstreams.first;
                std::transform(dev_name.begin(), dev_name.end(), dev_name.begin(), [](unsigned char c) {
                    return c == ' ' ? '_' : std::tolower(c);
                });

                statistics->add_parameters(StatisticsReport::Category::RUNTIME_CONFIG,
                                           {StatisticsVariant(ss.str(), dev_name + "_streams_num", nstreams.second)});
            }
        }

        // ----------------- 9. Creating infer requests and filling input blobs
        // ----------------------------------------
        next_step();

        InferRequestsQueue inferRequestsQueue(compiledModel, nireq, app_inputs_info.size(), FLAGS_pcseq);

        bool inputHasName = false;
        if (inputFiles.size() > 0) {
            inputHasName = inputFiles.begin()->first != "";
        }
        bool newInputType = isDynamicNetwork || inputHasName;
        // create vector to store remote input blobs buffer
        std::vector<::gpu::BufferType> clInputsBuffer;
        bool useGpuMem = false;
        bool useNpuMem = false;

        std::map<std::string, ov::TensorVector> inputsData;
        if (isFlagSetInCommandLine("use_device_mem")) {
            if (device_name.find("GPU") == 0) {
                inputsData = ::gpu::get_remote_input_tensors(inputFiles,
                                                             app_inputs_info,
                                                             compiledModel,
                                                             clInputsBuffer,
                                                             inferRequestsQueue.requests.size());
                useGpuMem = true;
            } else if (device_name.find("CPU") == 0) {
                if (newInputType) {
                    inputsData = get_tensors(inputFiles, app_inputs_info);
                } else {
                    inputsData = get_tensors_static_case(
                        inputFiles.empty() ? std::vector<std::string>{} : inputFiles.begin()->second,
                        batchSize,
                        app_inputs_info[0],
                        nireq);
                }
            } else if (device_name.find("NPU") == 0) {
                inputsData = ::npu::get_remote_input_tensors(inputFiles,
                                                             app_inputs_info,
                                                             compiledModel,
                                                             inferRequestsQueue.requests.size());
                useNpuMem = true;
            } else {
                OPENVINO_THROW("Requested device doesn't support `use_device_mem` option.");
            }
        } else {
            if (newInputType) {
                inputsData = get_tensors(inputFiles, app_inputs_info);
            } else {
                inputsData = get_tensors_static_case(
                    inputFiles.empty() ? std::vector<std::string>{} : inputFiles.begin()->second,
                    batchSize,
                    app_inputs_info[0],
                    nireq);
            }
        }
        // ----------------- 10. Measuring performance
        // ------------------------------------------------------------------
        size_t iteration = 0;

        std::stringstream ss;
        ss << "Start inference " << FLAGS_api << "hronously";
        if (FLAGS_api == "async") {
            if (!ss.str().empty()) {
                ss << ", ";
            }
            ss << nireq << " inference requests";
            std::stringstream device_ss;
            for (auto& nstreams : device_nstreams) {
                if (!device_ss.str().empty()) {
                    device_ss << ", ";
                }
                device_ss << nstreams.second << " streams for " << nstreams.first;
            }
            if (!device_ss.str().empty()) {
                ss << " using " << device_ss.str();
            }
        }
        ss << ", limits: ";
        if (duration_seconds > 0) {
            ss << get_duration_in_milliseconds(duration_seconds) << " ms duration";
        }
        if (niter != 0) {
            if (duration_seconds > 0) {
                ss << ", ";
            }
            ss << niter << " iterations";
        }

        next_step(ss.str());

        if (inferenceOnly) {
            slog::info << "Benchmarking in inference only mode (inputs filling are not included in measurement loop)."
                       << slog::endl;
        } else {
            slog::info << "Benchmarking in full mode (inputs filling are included in measurement loop)." << slog::endl;
        }

        // copy prepared data straight into inferRequest->getTensor()
        // for inference only mode
        if (inferenceOnly) {
            if (nireq < inputsData.begin()->second.size())
                slog::warn << "Only " << nireq << " test configs will be used." << slog::endl;
            size_t i = 0;
            for (auto& inferRequest : inferRequestsQueue.requests) {
                auto inputs = app_inputs_info[i % app_inputs_info.size()];
                for (auto& item : inputs) {
                    auto inputName = item.first;
                    const auto& inputTensor = inputsData.at(inputName)[i % inputsData.at(inputName).size()];
                    // for remote blobs setTensor is used, they are already allocated on the device
                    if (useGpuMem) {
                        inferRequest->set_tensor(inputName, inputTensor);
                    } else if (useNpuMem) {
                        inferRequest->set_tensor(inputName, inputTensor);
                    } else {
                        auto requestTensor = inferRequest->get_tensor(inputName);
                        if (isDynamicNetwork) {
                            requestTensor.set_shape(inputTensor.get_shape());
                        }
                        copy_tensor_data(requestTensor, inputTensor);
                    }
                }

                if (useGpuMem) {
                    auto outputTensors =
                        ::gpu::get_remote_output_tensors(compiledModel, inferRequest->get_output_cl_buffer());
                    for (auto& output : compiledModel.outputs()) {
                        inferRequest->set_tensor(output.get_any_name(), outputTensors[output.get_any_name()]);
                    }
                }
                ++i;
            }
        }

        std::shared_ptr<InferReqWrap> inferRequest;

        // conditional warmup based on FLAGS_no_warmup
        if (!FLAGS_no_warmup) {
            // warming up - out of scope
            inferRequest = inferRequestsQueue.get_idle_request();
            if (!inferRequest) {
                OPENVINO_THROW("No idle Infer Requests!");
            }
            if (!inferenceOnly) {
                auto inputs = app_inputs_info[0];

                for (auto& item : inputs) {
                    auto inputName = item.first;
                    const auto& data = inputsData.at(inputName)[0];
                    inferRequest->set_tensor(inputName, data);
                }

                if (useGpuMem) {
                    auto outputTensors =
                        ::gpu::get_remote_output_tensors(compiledModel, inferRequest->get_output_cl_buffer());
                    for (auto& output : compiledModel.outputs()) {
                        inferRequest->set_tensor(output.get_any_name(), outputTensors[output.get_any_name()]);
                    }
                }
            }

            if (FLAGS_api == "sync") {
                inferRequest->infer();
            } else {
                inferRequest->start_async();
            }

            inferRequestsQueue.wait_all();

            auto duration_ms = inferRequestsQueue.get_latencies()[0];
            slog::info << "First inference took " << double_to_string(duration_ms) << " ms" << slog::endl;

            if (statistics) {
                statistics->add_parameters(
                    StatisticsReport::Category::EXECUTION_RESULTS,
                    {StatisticsVariant("first inference time (ms)", "first_inference_time", duration_ms)});
            }
            inferRequestsQueue.reset_times();
        } else {
            slog::info << "Skipping warmup inference due to -no_warmup flag" << slog::endl;
        }

        size_t processedFramesN = 0;
        auto startTime = Time::now();
        auto execTime = std::chrono::duration_cast<ns>(Time::now() - startTime).count();

        /** Start inference & calculate performance **/
        /** to align number if iterations to guarantee that last infer requests are
         * executed in the same conditions **/
        while ((niter != 0LL && iteration < niter) ||
               (duration_nanoseconds != 0LL && (uint64_t)execTime < duration_nanoseconds) ||
               (FLAGS_api == "async" && iteration % nireq != 0)) {
            inferRequest = inferRequestsQueue.get_idle_request();
            if (!inferRequest) {
                OPENVINO_THROW("No idle Infer Requests!");
            }

            if (!inferenceOnly) {
                auto inputs = app_inputs_info[iteration % app_inputs_info.size()];

                if (FLAGS_pcseq) {
                    inferRequest->set_latency_group_id(iteration % app_inputs_info.size());
                }

                if (isDynamicNetwork) {
                    batchSize = get_batch_size(inputs);
                }

                for (auto& item : inputs) {
                    auto inputName = item.first;
                    const auto& data = inputsData.at(inputName)[iteration % inputsData.at(inputName).size()];
                    inferRequest->set_tensor(inputName, data);
                }

                if (useGpuMem) {
                    auto outputTensors =
                        ::gpu::get_remote_output_tensors(compiledModel, inferRequest->get_output_cl_buffer());
                    for (auto& output : compiledModel.outputs()) {
                        inferRequest->set_tensor(output.get_any_name(), outputTensors[output.get_any_name()]);
                    }
                }
            }

            if (FLAGS_api == "sync") {
                inferRequest->infer();
            } else {
                inferRequest->start_async();
            }
            ++iteration;

            execTime = std::chrono::duration_cast<ns>(Time::now() - startTime).count();
            processedFramesN += batchSize;

            if (FLAGS_max_irate > 0) {
                auto nextRunFinishTime = 1 / FLAGS_max_irate * processedFramesN * 1.0e9;
                std::this_thread::sleep_for(
                    std::chrono::nanoseconds(static_cast<int64_t>(nextRunFinishTime - execTime)));
            }
        }

        // wait the latest inference executions
        inferRequestsQueue.wait_all();

        LatencyMetrics generalLatency(inferRequestsQueue.get_latencies(), "", FLAGS_latency_percentile);
        std::vector<LatencyMetrics> groupLatencies = {};
        if (FLAGS_pcseq && app_inputs_info.size() > 1) {
            const auto& lat_groups = inferRequestsQueue.get_latency_groups();
            for (size_t i = 0; i < lat_groups.size(); i++) {
                const auto& lats = lat_groups[i];

                std::string data_shapes_string = "";
                for (auto& item : app_inputs_info[i]) {
                    data_shapes_string += item.first + item.second.dataShape.to_string() + ",";
                }
                data_shapes_string =
                    data_shapes_string == "" ? "" : data_shapes_string.substr(0, data_shapes_string.size() - 1);

                groupLatencies.emplace_back(lats, data_shapes_string, FLAGS_latency_percentile);
            }
        }

        double totalDuration = inferRequestsQueue.get_duration_in_milliseconds();
        double fps = 1000.0 * processedFramesN / totalDuration;

        if (statistics) {
            statistics->add_parameters(StatisticsReport::Category::EXECUTION_RESULTS,
                                       {StatisticsVariant("total execution time (ms)", "execution_time", totalDuration),
                                        StatisticsVariant("total number of iterations", "iterations_num", iteration)});
            if (device_name.find("MULTI") == std::string::npos) {
                std::string latency_label;
                if (FLAGS_latency_percentile == 50) {
                    latency_label = "Median latency (ms)";
                } else {
                    latency_label = "latency (" + std::to_string(FLAGS_latency_percentile) + " percentile) (ms)";
                }
                statistics->add_parameters(
                    StatisticsReport::Category::EXECUTION_RESULTS,
                    {StatisticsVariant(latency_label, "latency_median", generalLatency.median_or_percentile),
                     StatisticsVariant("Percentile boundary", "percentile_boundary", FLAGS_latency_percentile),
                     StatisticsVariant("Average latency (ms)", "latency_avg", generalLatency.avg),
                     StatisticsVariant("Min latency (ms)", "latency_min", generalLatency.min),
                     StatisticsVariant("Max latency (ms)", "latency_max", generalLatency.max)});

                if (FLAGS_pcseq && app_inputs_info.size() > 1) {
                    for (size_t i = 0; i < groupLatencies.size(); ++i) {
                        statistics->add_parameters(
                            StatisticsReport::Category::EXECUTION_RESULTS_GROUPPED,
                            {StatisticsVariant("Group Latencies", "group_latencies", groupLatencies[i])});
                    }
                }
            }
            statistics->add_parameters(StatisticsReport::Category::EXECUTION_RESULTS,
                                       {StatisticsVariant("throughput", "throughput", fps)});
        }
        // ----------------- 11. Dumping statistics report
        // -------------------------------------------------------------
        next_step();

        if (!FLAGS_dump_config.empty()) {
            dump_config(FLAGS_dump_config, config);
            slog::info << "OpenVINO Runtime configuration settings were dumped to " << FLAGS_dump_config << slog::endl;
        }

        if (!FLAGS_exec_graph_path.empty()) {
            try {
                ov::serialize(compiledModel.get_runtime_model(), FLAGS_exec_graph_path);
                slog::info << "Executable graph is stored to " << FLAGS_exec_graph_path << slog::endl;
            } catch (const std::exception& ex) {
                slog::err << "Can't get executable graph: " << ex.what() << slog::endl;
            }
        }

        if (perf_counts) {
            std::vector<std::vector<ov::ProfilingInfo>> perfCounts;
            for (size_t ireq = 0; ireq < nireq; ireq++) {
                auto reqPerfCounts = inferRequestsQueue.requests[ireq]->get_performance_counts();
                if (!FLAGS_pcsort.empty()) {
                    slog::info << "Sort performance counts for " << ireq << "-th infer request:" << slog::endl;
                    printPerformanceCountsSort(reqPerfCounts,
                                               std::cout,
                                               getFullDeviceName(core, FLAGS_d),
                                               FLAGS_pcsort,
                                               false);
                } else if (FLAGS_pc) {
                    slog::info << "Performance counts for " << ireq << "-th infer request:" << slog::endl;
                    printPerformanceCounts(reqPerfCounts, std::cout, getFullDeviceName(core, FLAGS_d), false);
                }
                perfCounts.push_back(reqPerfCounts);
            }
            if (statistics) {
                statistics->dump_performance_counters(perfCounts);
            }
        }

        if (statistics)
            statistics->dump();

        // Performance metrics report
        try {
            auto exeDevice = compiledModel.get_property(ov::execution_devices);
            slog::info << "Execution Devices: " << exeDevice << slog::endl;
        } catch (const ov::Exception&) {
        }

        slog::info << "Count:               " << iteration << " iterations" << slog::endl;
        slog::info << "Duration:            " << double_to_string(totalDuration) << " ms" << slog::endl;

        if (device_name.find("MULTI") == std::string::npos) {
            slog::info << "Latency:" << slog::endl;
            generalLatency.write_to_slog(true);

            if (FLAGS_pcseq && app_inputs_info.size() > 1) {
                slog::info << "Latency for each data shape group:" << slog::endl;
                for (size_t i = 0; i < app_inputs_info.size(); ++i) {
                    slog::info << (i + 1) << ".";
                    for (auto& item : app_inputs_info[i]) {
                        std::stringstream input_shape;
                        auto shape = item.second.dataShape;
                        std::copy(shape.begin(), shape.end() - 1, std::ostream_iterator<size_t>(input_shape, ","));
                        input_shape << shape.back();
                        slog::info << " " << item.first << " : " << item.second.dataShape;
                    }
                    slog::info << slog::endl;

                    groupLatencies[i].write_to_slog(true);
                }
            }
        }

        slog::info << "Throughput:          " << double_to_string(fps) << " FPS" << slog::endl;

        if (device_name == "CPU" && aikernelgen_enabled()) {
            compare_aikernelgen_with_stock(core,
                                           aikgModel,
                                           device_name,
                                           device_config,
                                           compiledModel,
                                           aikgCompileMs,
                                           inputsData,
                                           totalDuration,
                                           fps);
        }

    } catch (const std::exception& ex) {
        slog::err << ex.what() << slog::endl;

        if (statistics) {
            statistics->add_parameters(StatisticsReport::Category::EXECUTION_RESULTS,
                                       {StatisticsVariant("error", "error", ex.what())});
            statistics->dump();
        }

        return 3;
    }

    return 0;
}
