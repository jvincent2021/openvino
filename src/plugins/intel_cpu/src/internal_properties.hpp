// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <istream>
#include <ostream>
#include <string>

#include "openvino/core/except.hpp"
#include "openvino/runtime/properties.hpp"

namespace ov::intel_cpu {

/**
 * @brief Defines how many records can be stored in the CPU runtime parameters cache per CPU runtime parameter type per
 * stream.
 */
static constexpr Property<int32_t, PropertyMutability::RW> cpu_runtime_cache_capacity{"CPU_RUNTIME_CACHE_CAPACITY"};

/**
 * @brief Enum to define possible snippets mode hints.
 */
enum class SnippetsMode : uint8_t {
    ENABLE = 0,           //!<  Enable
    IGNORE_CALLBACK = 1,  //!<  Ignore callback
    DISABLE = 2,          //!<  Disable
};

/** @cond INTERNAL */
inline std::ostream& operator<<(std::ostream& os, const SnippetsMode& mode) {
    switch (mode) {
    case SnippetsMode::ENABLE:
        return os << "ENABLE";
    case SnippetsMode::IGNORE_CALLBACK:
        return os << "IGNORE_CALLBACK";
    case SnippetsMode::DISABLE:
        return os << "DISABLE";
    default:
        OPENVINO_THROW("Unsupported snippets mode value");
    }
}

inline std::istream& operator>>(std::istream& is, SnippetsMode& mode) {
    std::string str;
    is >> str;
    if (str == "ENABLE") {
        mode = SnippetsMode::ENABLE;
    } else if (str == "IGNORE_CALLBACK") {
        mode = SnippetsMode::IGNORE_CALLBACK;
    } else if (str == "DISABLE") {
        mode = SnippetsMode::DISABLE;
    } else {
        OPENVINO_THROW("Unsupported snippets mode: ", str);
    }
    return is;
}
/** @endcond */

/**
 * @brief Define tokenization mode for Snippets.
 * @param ENABLE - default pipeline
 * @param IGNORE_CALLBACK - disable the Snippets markup transformation and tokenization callback
 * @param DISABLE - turn off the Snippets
 */
static constexpr Property<SnippetsMode, PropertyMutability::RW> snippets_mode{"SNIPPETS_MODE"};

/**
 * @brief This property used to test accurcay of setting model_distribution_policy to TENSOR_PARALLEL in functional
 * tests.
 */
static constexpr Property<bool, PropertyMutability::RW> enable_tensor_parallel{"ENABLE_TENSOR_PARALLEL"};

/**
 * @brief Define whether to enable sage_attn
 * @param true - enable
 * @param false - disable
 */
static constexpr Property<bool, PropertyMutability::RW> enable_sage_attn{"ENABLE_SAGE_ATTN"};

/**
 * @brief Selects the export_model() blob format: true = HSM container, false = legacy layout (default).
 * @note Transition switch; removed together with the legacy format. Set it on the plugin (not only per compile call)
 * so that Core caching picks up the matching blob format.
 */
static constexpr Property<bool, PropertyMutability::RW> export_hsm_format{"CPU_EXPORT_HSM_FORMAT"};

/**
 * @brief AI kernel generator (aikernelgen) integration mode: OFF (default) | TEMPLATE | ASYNC | AGENT.
 * TEMPLATE - use the cached kernel or build the deterministic template kernel synchronously
 * ASYNC - as TEMPLATE, and additionally launch a detached agent build that a later compile_model picks up
 * AGENT - run the agent build synchronously during compile_model
 */
static constexpr Property<std::string, PropertyMutability::RW> aikernelgen_mode{"AIKERNELGEN_MODE"};

/**
 * @brief aikernelgen kernel cache directory (default: env OVAIKG_CACHE_DIR or $HOME/.cache/ov_aikernelgen)
 */
static constexpr Property<std::string, PropertyMutability::RW> aikernelgen_cache_dir{"AIKERNELGEN_CACHE_DIR"};

/**
 * @brief Root of the ovaikg bridge package, prepended to PYTHONPATH (default: env OVAIKG_HOME)
 */
static constexpr Property<std::string, PropertyMutability::RW> aikernelgen_home{"AIKERNELGEN_HOME"};

/**
 * @brief Python executable used to run the bridge (default: env OVAIKG_PYTHON, <home>/.venv/bin/python, python3)
 */
static constexpr Property<std::string, PropertyMutability::RW> aikernelgen_python{"AIKERNELGEN_PYTHON"};

/**
 * @brief LLM model name passed to the bridge agent mode (default: claude-sonnet-5.5)
 */
static constexpr Property<std::string, PropertyMutability::RW> aikernelgen_agent_model{"AIKERNELGEN_AGENT_MODEL"};

/**
 * @brief Max attempts of the bridge agent mode (0 = bridge default)
 */
static constexpr Property<int32_t, PropertyMutability::RW> aikernelgen_agent_max_attempts{
    "AIKERNELGEN_AGENT_MAX_ATTEMPTS"};

/**
 * @brief Time budget in seconds of the bridge agent mode (0 = bridge default)
 */
static constexpr Property<int32_t, PropertyMutability::RW> aikernelgen_agent_time_budget_s{
    "AIKERNELGEN_AGENT_TIME_BUDGET_S"};

/**
 * @brief aikernelgen granularity: "STITCHED" (default, one kernel for the whole chain / model) or "PER_KERNEL" (one
 * kernel per fused group, e.g. per FC layer plus one for Softmax; the CPU graph executes them node by node)
 */
static constexpr Property<std::string, PropertyMutability::RW> aikernelgen_granularity{"AIKERNELGEN_GRANULARITY"};

/**
 * @brief Requantisation mode forwarded to the bridge as --requant: "tflite" | "float" | "" (bridge default)
 */
static constexpr Property<std::string, PropertyMutability::RW> aikernelgen_requant{"AIKERNELGEN_REQUANT"};

/**
 * @brief Python bindings directory of this OpenVINO build, exported to the bridge as OVAIKG_OPENVINO_PYTHONPATH
 * (default: env OVAIKG_OPENVINO_PYTHONPATH, else derived from the location of the CPU plugin library)
 */
static constexpr Property<std::string, PropertyMutability::RW> aikernelgen_openvino_pythonpath{
    "AIKERNELGEN_OPENVINO_PYTHONPATH"};

}  // namespace ov::intel_cpu
