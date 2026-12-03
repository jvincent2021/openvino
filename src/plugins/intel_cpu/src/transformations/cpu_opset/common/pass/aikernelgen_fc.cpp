// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "aikernelgen_fc.hpp"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/result.hpp"
#include "openvino/op/util/op_types.hpp"
#include "ov_ops/fully_connected.hpp"
#include "ov_ops/fully_connected_compressed.hpp"
#include "transformations/cpu_opset/common/op/aikernelgen_fc.hpp"
#include "transformations/cpu_opset/common/op/aikernelgen_subgraph.hpp"
#include "transformations/utils/utils.hpp"
#include "utils/aikernelgen_bridge.hpp"
#include "utils/aikernelgen_kernel.hpp"

namespace ov::intel_cpu {

using namespace aikg;
using Mode = Config::AiKernelGenMode;

namespace {

// One FullyConnected node accepted for replacement.
struct Candidate {
    std::shared_ptr<ov::Node> fc;
    std::shared_ptr<ov::op::v0::Constant> weights;
    std::shared_ptr<ov::op::v0::Constant> bias;   // nullptr if absent / empty
    std::shared_ptr<ov::op::v0::Constant> scale;  // nullptr if absent
    std::shared_ptr<ov::op::v0::Constant> zp;     // nullptr if absent
    ov::element::Type x_type;
    ov::element::Type y_type;
    std::string signature;
};

// One distinct signature (kernel directory), shared by all its nodes.
struct Kernel {
    std::string key;
    fs::path dir;
    fs::path loaded_so;
    std::string source;
    std::string summary;
    bool cache_hit = false;
    size_t nodes = 0;
};

aikg_const describe_const(const std::shared_ptr<ov::op::v0::Constant>& constant) {
    aikg_const c{nullptr, {0, 0, 0, 0}, 0, AIKG_DT_NONE};
    if (!constant) {
        return c;
    }
    const auto& shape = constant->get_shape();
    OPENVINO_ASSERT(shape.size() <= 4, "constant ", constant->get_friendly_name(), " has rank ", shape.size());
    c.data = constant->get_data_ptr();
    c.ndim = static_cast<int>(shape.size());
    for (size_t i = 0; i < shape.size(); ++i) {
        c.dims[i] = static_cast<int64_t>(shape[i]);
    }
    c.dtype = aikg_dtype_code(constant->get_element_type());
    return c;
}

aikg_fc_consts describe_consts(const Candidate& c) {
    return {describe_const(c.weights), describe_const(c.scale), describe_const(c.zp), describe_const(c.bias)};
}

bool is_supported_fc(const std::shared_ptr<ov::Node>& op) {
    const auto& ti = op->get_type_info();
    return ti == ov::op::internal::FullyConnected::get_type_info_static() ||
           ti == ov::op::internal::FullyConnectedCompressed::get_type_info_static();
}

bool is_float(const ov::element::Type& t) {
    return t == ov::element::f32 || t == ov::element::bf16 || t == ov::element::f16;
}

// Kernel precision of an activation tensor: the CPU graph executes FullyConnected-like nodes in bf16 under a bf16
// hint (Graph::EnforceInferencePrecision, where AiKernelGenFC is a mandatory bf16 node like FullyConnected); f16
// hints are already applied to the model at this point.
ov::element::Type kernel_type(const ov::element::Type& live, const ov::element::Type& hint) {
    return (live == ov::element::f32 && hint == ov::element::bf16) ? ov::element::bf16 : live;
}

std::shared_ptr<ov::op::v0::Constant> const_input(const std::shared_ptr<ov::Node>& op, size_t port) {
    if (port >= op->get_input_size()) {
        return nullptr;
    }
    return ov::as_type_ptr<ov::op::v0::Constant>(op->get_input_node_shared_ptr(port));
}

// Classifies a decompression parameter of shape [N, 1] / [N] (per channel) or one element (scalar).
std::string param_kind(const std::shared_ptr<ov::op::v0::Constant>& c, size_t n, const char* what) {
    const auto& shape = c->get_shape();
    const size_t size = ov::shape_size(shape);
    if (size == 1) {
        return "scalar";
    }
    if (size == n && (shape.size() == 1 || (shape.size() == 2 && shape[1] == 1))) {
        return "per_channel";
    }
    throw std::runtime_error(std::string(what) + " shape " + ov::Shape(shape).to_string() + " (grouped)");
}

std::string jstr(const std::string& s) {
    return "\"" + s + "\"";
}

// Matches one FullyConnected node; returns an empty optional reason on success.
std::string match(const std::shared_ptr<ov::Node>& fc, const ov::element::Type& hint, int threads, Candidate& c) {
    c.fc = fc;
    c.weights = const_input(fc, 1);
    if (!c.weights) {
        return "weights not Constant";
    }
    const auto& w_shape = c.weights->get_shape();
    if (w_shape.size() != 2) {
        return "weights rank != 2";
    }
    const size_t n = w_shape[0];
    const size_t k = w_shape[1];
    const auto w_type = c.weights->get_element_type();
    if (!(w_type == ov::element::u8 || w_type == ov::element::i8 || is_float(w_type))) {
        return "weights " + w_type.get_type_name();
    }
    const auto& x_shape = fc->get_input_partial_shape(0);
    if (x_shape.rank().is_dynamic() || x_shape.size() < 1 || x_shape[x_shape.size() - 1] != ov::Dimension(k)) {
        return "activation " + x_shape.to_string() + " vs K=" + std::to_string(k);
    }
    const auto x_live = fc->get_input_element_type(0);
    const auto y_live = fc->get_output_element_type(0);
    if (!is_float(x_live) || !is_float(y_live)) {
        return "activation " + x_live.get_type_name() + "->" + y_live.get_type_name();
    }
    c.x_type = kernel_type(x_live, hint);
    c.y_type = kernel_type(y_live, hint);
    // Graph::Init sets the output precision of a node feeding a Result to the Result's precision (avoids a Reorder)
    for (const auto& target : fc->output(0).get_target_inputs()) {
        if (ov::is_type<ov::op::v0::Result>(target.get_node())) {
            c.y_type = target.get_element_type();
        }
    }

    if (fc->get_input_size() > 2) {
        auto bias = const_input(fc, 2);
        if (!bias) {
            return "bias not Constant";
        }
        if (ov::shape_size(bias->get_shape()) != 0) {
            if (ov::shape_size(bias->get_shape()) != n || bias->get_element_type() != ov::element::f32) {
                return "bias " + bias->get_element_type().get_type_name() + bias->get_shape().to_string();
            }
            c.bias = bias;
        }
    }
    const bool compressed = ov::is_type<ov::op::internal::FullyConnectedCompressed>(fc);
    std::string scale_kind = "null";
    std::string zp_kind = "null";
    std::string scale_dtype = "null";
    std::string zp_dtype = "null";
    if (compressed) {
        c.scale = const_input(fc, 3);
        if (!c.scale || c.scale->get_element_type() != ov::element::f32) {
            return "scale not an f32 Constant";
        }
        try {
            scale_kind = jstr(param_kind(c.scale, n, "scale"));
        } catch (const std::exception& e) {
            return e.what();
        }
        scale_dtype = jstr("f32");
        if (fc->get_input_size() > 4) {
            c.zp = const_input(fc, 4);
            if (!c.zp) {
                return "zero point not Constant";
            }
            if (ov::shape_size(c.zp->get_shape()) == 0) {
                c.zp = nullptr;
            } else {
                const auto zt = c.zp->get_element_type();
                if (!(zt == ov::element::u8 || zt == ov::element::i8 || zt == ov::element::f32)) {
                    return "zero point " + zt.get_type_name();
                }
                try {
                    zp_kind = jstr(param_kind(c.zp, n, "zero point"));
                } catch (const std::exception& e) {
                    return e.what();
                }
                zp_dtype = jstr(zt.get_type_name());
            }
        }
    } else if (!is_float(w_type)) {
        return "integer weights without decompression";
    }
    // canonical signature JSON (fixed field order, no whitespace): the key is computed over these bytes
    c.signature = std::string("{\"version\":3,\"kind\":\"fc\",\"K\":") + std::to_string(k) +
                  ",\"N\":" + std::to_string(n) + ",\"weights\":{\"dtype\":" + jstr(w_type.get_type_name()) +
                  ",\"layout\":\"NK\"},\"decompress\":{\"scale\":" + scale_kind + ",\"zero_point\":" + zp_kind +
                  ",\"scale_dtype\":" + scale_dtype + ",\"zp_dtype\":" + zp_dtype +
                  "},\"bias\":" + (c.bias ? "true" : "false") + ",\"x_dtype\":" + jstr(c.x_type.get_type_name()) +
                  ",\"y_dtype\":" + jstr(c.y_type.get_type_name()) + ",\"precision\":" + jstr(hint.get_type_name()) +
                  ",\"threads\":" + std::to_string(threads) + ",\"rows\":\"dynamic\"}";
    return {};
}

// Optional debugging aid: OV_CPU_AIKG_V3_DUMP=<file> appends the FullyConnected-like ops seen at this point.
void dump_ops(const std::shared_ptr<ov::Model>& model, const ov::element::Type& hint, int threads) {
    const auto path = env_or("OV_CPU_AIKG_V3_DUMP", "");
    if (path.empty()) {
        return;
    }
    std::ofstream out(path, std::ios::app);
    out << "# model " << model->get_friendly_name() << " hint=" << hint << " threads=" << threads << "\n";
    for (const auto& op : model->get_ordered_ops()) {
        const std::string type = op->get_type_name();
        if (type.find("FullyConnected") == std::string::npos && type != "LLMMLPNode" && type != "QKVProjectionNode") {
            continue;
        }
        out << type << " '" << op->get_friendly_name() << "'";
        for (size_t i = 0; i < op->get_input_size(); ++i) {
            const auto src = op->get_input_node_shared_ptr(i);
            out << " | in" << i << "=" << src->get_type_name() << ":" << op->get_input_element_type(i)
                << op->get_input_partial_shape(i);
        }
        out << " | out=" << op->get_output_element_type(0) << op->get_output_partial_shape(0) << "\n";
    }
}

// Obtains <dir>/kernel.so according to the mode; returns true on a cache hit (bridge not invoked).
bool obtain_kernel(const fs::path& dir, const Config::AiKernelGenConfig& cfg, const Bridge& bridge) {
    std::error_code ec;
    const bool present = fs::exists(dir / "kernel.so", ec);
    if (cfg.mode == Mode::Agent) {
        const int budget = cfg.agentTimeBudgetS > 0 ? cfg.agentTimeBudgetS : default_agent_budget_s;
        log_info("AGENT mode: running the bridge agent synchronously in " + dir.string() + " (log: agent_sync.log)");
        auto argv = bridge.kernel3_argv(dir, "agent");
        Bridge::add_agent_args(argv, cfg);
        const auto err = run_sync(argv, bridge.env, dir / "agent_sync.log", budget + agent_timeout_margin_s);
        if (!err.empty()) {
            if (!fs::exists(dir / "kernel.so", ec)) {
                throw std::runtime_error(err);
            }
            log_info("agent kernel3 failed (" + err + "), using the existing kernel.so");
        }
        return false;
    }
    if (present) {
        return true;
    }
    auto argv = bridge.kernel3_argv(dir, "template");
    argv.emplace_back("--no-bench");
    const auto err = run_sync(argv, bridge.env, dir / "bridge_kernel3_template.log", template_timeout_s);
    if (!err.empty()) {
        throw std::runtime_error(err);
    }
    if (!fs::exists(dir / "kernel.so", ec)) {
        throw std::runtime_error("the bridge did not produce " + (dir / "kernel.so").string());
    }
    return false;
}

void launch_async_agent(const fs::path& dir, const Config::AiKernelGenConfig& cfg, const Bridge& bridge) {
    bool running = false;
    bool finished = false;
    auto argv = bridge.kernel3_argv(dir, "agent");
    Bridge::add_agent_args(argv, cfg);
    const auto err = spawn_detached(argv,
                                    bridge.env,
                                    dir / "agent_async.log",
                                    dir / "agent_async.lock",
                                    dir / "agent_async.pid",
                                    running,
                                    finished);
    if (!err.empty()) {
        log_info("ASYNC mode: could not launch the agent for " + dir.string() + ": " + err);
    } else if (!running && !finished) {
        log_info("ASYNC mode: launched detached agent kernel3 (log: " + (dir / "agent_async.log").string() + ")");
    }
}

}  // namespace

bool AiKernelGenFCTokenization::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(AiKernelGenFCTokenization);
    if (m_config.mode == Mode::Off || ov::op::util::has_op_with_type<AiKernelGenSubgraph>(model)) {
        return false;
    }
    // contract v2 owns static stateless models
    const bool dynamic = model->is_dynamic();
    const bool stateful = !model->get_variables().empty();
    if (!dynamic && !stateful) {
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int threads = std::max(1, m_threads);
    dump_ops(model, m_precision, threads);

    std::vector<Candidate> candidates;
    std::map<std::string, size_t> skipped;  // reason -> count
    size_t total_fc = 0;
    for (const auto& op : model->get_ordered_ops()) {
        if (ov::as_type_ptr<ov::op::internal::FullyConnected>(op)) {
            ++total_fc;
        }
        if (!is_supported_fc(op)) {
            if (ov::as_type_ptr<ov::op::internal::FullyConnected>(op)) {
                skipped[op->get_type_name()]++;
            }
            continue;
        }
        Candidate c;
        const auto reason = match(op, m_precision, threads, c);
        if (!reason.empty()) {
            skipped[reason]++;
            continue;
        }
        candidates.push_back(std::move(c));
    }
    std::string skipped_text;
    for (const auto& [reason, count] : skipped) {
        skipped_text += (skipped_text.empty() ? "" : ", ") + std::to_string(count) + "x " + reason;
    }
    if (candidates.empty()) {
        if (total_fc != 0) {
            log_info("v3: no FullyConnected node matches (" + skipped_text + "), model unchanged");
        }
        return false;
    }

    std::string where = "contract v3";
    try {
#if !defined(__linux__)
        throw std::runtime_error("aikernelgen is only supported on Linux");
#endif
        const auto cache = resolve_cache_dir(m_config) / "v3";
        const Bridge bridge = make_bridge(m_config);
        std::map<std::string, Kernel> kernels;  // signature -> kernel, ordered by signature for stable logs
        for (const auto& c : candidates) {
            kernels[c.signature].nodes++;
        }
        for (auto& [signature, kernel] : kernels) {
            kernel.key = hex16(fnv1a64(signature));
            kernel.dir = cache / kernel.key;
            where = "signature " + kernel.dir.string();
            std::error_code ec;
            fs::create_directories(kernel.dir, ec);
            if (ec) {
                throw std::runtime_error("cannot create " + kernel.dir.string() + ": " + ec.message());
            }
            write_file_once(kernel.dir / "signature.json", signature.data(), signature.size());
            kernel.cache_hit = obtain_kernel(kernel.dir, m_config, bridge);
            kernel.loaded_so = private_kernel_copy(kernel.dir / "kernel.so", kernel.dir);
            std::string error;
            const auto loaded = load_aikg_kernel_shared(kernel.loaded_so.string(), 3, error);
            if (!loaded) {
                throw std::runtime_error(error);
            }
            kernel.source = meta_string(kernel.dir, "source");
            // trial aikg_prepare on the Constants of the first node of the signature, so that a kernel rejecting
            // them leaves the whole model on the stock path instead of failing compile_model later
            const auto& first = *std::find_if(candidates.begin(), candidates.end(), [&](const Candidate& c) {
                return c.signature == signature;
            });
            const auto consts = describe_consts(first);
            int64_t extra = 0;
            void* handle = loaded->prepare(&consts, threads, &extra);
            if (handle == nullptr) {
                throw std::runtime_error("aikg_prepare of " + kernel.loaded_so.string() + " failed on node " +
                                         first.fc->get_friendly_name());
            }
            loaded->release(handle);
        }
        where = "replacement";
        // all kernels are loaded: rewire (op creation cannot fail at this point for validated candidates)
        std::vector<std::pair<std::shared_ptr<ov::Node>, std::shared_ptr<ov::Node>>> replacements;
        for (const auto& c : candidates) {
            const auto& kernel = kernels.at(c.signature);
            AiKernelGenFC::Attributes attrs;
            attrs.kernel_so = kernel.loaded_so.string();
            attrs.kernel_dir = kernel.dir.string();
            attrs.key = kernel.key;
            attrs.x_type = c.x_type;
            attrs.y_type = c.y_type;
            attrs.output_type = c.fc->get_output_element_type(0);
            attrs.has_bias = c.bias != nullptr;
            attrs.has_scale = c.scale != nullptr;
            attrs.has_zp = c.zp != nullptr;
            attrs.threads = threads;
            ov::OutputVector inputs{c.fc->input_value(0), c.weights};
            for (const auto& opt : {c.bias, c.scale, c.zp}) {
                if (opt) {
                    inputs.emplace_back(opt);
                }
            }
            auto node = std::make_shared<AiKernelGenFC>(inputs, attrs);
            node->set_friendly_name(c.fc->get_friendly_name());
            replacements.emplace_back(c.fc, node);
        }
        for (const auto& [fc, node] : replacements) {
            ov::copy_runtime_info(fc, node);
            ov::replace_node(fc, node);
        }
        model->validate_nodes_and_infer_types();
        if (m_config.mode == Mode::Async) {
            for (const auto& [signature, kernel] : kernels) {
                launch_async_agent(kernel.dir, m_config, bridge);
            }
        }

        size_t hits = 0;
        std::string details;
        for (const auto& [signature, kernel] : kernels) {
            hits += kernel.cache_hit ? 1 : 0;
            details += (details.empty() ? "" : "; ") + std::to_string(kernel.nodes) + "x " + kernel.key +
                       " source=" + (kernel.source.empty() ? "unknown" : kernel.source);
        }
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);
        log_info("v3 mode=" + std::string(mode_name(m_config.mode)) + " precision=" + m_precision.get_type_name() +
                 " threads=" + std::to_string(threads) + (dynamic ? " dynamic" : "") + (stateful ? " stateful" : "") +
                 " -> " + std::to_string(candidates.size()) + "/" + std::to_string(total_fc) +
                 " FullyConnected node(s) replaced by AiKernelGen, " + std::to_string(kernels.size()) + " kernel(s) (" +
                 std::to_string(hits) + " cache-hit, " + std::to_string(kernels.size() - hits) +
                 (m_config.mode == Mode::Agent ? " agent-built" : " built") + ") in " + std::to_string(ms.count()) +
                 " ms, cache " + cache.string() + (skipped_text.empty() ? "" : ", kept stock: " + skipped_text) + ": " +
                 details);
        return true;
    } catch (const std::exception& e) {
        log_warning("LLM model (" + where + "): " + e.what());
    }
    return false;
}

}  // namespace ov::intel_cpu
