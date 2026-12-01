// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "aikernelgen_tokenization.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <memory>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <vector>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/graph_util.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/add.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/matmul.hpp"
#include "openvino/op/multiply.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/relu.hpp"
#include "openvino/op/reshape.hpp"
#include "openvino/op/softmax.hpp"
#include "transformations/cpu_opset/common/op/aikernelgen_subgraph.hpp"
#include "transformations/utils/utils.hpp"
#include "utils/aikernelgen_bridge.hpp"
#include "utils/aikernelgen_kernel.hpp"

namespace ov::intel_cpu {

namespace {

namespace fs = std::filesystem;
using Mode = Config::AiKernelGenMode;
using namespace aikg;

// ---------------------------------------------------------------------------------------------------------------
// Pattern matching / contract extraction
// ---------------------------------------------------------------------------------------------------------------

struct QuantParams {
    float scale = 0.F;
    int32_t zero_point = 0;
};

struct FcLayer {
    size_t in = 0;
    size_t out = 0;
    bool relu = false;
    std::vector<int8_t> weights;  // [out, in] row-major
    std::vector<float> w_scale;   // 1 or out
    std::vector<float> bias;      // out
    QuantParams out_q;
    std::string name;     // MatMul friendly name
    size_t node_end = 0;  // MlpChain::nodes owned by this layer end here (exclusive)
};

struct MlpChain {
    size_t batch = 1;
    size_t input_size = 0;
    QuantParams input_q;
    std::vector<FcLayer> layers;
    std::optional<QuantParams> softmax_q;
    std::string softmax_name;
    std::shared_ptr<ov::Node> last;  // Convert(i8) whose output is replaced
    ov::NodeVector nodes;            // activation path, for runtime info propagation
};

class MatchError : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

bool approx_eq(double a, double b) {
    return std::fabs(a - b) <= 1e-5 * std::max({1.0, std::fabs(a), std::fabs(b)});
}

std::shared_ptr<ov::Node> sole_consumer(const ov::Output<ov::Node>& out, const char* what) {
    const auto targets = out.get_target_inputs();
    if (targets.size() != 1) {
        throw MatchError(std::string(what) + " '" + out.get_node()->get_friendly_name() + "' has " +
                         std::to_string(targets.size()) + " consumers (expected 1)");
    }
    return targets.begin()->get_node()->shared_from_this();
}

double scalar_const(const std::shared_ptr<ov::Node>& node, size_t port) {
    const auto c = ov::as_type_ptr<ov::op::v0::Constant>(node->get_input_node_shared_ptr(port));
    if (!c || ov::shape_size(c->get_shape()) != 1) {
        throw MatchError("FakeQuantize '" + node->get_friendly_name() + "' has non-scalar/non-constant ranges");
    }
    return c->cast_vector<double>()[0];
}

struct FqRanges {
    double il, ih, ol, oh;
};

FqRanges fq_ranges(const std::shared_ptr<ov::Node>& node) {
    const auto fq = ov::as_type_ptr<ov::op::v0::FakeQuantize>(node);
    if (!fq) {
        throw MatchError("expected FakeQuantize, got " + std::string(node->get_type_name()) + " '" +
                         node->get_friendly_name() + "'");
    }
    if (fq->get_levels() != 256) {
        throw MatchError("FakeQuantize '" + fq->get_friendly_name() +
                         "' has levels=" + std::to_string(fq->get_levels()) + " (expected 256)");
    }
    return {scalar_const(fq, 1), scalar_const(fq, 2), scalar_const(fq, 3), scalar_const(fq, 4)};
}

// Quantization of a real range [lo, hi] onto int8 [-128, 127]: real = scale * (q - zero_point)
QuantParams quant_from_range(double lo, double hi, const std::string& where) {
    if (!(hi > lo)) {
        throw MatchError(where + ": empty quantization range");
    }
    const double scale = static_cast<double>(static_cast<float>((hi - lo) / 255.0));
    const double zp = -128.0 - lo / scale;
    const double zp_rounded = std::nearbyint(zp);
    if (std::fabs(zp - zp_rounded) > 0.05 || zp_rounded < -128.0 || zp_rounded > 127.0) {
        throw MatchError(where + ": range [" + std::to_string(lo) + ", " + std::to_string(hi) +
                         "] has no int8 zero point");
    }
    return {static_cast<float>(scale), static_cast<int32_t>(zp_rounded)};
}

bool is_int8_range(double lo, double hi) {
    return approx_eq(lo, -128.0) && approx_eq(hi, 127.0);
}

bool has_static_shape(const ov::Output<ov::Node>& out, const ov::Shape& shape) {
    return out.get_partial_shape().is_static() && out.get_shape() == shape;
}

// Weights input of an FC: Multiply(Convert_f32(Constant i8 [N,K]), Constant f32 [N,1] | scalar) in any order.
void parse_weights(const std::shared_ptr<ov::Node>& node, FcLayer& layer) {
    const auto mul = ov::as_type_ptr<ov::op::v1::Multiply>(node);
    if (!mul) {
        throw MatchError("MatMul weights are not a dequantization Multiply ('" + node->get_friendly_name() + "')");
    }
    std::shared_ptr<ov::op::v0::Constant> w;
    std::shared_ptr<ov::op::v0::Constant> s;
    for (size_t i = 0; i < 2; ++i) {
        const auto in = mul->get_input_node_shared_ptr(i);
        if (const auto cvt = ov::as_type_ptr<ov::op::v0::Convert>(in)) {
            w = ov::as_type_ptr<ov::op::v0::Constant>(cvt->get_input_node_shared_ptr(0));
        } else {
            s = ov::as_type_ptr<ov::op::v0::Constant>(in);
        }
    }
    if (!w || !s || w->get_element_type() != ov::element::i8 || w->get_shape().size() != 2) {
        throw MatchError("MatMul weights '" + mul->get_friendly_name() + "' are not i8 [N,K] * f32 scale constants");
    }
    const auto& wshape = w->get_shape();
    layer.out = wshape[0];
    if (wshape[1] != layer.in) {
        throw MatchError("weights '" + w->get_friendly_name() + "' K=" + std::to_string(wshape[1]) +
                         " does not match activation size " + std::to_string(layer.in));
    }
    const auto& sshape = s->get_shape();
    const bool per_tensor = ov::shape_size(sshape) == 1;
    const bool per_channel = sshape == ov::Shape{layer.out, 1};
    if (!per_tensor && !per_channel) {
        throw MatchError("unsupported weight scale shape " + ov::Shape(sshape).to_string());
    }
    layer.w_scale = s->cast_vector<float>();
    if (std::any_of(layer.w_scale.begin(), layer.w_scale.end(), [](float v) {
            return !(v > 0.F) || !std::isfinite(v);
        })) {
        throw MatchError("weight scales of '" + w->get_friendly_name() + "' must be positive");
    }
    const auto* data = w->get_data_ptr<int8_t>();
    layer.weights.assign(data, data + layer.out * layer.in);
}

MlpChain match_chain(const std::shared_ptr<ov::op::v0::Parameter>& param) {
    MlpChain chain;
    if (param->get_element_type() != ov::element::i8) {
        throw MatchError("Parameter '" + param->get_friendly_name() + "' is not i8");
    }
    const auto& pshape = param->get_output_partial_shape(0);
    if (pshape.is_dynamic()) {
        throw MatchError("Parameter '" + param->get_friendly_name() + "' has dynamic shape " + pshape.to_string());
    }
    const auto& shape = param->get_shape();
    if (shape.size() != 2 || shape[0] == 0 || shape[1] == 0) {
        throw MatchError("Parameter shape " + shape.to_string() + " is not [B,K]");
    }
    chain.batch = shape[0];
    chain.input_size = shape[1];

    // Input dequantization: Convert(f32) -> FQ(in [-128,127] -> out [ol, oh])
    auto node = sole_consumer(param->output(0), "Parameter");
    const auto in_cvt = ov::as_type_ptr<ov::op::v0::Convert>(node);
    if (!in_cvt || in_cvt->get_destination_type() != ov::element::f32) {
        throw MatchError("Parameter is not followed by Convert(f32)");
    }
    chain.nodes.push_back(in_cvt);
    node = sole_consumer(in_cvt->output(0), "Convert");
    const auto in_r = fq_ranges(node);
    if (!is_int8_range(in_r.il, in_r.ih)) {
        throw MatchError("input FakeQuantize input range is not [-128,127]");
    }
    chain.input_q = quant_from_range(in_r.ol, in_r.oh, "input FakeQuantize");
    chain.nodes.push_back(node);

    ov::Output<ov::Node> cur = node->output(0);
    size_t cur_size = chain.input_size;
    bool terminal = false;  // last FC already requantized to integers by its FakeQuantize
    std::shared_ptr<ov::Node> next;
    while (true) {
        next = sole_consumer(cur, cur.get_node()->get_type_name());
        if (terminal) {
            break;
        }
        if (ov::is_type<ov::op::v1::Reshape>(next)) {
            if (!has_static_shape(next->output(0), ov::Shape{chain.batch, cur_size})) {
                throw MatchError("Reshape '" + next->get_friendly_name() + "' output is not static [" +
                                 std::to_string(chain.batch) + "," + std::to_string(cur_size) + "]");
            }
            chain.nodes.push_back(next);
            next = sole_consumer(next->output(0), "Reshape");
            if (!ov::is_type<ov::op::v0::MatMul>(next)) {
                throw MatchError("Reshape is not followed by MatMul");
            }
        }
        const auto matmul = ov::as_type_ptr<ov::op::v0::MatMul>(next);
        if (!matmul) {
            break;
        }
        const std::string lname =
            "layer " + std::to_string(chain.layers.size()) + " ('" + matmul->get_friendly_name() + "')";
        if (matmul->get_transpose_a() || !matmul->get_transpose_b()) {
            throw MatchError(lname + ": only MatMul(transpose_a=false, transpose_b=true) is supported");
        }
        if (matmul->input_value(0) != (chain.nodes.back()->output(0))) {
            throw MatchError(lname + ": activations must be the first MatMul input");
        }
        FcLayer layer;
        layer.in = cur_size;
        parse_weights(matmul->get_input_node_shared_ptr(1), layer);
        if (!has_static_shape(matmul->output(0), ov::Shape{chain.batch, layer.out})) {
            throw MatchError(lname + ": output is not static [B,N]");
        }
        chain.nodes.push_back(matmul);

        node = sole_consumer(matmul->output(0), "MatMul");
        layer.bias.assign(layer.out, 0.F);
        if (const auto add = ov::as_type_ptr<ov::op::v1::Add>(node)) {
            const auto other = add->input_value(0) == matmul->output(0) ? add->get_input_node_shared_ptr(1)
                                                                        : add->get_input_node_shared_ptr(0);
            const auto bias = ov::as_type_ptr<ov::op::v0::Constant>(other);
            if (!bias || ov::shape_size(bias->get_shape()) != layer.out ||
                (bias->get_shape() != ov::Shape{layer.out} && bias->get_shape() != ov::Shape{1, layer.out})) {
                throw MatchError(lname + ": bias Add is not a [N] constant");
            }
            layer.bias = bias->cast_vector<float>();
            chain.nodes.push_back(add);
            node = sole_consumer(add->output(0), "Add");
        }
        if (ov::is_type<ov::op::v0::Relu>(node)) {
            layer.relu = true;
            chain.nodes.push_back(node);
            node = sole_consumer(node->output(0), "Relu");
        }
        const auto r = fq_ranges(node);
        if (approx_eq(r.il, r.ol) && approx_eq(r.ih, r.oh)) {
            layer.out_q = quant_from_range(r.ol, r.oh, lname + " FakeQuantize");
        } else if (is_int8_range(r.ol, r.oh)) {
            layer.out_q = quant_from_range(r.il, r.ih, lname + " FakeQuantize");
            terminal = true;
        } else {
            throw MatchError(lname + ": FakeQuantize must have equal input/output ranges or output [-128,127]");
        }
        chain.nodes.push_back(node);
        layer.name = matmul->get_friendly_name();
        layer.node_end = chain.nodes.size();
        chain.layers.push_back(std::move(layer));
        cur = node->output(0);
        cur_size = chain.layers.back().out;
    }
    if (chain.layers.empty()) {
        throw MatchError("no quantized MatMul found after the input FakeQuantize");
    }

    if (!terminal) {
        const auto& last_q = chain.layers.back().out_q;
        if (const auto sm1 = ov::as_type_ptr<ov::op::v1::Softmax>(next)) {
            if (sm1->get_axis() != 1) {
                throw MatchError("Softmax axis is not the last one");
            }
        } else if (const auto sm8 = ov::as_type_ptr<ov::op::v8::Softmax>(next)) {
            if (sm8->get_axis() != 1 && sm8->get_axis() != -1) {
                throw MatchError("Softmax axis is not the last one");
            }
        }
        if (ov::is_type_any_of<ov::op::v1::Softmax, ov::op::v8::Softmax>(next)) {
            chain.softmax_name = next->get_friendly_name();
            chain.nodes.push_back(next);
            next = sole_consumer(next->output(0), "Softmax");
            const auto r = fq_ranges(next);
            if (!is_int8_range(r.ol, r.oh)) {
                throw MatchError("Softmax FakeQuantize output range is not [-128,127]");
            }
            chain.softmax_q = quant_from_range(r.il, r.ih, "Softmax FakeQuantize");
        } else {
            // FC chain without Softmax: a second FakeQuantize maps the last layer's range onto int8 values
            const auto r = fq_ranges(next);
            const auto q = quant_from_range(r.il, r.ih, "output FakeQuantize");
            if (!is_int8_range(r.ol, r.oh) || q.zero_point != last_q.zero_point || !approx_eq(q.scale, last_q.scale)) {
                throw MatchError("chain tail '" + next->get_friendly_name() +
                                 "' is neither Softmax nor an int8 requantization of the last layer");
            }
        }
        chain.nodes.push_back(next);
        next = sole_consumer(next->output(0), "FakeQuantize");
    }
    const auto out_cvt = ov::as_type_ptr<ov::op::v0::Convert>(next);
    if (!out_cvt || out_cvt->get_destination_type() != ov::element::i8) {
        throw MatchError("chain does not end with Convert(i8) (found " + std::string(next->get_type_name()) + ")");
    }
    if (out_cvt->get_output_target_inputs(0).empty()) {
        throw MatchError("output Convert has no consumers");
    }
    chain.nodes.push_back(out_cvt);
    chain.last = out_cvt;
    return chain;
}

// ---------------------------------------------------------------------------------------------------------------
// Contract v1 serialization
// ---------------------------------------------------------------------------------------------------------------

std::string fmt_float(float v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%.9g", static_cast<double>(v));
    return buf;
}

std::string quant_json(const QuantParams& q) {
    return "\"scale\":" + fmt_float(q.scale) + ",\"zero_point\":" + std::to_string(q.zero_point);
}

template <typename T>
size_t append_blob(std::vector<uint8_t>& blob, const std::vector<T>& data) {
    constexpr size_t alignment = 64;
    blob.resize((blob.size() + alignment - 1) / alignment * alignment, 0);
    const size_t offset = blob.size();
    const auto* bytes = reinterpret_cast<const uint8_t*>(data.data());
    blob.insert(blob.end(), bytes, bytes + data.size() * sizeof(T));  // little-endian host (x86/ARM)
    return offset;
}

// Contract for an MLP segment: `layers` (possibly empty) applied to an input quantized with (input_size, input_q),
// optionally followed by Softmax.
void serialize_contract(size_t batch,
                        size_t input_size,
                        const QuantParams& input_q,
                        const std::vector<const FcLayer*>& layers,
                        const std::optional<QuantParams>& softmax_q,
                        std::string& json,
                        std::vector<uint8_t>& blob) {
    std::ostringstream js;
    js << R"({"version":1,"kind":"mlp_chain_int8","batch":)" << batch << R"(,"input":{"size":)" << input_size << ','
       << quant_json(input_q) << R"(},"layers":[)";
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto& l = *layers[i];
        const size_t w_off = append_blob(blob, l.weights);
        const size_t s_off = append_blob(blob, l.w_scale);
        const size_t b_off = append_blob(blob, l.bias);
        js << (i ? "," : "") << R"({"in":)" << l.in << R"(,"out":)" << l.out << R"(,"relu":)"
           << (l.relu ? "true" : "false") << R"(,"weights":{"offset":)" << w_off
           << R"(,"dtype":"i8"},"w_scale":{"offset":)" << s_off << R"(,"count":)" << l.w_scale.size()
           << R"(},"bias":{"offset":)" << b_off << R"(},"out_quant":{)" << quant_json(l.out_q)
           << R"(,"qmin":-128,"qmax":127}})";
    }
    js << R"(],"softmax":)";
    if (softmax_q) {
        js << R"({"axis":-1,"beta":1.0,"out":{)" << quant_json(*softmax_q) << "}}";
    } else {
        js << "null";
    }
    const size_t output_size = layers.empty() ? input_size : layers.back()->out;
    js << R"(,"output":{"size":)" << output_size << R"(,"dtype":"i8"}})";
    json = js.str();
}

// ---------------------------------------------------------------------------------------------------------------

std::string chain_summary(const MlpChain& chain) {
    std::string s =
        (chain.batch != 1 ? "B" + std::to_string(chain.batch) + " " : std::string{}) + std::to_string(chain.input_size);
    for (const auto& l : chain.layers) {
        s += "->" + std::to_string(l.out);
    }
    return s + (chain.softmax_q ? "+softmax" : "");
}

// One kernel to build: its contract and the graph nodes it replaces.
struct KernelSpec {
    std::string json;
    std::vector<uint8_t> blob;
    size_t in_size = 0;
    size_t out_size = 0;
    std::string label;  // e.g. "fc0 32->128 relu"
    std::string name;   // friendly name of the AiKernelGenSubgraph op
    ov::NodeVector nodes;
};

std::vector<KernelSpec> make_specs(const MlpChain& chain, Config::AiKernelGenGranularity granularity) {
    std::vector<KernelSpec> specs;
    if (granularity == Config::AiKernelGenGranularity::Stitched) {
        KernelSpec spec;
        std::vector<const FcLayer*> layers;
        for (const auto& l : chain.layers) {
            layers.push_back(&l);
        }
        serialize_contract(chain.batch, chain.input_size, chain.input_q, layers, chain.softmax_q, spec.json, spec.blob);
        spec.in_size = chain.input_size;
        spec.out_size = chain.layers.back().out;
        spec.label = "stitched " + chain_summary(chain);
        spec.name = chain.last->get_friendly_name();
        spec.nodes = chain.nodes;
        specs.push_back(std::move(spec));
        return specs;
    }
    // PER_KERNEL: one kernel per FC (+ReLU, requantization), one for Softmax + output quantization
    size_t node_begin = 0;
    for (size_t i = 0; i < chain.layers.size(); ++i) {
        const auto& l = chain.layers[i];
        const bool last = i + 1 == chain.layers.size();
        KernelSpec spec;
        serialize_contract(chain.batch,
                           l.in,
                           i == 0 ? chain.input_q : chain.layers[i - 1].out_q,
                           {&l},
                           std::nullopt,
                           spec.json,
                           spec.blob);
        spec.in_size = l.in;
        spec.out_size = l.out;
        const auto shape = std::to_string(l.in) + "x" + std::to_string(l.out) + (l.relu ? "_relu" : "");
        spec.label = "fc" + std::to_string(i) + " " + shape;
        spec.name = "aikg_fc" + std::to_string(i) + "_" + shape + "/" + l.name;
        const size_t node_end = (last && !chain.softmax_q) ? chain.nodes.size() : l.node_end;
        spec.nodes.assign(chain.nodes.begin() + node_begin, chain.nodes.begin() + node_end);
        node_begin = node_end;
        specs.push_back(std::move(spec));
    }
    if (chain.softmax_q) {
        const auto& l = chain.layers.back();
        KernelSpec spec;
        serialize_contract(chain.batch, l.out, l.out_q, {}, chain.softmax_q, spec.json, spec.blob);
        spec.in_size = l.out;
        spec.out_size = l.out;
        spec.label = "softmax " + std::to_string(l.out);
        spec.name = "aikg_softmax_" + std::to_string(l.out) + "/" + chain.softmax_name;
        spec.nodes.assign(chain.nodes.begin() + node_begin, chain.nodes.end());
        specs.push_back(std::move(spec));
    }
    return specs;
}

struct KernelBuild {
    fs::path dir;
    std::string key;
    fs::path loaded_so;
    bool cache_hit = false;
};

#if defined(__linux__)
std::vector<std::string> agent_argv(const Bridge& bridge, const fs::path& dir, const Config::AiKernelGenConfig& cfg) {
    auto argv = bridge.build_argv(dir, "agent");
    Bridge::add_agent_args(argv, cfg);
    return argv;
}

// Writes the contract into its cache directory, obtains kernel.so according to the mode and verifies that it loads.
// Throws std::runtime_error on failure.
KernelBuild obtain_kernel(const KernelSpec& spec, const Config::AiKernelGenConfig& cfg, const Bridge& bridge) {
    KernelBuild kb;
    uint64_t h = fnv1a64(spec.blob.data(), spec.blob.size(), fnv1a64(spec.json));
    if (!cfg.requant.empty()) {
        // kernels built with an explicit requant mode must not share a directory with other modes
        h = fnv1a64("requant=" + cfg.requant, h);
    }
    kb.key = hex16(h);
    kb.dir = resolve_cache_dir(cfg) / kb.key;
    const auto& dir = kb.dir;
    std::error_code ec;
    fs::create_directories(dir, ec);
    if (ec) {
        throw std::runtime_error("cannot create " + dir.string() + ": " + ec.message());
    }
    write_file_once(dir / "contract.json", spec.json.data(), spec.json.size());
    write_file_once(dir / "weights.bin", spec.blob.data(), spec.blob.size());

    const fs::path so_path = dir / "kernel.so";
    kb.cache_hit = fs::exists(so_path, ec) && cfg.mode != Mode::Agent;
    if (cfg.mode == Mode::Agent) {
        const int budget = cfg.agentTimeBudgetS > 0 ? cfg.agentTimeBudgetS : default_agent_budget_s;
        log_info("AGENT mode: running the bridge agent synchronously for " + spec.label + " in " + dir.string() +
                 " (log: agent_sync.log)");
        const auto err =
            run_sync(agent_argv(bridge, dir, cfg), bridge.env, dir / "agent_sync.log", budget + agent_timeout_margin_s);
        if (!err.empty()) {
            if (!fs::exists(so_path, ec)) {
                throw std::runtime_error(err);
            }
            log_info("agent build failed (" + err + "), using the existing kernel.so");
        }
    } else if (!kb.cache_hit) {
        auto argv = bridge.build_argv(dir, "template");
        argv.emplace_back("--no-bench");
        const auto err = run_sync(argv, bridge.env, dir / "bridge_template.log", template_timeout_s);
        if (!err.empty()) {
            throw std::runtime_error(err);
        }
    }

    kb.loaded_so = private_kernel_copy(so_path, dir);
    std::string error;
    if (!load_aikg_kernel(kb.loaded_so.string(), 1, error)) {
        throw std::runtime_error(error);
    }
    return kb;
}

// ASYNC mode: one detached agent build per kernel directory (each guarded by its own lock), at most once per directory.
void launch_async_agent(const KernelBuild& kb, const Config::AiKernelGenConfig& cfg, const Bridge& bridge) {
    const auto& dir = kb.dir;
    if (meta_string(dir, "source") == "agent") {
        log_info("ASYNC mode: kernel in " + dir.string() + " is already agent-generated, no new agent run");
        return;
    }
    bool running = false;
    bool finished = false;
    const auto err = spawn_detached(agent_argv(bridge, dir, cfg),
                                    bridge.env,
                                    dir / "agent_async.log",
                                    dir / "agent_async.lock",
                                    dir / "agent_async.pid",
                                    running,
                                    finished);
    if (!err.empty()) {
        log_info("ASYNC mode: could not launch the agent build: " + err);
    } else if (running) {
        log_info("ASYNC mode: an agent build is already running for " + dir.string());
    } else if (finished) {
        log_info("ASYNC mode: a previous agent build for " + dir.string() +
                 " finished without publishing a faster kernel; delete agent_async.log to retry");
    } else {
        log_info("ASYNC mode: launched detached agent build (log: " + (dir / "agent_async.log").string() + ")");
    }
}
#endif

// Builds (if needed) and loads all kernels for `chain`, then replaces the chain. All or nothing: the model is only
// modified once every kernel is available. Throws std::runtime_error on failure.
void tokenize_chain(const MlpChain& chain, const Config::AiKernelGenConfig& cfg) {
#if defined(__linux__)
    const auto t0 = std::chrono::steady_clock::now();
    const bool per_kernel = cfg.granularity == Config::AiKernelGenGranularity::PerKernel;
    const auto specs = make_specs(chain, cfg.granularity);
    const Bridge bridge = make_bridge(cfg);
    std::vector<KernelBuild> builds;
    for (const auto& spec : specs) {
        try {
            builds.push_back(obtain_kernel(spec, cfg, bridge));
        } catch (const std::exception& e) {
            throw std::runtime_error("kernel '" + spec.label + "': " + e.what());
        }
    }
    if (cfg.mode == Mode::Async) {
        for (const auto& kb : builds) {
            launch_async_agent(kb, cfg, bridge);
        }
    }

    ov::Output<ov::Node> cur = chain.nodes.front()->input_value(0);
    std::shared_ptr<ov::Node> op;
    std::string details;
    for (size_t i = 0; i < specs.size(); ++i) {
        const auto& spec = specs[i];
        const auto& kb = builds[i];
        op = std::make_shared<AiKernelGenSubgraph>(ov::OutputVector{cur},
                                                   kb.loaded_so.string(),
                                                   kb.dir.string(),
                                                   kb.key,
                                                   1,
                                                   ov::element::i8,
                                                   std::vector<ov::Shape>{ov::Shape{chain.batch, spec.out_size}});
        op->set_friendly_name(spec.name);
        ov::copy_runtime_info(spec.nodes, op);
        cur = op->output(0);

        const auto source = meta_string(kb.dir, "source");
        const auto requant = meta_string(kb.dir, "requant");
        details += std::string(details.empty() ? "" : "; ") + (per_kernel ? spec.label + ": " : "") +
                   "kernel_dir=" + kb.dir.string() + " source=" + (source.empty() ? "unknown" : source) +
                   " requant=" + (requant.empty() ? "unknown" : requant) + " " +
                   (cfg.mode == Mode::Agent ? "agent-built" : (kb.cache_hit ? "cache-hit" : "built"));
    }
    ov::replace_node(chain.last, op);

    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);
    log_info("mode=" + std::string(mode_name(cfg.mode)) + " granularity=" + (per_kernel ? "PER_KERNEL" : "STITCHED") +
             " MLP " + chain_summary(chain) + " (" + std::to_string(chain.layers.size()) + " FC) -> " +
             std::to_string(specs.size()) + " AiKernelGen kernel(s) in " + std::to_string(ms.count()) +
             " ms: " + details);
#else
    (void)chain;
    (void)cfg;
    throw std::runtime_error("aikernelgen is only supported on Linux");
#endif
}

}  // namespace

bool AiKernelGenTokenization::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(AiKernelGenTokenization);
    if (m_config.mode == Mode::Off) {
        return false;
    }
    if (!ov::op::util::has_op_with_type<ov::op::v0::FakeQuantize>(model)) {
        return false;  // not a quantized model: left to the contract v2 (float) pass
    }
    bool changed = false;
    std::vector<std::string> mismatches;
    for (const auto& param : model->get_parameters()) {
        MlpChain chain;
        try {
            chain = match_chain(param);
        } catch (const MatchError& e) {
            mismatches.emplace_back(e.what());
            continue;
        } catch (const std::exception& e) {
            mismatches.emplace_back(std::string("pattern matching error: ") + e.what());
            continue;
        }
        try {
            tokenize_chain(chain, m_config);
            changed = true;
        } catch (const std::exception& e) {
            log_warning("int8 MLP chain " + chain_summary(chain) + " matched, but " + e.what());
        }
    }
    if (!changed && !mismatches.empty()) {
        std::string reasons;
        for (const auto& m : mismatches) {
            reasons += (reasons.empty() ? "" : "; ") + m;
        }
        log_warning("no int8 MLP chain matched (" + reasons + ")");
    } else if (model->get_parameters().empty()) {
        log_warning("model has no inputs");
    }
    return changed;
}

}  // namespace ov::intel_cpu
