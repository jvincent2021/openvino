// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "aikernelgen_plan.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <map>
#include <memory>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "openvino/cc/pass/itt.hpp"
#include "openvino/core/model.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/rt_info.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/constant.hpp"
#include "openvino/op/convert.hpp"
#include "openvino/op/fake_quantize.hpp"
#include "openvino/op/parameter.hpp"
#include "openvino/op/result.hpp"
#include "openvino/pass/serialize.hpp"
#include "transformations/cpu_opset/common/op/aikernelgen_subgraph.hpp"
#include "transformations/rt_info/fused_names_attribute.hpp"
#include "transformations/utils/utils.hpp"
#include "utils/aikernelgen_bridge.hpp"
#include "utils/aikernelgen_kernel.hpp"
#include "utils/general_utils.h"

namespace ov::intel_cpu {

namespace {

using namespace aikg;
using Mode = Config::AiKernelGenMode;
using json = nlohmann::json;

class PlanError : public std::runtime_error {
    using std::runtime_error::runtime_error;
};

bool is_boundary_node(const std::shared_ptr<ov::Node>& node) {
    return ov::is_type_any_of<ov::op::v0::Parameter, ov::op::v0::Result, ov::op::v0::Constant>(node);
}

// Friendly names identify nodes in the plan. Names that were never set explicitly default to "<Type>_<global id>",
// which depends on how many nodes the process created before, so they are replaced by deterministic topological names
// (keeps the cache key stable across processes); remaining duplicates get a deterministic suffix.
// "<Type>_<number>" is the pattern of ov::Node::get_name(); such names are also copied into friendly names by
// frontends/transformations (e.g. a folded "Reshape_9409" constant) and depend on how many nodes the process
// created before. Returns the "<Type>" prefix if the name has that form.
std::optional<std::string> generated_name_prefix(const std::string& name) {
    const auto pos = name.rfind('_');
    if (pos == std::string::npos || pos == 0 || pos + 1 == name.size() ||
        std::isalpha(static_cast<unsigned char>(name[0])) == 0) {
        return std::nullopt;
    }
    const auto all = [&](size_t b, size_t e, auto pred) {
        return std::all_of(name.begin() + b, name.begin() + e, [&](char c) {
            return pred(static_cast<unsigned char>(c)) != 0;
        });
    };
    if (!all(0,
             pos,
             [](unsigned char c) {
                 return std::isalnum(c);
             }) ||
        !all(pos + 1, name.size(), [](unsigned char c) {
            return std::isdigit(c);
        })) {
        return std::nullopt;
    }
    return name.substr(0, pos);
}

class NameNormalizer {
public:
    void apply(const std::vector<std::shared_ptr<ov::Node>>& ops) {
        std::unordered_map<std::string, size_t> count;
        for (const auto& op : ops) {
            ++count[op->get_friendly_name()];
        }
        std::unordered_set<std::string> used;
        for (const auto& op : ops) {
            used.insert(op->get_friendly_name());
        }
        std::unordered_set<std::string> kept;
        size_t idx = 0;
        for (const auto& op : ops) {
            const auto name = op->get_friendly_name();
            const auto prefix =
                name == op->get_name() ? std::optional<std::string>(op->get_type_name()) : generated_name_prefix(name);
            if (!prefix && kept.insert(name).second) {
                ++idx;
                continue;
            }
            const std::string base = (prefix ? *prefix : name) + "_aikg" + std::to_string(idx);
            std::string candidate = base;
            for (size_t k = 1; used.count(candidate) != 0; ++k) {
                candidate = base + "_" + std::to_string(k);
            }
            used.insert(candidate);
            kept.insert(candidate);
            m_renamed.emplace_back(op, name);
            op->set_friendly_name(candidate);
            ++idx;
        }
    }
    void revert() {
        for (auto& [op, name] : m_renamed) {
            op->set_friendly_name(name);
        }
        m_renamed.clear();
    }
    size_t renamed() const {
        return m_renamed.size();
    }

private:
    std::vector<std::pair<std::shared_ptr<ov::Node>, std::string>> m_renamed;
};

const char* precision_name(const ov::element::Type& precision) {
    if (precision == ov::element::bf16) {
        return "bf16";
    }
    if (precision == ov::element::f16) {
        return "f16";
    }
    return "f32";
}

void check_preconditions(const std::shared_ptr<ov::Model>& model, const std::vector<std::shared_ptr<ov::Node>>& ops) {
    for (const auto& op : ops) {
        for (const auto& out : op->outputs()) {
            if (out.get_partial_shape().is_dynamic()) {
                throw PlanError("dynamic shape " + out.get_partial_shape().to_string() + " at '" +
                                op->get_friendly_name() + "' (only static shapes are supported)");
            }
        }
    }
    for (const auto& param : model->get_parameters()) {
        if (param->get_element_type() != ov::element::f32) {
            throw PlanError("input '" + param->get_friendly_name() + "' is " +
                            param->get_element_type().get_type_name() + " (only f32 model inputs are supported)");
        }
    }
    for (const auto& res : model->get_results()) {
        if (res->get_input_element_type(0) != ov::element::f32) {
            throw PlanError("output '" + res->get_friendly_name() + "' is " +
                            res->get_input_element_type(0).get_type_name() + " (only f32 model outputs are supported)");
        }
    }
}

struct Request {
    std::string xml;
    std::string bin;
    std::string request;
    std::string key;
    fs::path dir;
};

Request write_request(const std::shared_ptr<ov::Model>& model,
                      const Config::AiKernelGenConfig& cfg,
                      const ov::element::Type& precision,
                      int threads) {
    Request r;
    {
        // serialise a clone: ov::pass::Serialize must not touch the live model; no fp16 compression is applied
        // (that only happens in ov::save_model / the compress_to_fp16 path)
        const auto clone = model->clone();
        // plugin-internal, host dependent hints written by the streams calculation; not part of the model
        clone->get_rt_info().erase("intel_cpu_hints_config");
        // fused_names may contain process dependent generated names; it is debug information only
        for (const auto& op : clone->get_ops()) {
            op->get_rt_info().erase(ov::FusedNames::get_type_info_static());
        }
        std::stringstream xml;
        std::stringstream bin;
        ov::pass::Serialize(xml, bin).run_on_model(clone);
        r.xml = xml.str();
        r.bin = bin.str();
    }
    const bool per_kernel = cfg.granularity == Config::AiKernelGenGranularity::PerKernel;
    r.request = std::string(R"({"version":2,"precision":")") + precision_name(precision) + R"(","granularity":")" +
                (per_kernel ? "per_kernel" : "stitched") + R"(","threads":)" + std::to_string(threads) +
                R"(,"mode":")" + (cfg.mode == Mode::Template ? "template" : "agent") + "\"}";
    r.key = hex16(fnv1a64(r.request, fnv1a64(r.bin, fnv1a64(r.xml))));
    r.dir = resolve_cache_dir(cfg) / r.key;
    std::error_code ec;
    fs::create_directories(r.dir, ec);
    if (ec) {
        throw std::runtime_error("cannot create " + r.dir.string() + ": " + ec.message());
    }
    write_file_once(r.dir / "model.xml", r.xml.data(), r.xml.size());
    write_file_once(r.dir / "model.bin", r.bin.data(), r.bin.size());
    write_file_once(r.dir / "request.json", r.request.data(), r.request.size());
    return r;
}

// ---------------------------------------------------------------------------------------------------------------
// plan.json
// ---------------------------------------------------------------------------------------------------------------

struct PlanTensor {
    std::shared_ptr<ov::Node> node;
    size_t port = 0;
    ov::Shape shape;
    ov::element::Type type = ov::element::f32;  // kernel boundary type
};

struct PlanKernel {
    std::string name;
    fs::path dir;
    fs::path so;
    std::vector<std::shared_ptr<ov::Node>> covered;
    std::vector<PlanTensor> inputs;
    std::vector<PlanTensor> outputs;
    fs::path loaded_so;
    std::string source;
};

struct Plan {
    std::vector<PlanKernel> kernels;
    size_t uncovered_listed = 0;
};

template <typename T>
T get_field(const json& j, const char* field, const std::string& where) {
    if (!j.is_object() || !j.contains(field)) {
        throw PlanError(where + ": missing field '" + field + "'");
    }
    try {
        return j.at(field).get<T>();
    } catch (const std::exception& e) {
        throw PlanError(where + ": bad field '" + field + "': " + e.what());
    }
}

using NodeMap = std::unordered_map<std::string, std::shared_ptr<ov::Node>>;

std::shared_ptr<ov::Node> lookup(const NodeMap& nodes, const std::string& name, const std::string& where) {
    const auto it = nodes.find(name);
    if (it == nodes.end()) {
        throw PlanError(where + ": unknown node '" + name + "'");
    }
    return it->second;
}

PlanTensor parse_tensor(const json& j, const NodeMap& nodes, const std::string& where) {
    PlanTensor t;
    t.node = lookup(nodes, get_field<std::string>(j, "node", where), where);
    const auto port = get_field<int64_t>(j, "port", where);
    if (port < 0 || static_cast<size_t>(port) >= t.node->get_output_size()) {
        throw PlanError(where + ": node '" + t.node->get_friendly_name() + "' has no output port " +
                        std::to_string(port));
    }
    t.port = static_cast<size_t>(port);
    for (const auto d : get_field<std::vector<int64_t>>(j, "shape", where)) {
        if (d < 0) {
            throw PlanError(where + ": negative dimension");
        }
        t.shape.push_back(static_cast<size_t>(d));
    }
    const auto& live = t.node->output(t.port);
    if (t.shape != live.get_shape()) {
        throw PlanError(where + ": shape " + t.shape.to_string() + " of '" + t.node->get_friendly_name() + ":" +
                        std::to_string(t.port) + "' does not match the model (" + live.get_shape().to_string() + ")");
    }
    if (!ov::intel_cpu::any_of(live.get_element_type(), ov::element::f32, ov::element::f16, ov::element::bf16)) {
        throw PlanError(where + ": tensor '" + t.node->get_friendly_name() + ":" + std::to_string(t.port) + "' is " +
                        live.get_element_type().get_type_name() + ", not a float tensor");
    }
    // f32, or the f16/bf16 type the tensor already has in the (precision-converted) IR: no Convert is needed then
    const auto dtype = get_field<std::string>(j, "dtype", where);
    if (dtype != "f32" && dtype != live.get_element_type().get_type_name()) {
        throw PlanError(where + ": kernel boundary dtype '" + dtype + "' is neither f32 nor the tensor's type (" +
                        live.get_element_type().get_type_name() + ")");
    }
    t.type = ov::element::Type(dtype);
    return t;
}

using TensorKey = std::pair<const ov::Node*, size_t>;

// Replacing each group by one node must keep the graph acyclic: Kahn's algorithm on the contracted graph.
void check_acyclic(const std::vector<std::shared_ptr<ov::Node>>& ops,
                   const std::unordered_map<const ov::Node*, size_t>& group_of) {
    std::unordered_map<const ov::Node*, size_t> id;
    size_t n = 0;
    std::map<size_t, size_t> group_id;
    for (const auto& op : ops) {
        const auto g = group_of.find(op.get());
        if (g == group_of.end()) {
            id[op.get()] = n++;
        } else {
            auto [it, inserted] = group_id.emplace(g->second, n);
            if (inserted) {
                ++n;
            }
            id[op.get()] = it->second;
        }
    }
    std::vector<std::set<size_t>> succ(n);
    std::vector<size_t> indeg(n, 0);
    for (const auto& op : ops) {
        const size_t dst = id.at(op.get());
        for (const auto& in : op->input_values()) {
            const size_t src = id.at(in.get_node());
            if (src != dst && succ[src].insert(dst).second) {
                ++indeg[dst];
            }
        }
    }
    std::vector<size_t> ready;
    for (size_t i = 0; i < n; ++i) {
        if (indeg[i] == 0) {
            ready.push_back(i);
        }
    }
    size_t visited = 0;
    while (!ready.empty()) {
        const size_t v = ready.back();
        ready.pop_back();
        ++visited;
        for (const auto s : succ[v]) {
            if (--indeg[s] == 0) {
                ready.push_back(s);
            }
        }
    }
    if (visited != n) {
        throw PlanError("replacing the planned groups would create a cycle (a group is not convex)");
    }
}

Plan read_plan(const fs::path& dir,
               const std::vector<std::shared_ptr<ov::Node>>& ops,
               const Config::AiKernelGenConfig& cfg,
               const ov::element::Type& precision,
               int threads) {
    std::string text;
    if (!read_file(dir / "plan.json", text)) {
        throw PlanError("no plan.json in " + dir.string());
    }
    json j;
    try {
        j = json::parse(text);
    } catch (const std::exception& e) {
        throw PlanError(std::string("plan.json is not valid JSON: ") + e.what());
    }
    const std::string where = "plan.json";
    if (get_field<int64_t>(j, "version", where) != 2 || get_field<int64_t>(j, "abi", where) != 2) {
        throw PlanError("plan.json: version/abi is not 2");
    }
    const bool per_kernel = cfg.granularity == Config::AiKernelGenGranularity::PerKernel;
    if (get_field<std::string>(j, "precision", where) != precision_name(precision) ||
        get_field<std::string>(j, "granularity", where) != (per_kernel ? "per_kernel" : "stitched") ||
        get_field<int64_t>(j, "threads", where) != threads) {
        throw PlanError("plan.json: precision/granularity/threads do not match request.json");
    }

    NodeMap nodes;
    for (const auto& op : ops) {
        nodes.emplace(op->get_friendly_name(), op);
    }
    const auto& jk = j.contains("kernels") ? j.at("kernels") : json();
    if (!jk.is_array() || jk.empty()) {
        throw PlanError("plan.json: 'kernels' must be a non-empty array");
    }

    Plan plan;
    std::unordered_map<const ov::Node*, size_t> group_of;
    std::set<std::string> kernel_names;
    for (size_t k = 0; k < jk.size(); ++k) {
        const auto& jkernel = jk[k];
        PlanKernel pk;
        pk.name = get_field<std::string>(jkernel, "name", "kernels[" + std::to_string(k) + "]");
        const std::string kw = "kernel '" + pk.name + "'";
        if (pk.name.empty() || !kernel_names.insert(pk.name).second) {
            throw PlanError(kw + ": empty or duplicate kernel name");
        }
        pk.dir = get_field<std::string>(jkernel, "dir", kw);
        if (!pk.dir.is_absolute()) {
            throw PlanError(kw + ": dir is not absolute");
        }
        pk.so = pk.dir / get_field<std::string>(jkernel, "so", kw);
        for (const auto& name : get_field<std::vector<std::string>>(jkernel, "covered", kw)) {
            const auto node = lookup(nodes, name, kw + " covered");
            if (ov::is_type_any_of<ov::op::v0::Parameter, ov::op::v0::Result>(node)) {
                throw PlanError(kw + ": Parameter/Result '" + name + "' cannot be covered");
            }
            if (!group_of.emplace(node.get(), k).second) {
                throw PlanError(kw + ": node '" + name + "' is covered twice (groups must be disjoint)");
            }
            pk.covered.push_back(node);
        }
        if (pk.covered.empty()) {
            throw PlanError(kw + ": covers no node");
        }
        if (!jkernel.contains("inputs") || !jkernel.at("inputs").is_array() || !jkernel.contains("outputs") ||
            !jkernel.at("outputs").is_array() || jkernel.at("outputs").empty()) {
            throw PlanError(kw + ": 'inputs' / 'outputs' must be arrays (at least one output)");
        }
        for (size_t i = 0; i < jkernel.at("inputs").size(); ++i) {
            pk.inputs.push_back(
                parse_tensor(jkernel.at("inputs")[i], nodes, kw + " inputs[" + std::to_string(i) + "]"));
        }
        for (size_t i = 0; i < jkernel.at("outputs").size(); ++i) {
            pk.outputs.push_back(
                parse_tensor(jkernel.at("outputs")[i], nodes, kw + " outputs[" + std::to_string(i) + "]"));
        }
        plan.kernels.push_back(std::move(pk));
    }

    // Constants feeding only covered nodes of one group are implicitly covered (baked into the kernel).
    for (const auto& op : ops) {
        if (!ov::is_type<ov::op::v0::Constant>(op) || group_of.count(op.get()) != 0) {
            continue;
        }
        std::set<size_t> groups;
        bool outside = false;
        for (const auto& consumer : op->get_output_target_inputs(0)) {
            const auto g = group_of.find(consumer.get_node());
            if (g == group_of.end()) {
                outside = true;
            } else {
                groups.insert(g->second);
            }
        }
        if (!outside && groups.size() == 1) {
            group_of.emplace(op.get(), *groups.begin());
        }
    }

    // Boundary tensors of each group must be exactly the ones listed (in any order; the plan order is the ABI order).
    for (size_t k = 0; k < plan.kernels.size(); ++k) {
        auto& pk = plan.kernels[k];
        const std::string kw = "kernel '" + pk.name + "'";
        std::set<TensorKey> required_in;
        std::set<TensorKey> feeding;
        std::set<TensorKey> required_out;
        for (const auto& node : pk.covered) {
            for (const auto& in : node->input_values()) {
                const auto g = group_of.find(in.get_node());
                if (g != group_of.end() && g->second == k) {
                    continue;
                }
                const TensorKey key{in.get_node(), in.get_index()};
                feeding.insert(key);
                if (!ov::is_type<ov::op::v0::Constant>(in.get_node())) {
                    required_in.insert(key);
                }
            }
            for (const auto& out : node->outputs()) {
                for (const auto& consumer : out.get_target_inputs()) {
                    const auto g = group_of.find(consumer.get_node());
                    if (g == group_of.end() || g->second != k) {
                        required_out.insert({node.get(), out.get_index()});
                    }
                }
            }
        }
        std::set<TensorKey> listed_in;
        for (const auto& t : pk.inputs) {
            const TensorKey key{t.node.get(), t.port};
            if (feeding.count(key) == 0) {
                throw PlanError(kw + ": input '" + t.node->get_friendly_name() + ":" + std::to_string(t.port) +
                                "' does not feed the group from outside");
            }
            if (!listed_in.insert(key).second) {
                throw PlanError(kw + ": duplicate input '" + t.node->get_friendly_name() + "'");
            }
        }
        for (const auto& key : required_in) {
            if (listed_in.count(key) == 0) {
                throw PlanError(kw + ": external input '" + key.first->get_friendly_name() + ":" +
                                std::to_string(key.second) + "' is not listed in 'inputs'");
            }
        }
        std::set<TensorKey> listed_out;
        for (const auto& t : pk.outputs) {
            const TensorKey key{t.node.get(), t.port};
            if (required_out.count(key) == 0) {
                throw PlanError(kw + ": output '" + t.node->get_friendly_name() + ":" + std::to_string(t.port) +
                                "' is not a covered tensor consumed outside the group");
            }
            if (!listed_out.insert(key).second) {
                throw PlanError(kw + ": duplicate output '" + t.node->get_friendly_name() + "'");
            }
        }
        if (listed_out.size() != required_out.size()) {
            for (const auto& key : required_out) {
                if (listed_out.count(key) == 0) {
                    throw PlanError(kw + ": tensor '" + key.first->get_friendly_name() + ":" +
                                    std::to_string(key.second) +
                                    "' is consumed outside the group but not in 'outputs'");
                }
            }
        }
    }

    if (!per_kernel) {
        if (plan.kernels.size() != 1) {
            throw PlanError("stitched plan must contain exactly one kernel");
        }
        for (const auto& op : ops) {
            if (!is_boundary_node(op) && group_of.count(op.get()) == 0) {
                throw PlanError("stitched plan does not cover '" + op->get_friendly_name() + "'");
            }
        }
    }
    if (j.contains("uncovered")) {
        if (!j.at("uncovered").is_array()) {
            throw PlanError("plan.json: 'uncovered' must be an array");
        }
        for (const auto& u : j.at("uncovered")) {
            const auto node = lookup(nodes, u.is_string() ? u.get<std::string>() : std::string("?"), "uncovered");
            if (group_of.count(node.get()) != 0) {
                throw PlanError("node '" + node->get_friendly_name() + "' is listed as uncovered but is covered");
            }
            ++plan.uncovered_listed;
        }
        if (!per_kernel && plan.uncovered_listed != 0) {
            throw PlanError("stitched plan must have an empty 'uncovered' list");
        }
    }
    check_acyclic(ops, group_of);

    for (auto& pk : plan.kernels) {
        try {
            pk.loaded_so = private_kernel_copy(pk.so, pk.dir);
        } catch (const std::exception& e) {
            throw PlanError("kernel '" + pk.name + "': " + e.what());
        }
        std::string error;
        if (!load_aikg_kernel(pk.loaded_so.string(), 2, error)) {
            throw PlanError("kernel '" + pk.name + "': " + error);
        }
        pk.source = meta_string(pk.dir, "source");
    }
    return plan;
}

// All kernels of an existing plan.json are present: a template (re)build would be a no-op.
bool plan_complete(const fs::path& dir) {
    std::string text;
    if (!read_file(dir / "plan.json", text)) {
        return false;
    }
    try {
        const auto j = json::parse(text);
        if (!j.contains("kernels") || !j.at("kernels").is_array() || j.at("kernels").empty()) {
            return false;
        }
        std::error_code ec;
        for (const auto& k : j.at("kernels")) {
            if (!fs::exists(fs::path(k.at("dir").get<std::string>()) / k.at("so").get<std::string>(), ec)) {
                return false;
            }
        }
        return true;
    } catch (const std::exception&) {
        return false;
    }
}

std::vector<std::string> agent_plan_argv(const Bridge& bridge,
                                         const fs::path& dir,
                                         const Config::AiKernelGenConfig& cfg) {
    auto argv = bridge.plan_argv(dir, "agent");
    Bridge::add_agent_args(argv, cfg);
    return argv;
}

// Obtains a plan.json in `dir` according to the mode; returns true on a cache hit (bridge not invoked).
bool obtain_plan(const fs::path& dir, const Config::AiKernelGenConfig& cfg, const Bridge& bridge) {
    std::error_code ec;
    if (cfg.mode == Mode::Agent) {
        const int budget = cfg.agentTimeBudgetS > 0 ? cfg.agentTimeBudgetS : default_agent_budget_s;
        log_info("AGENT mode: running the bridge agent synchronously in " + dir.string() + " (log: agent_sync.log)");
        const auto err = run_sync(agent_plan_argv(bridge, dir, cfg),
                                  bridge.env,
                                  dir / "agent_sync.log",
                                  budget + agent_timeout_margin_s);
        if (!err.empty()) {
            if (!plan_complete(dir)) {
                throw std::runtime_error(err);
            }
            log_info("agent plan failed (" + err + "), using the existing plan.json");
        }
        return false;
    }
    if (plan_complete(dir)) {
        return true;
    }
    auto argv = bridge.plan_argv(dir, "template");
    argv.emplace_back("--no-bench");
    const auto err = run_sync(argv, bridge.env, dir / "bridge_plan_template.log", template_timeout_s);
    if (!err.empty()) {
        throw std::runtime_error(err);
    }
    return false;
}

void launch_async_agent(const fs::path& dir, const Config::AiKernelGenConfig& cfg, const Bridge& bridge) {
    bool running = false;
    bool finished = false;
    const auto err = spawn_detached(agent_plan_argv(bridge, dir, cfg),
                                    bridge.env,
                                    dir / "agent_async.log",
                                    dir / "agent_async.lock",
                                    dir / "agent_async.pid",
                                    running,
                                    finished);
    if (!err.empty()) {
        log_info("ASYNC mode: could not launch the agent plan: " + err);
    } else if (running) {
        log_info("ASYNC mode: an agent plan is already running for " + dir.string());
    } else if (finished) {
        log_info("ASYNC mode: an agent plan already ran for " + dir.string() + " (delete agent_async.log to retry)");
    } else {
        log_info("ASYNC mode: launched detached agent plan (log: " + (dir / "agent_async.log").string() + ")");
    }
}

ov::Output<ov::Node> to_type(const ov::Output<ov::Node>& src, const ov::element::Type& type, const std::string& name) {
    if (src.get_element_type() == type) {
        return src;
    }
    auto cvt = std::make_shared<ov::op::v0::Convert>(src, type);
    cvt->set_friendly_name(name);
    return cvt->output(0);
}

// Replaces every planned group by an AiKernelGenSubgraph. All ops are created before the graph is rewired, so a
// failure while creating them leaves the model untouched.
void apply_plan(const Plan& plan, const std::string& key) {
    struct Built {
        std::shared_ptr<AiKernelGenSubgraph> op;
        std::vector<ov::Output<ov::Node>> outs;  // per plan output, converted back to the live element type
    };
    std::vector<Built> built;
    std::unordered_map<const ov::Node*, size_t> group_of;
    for (size_t k = 0; k < plan.kernels.size(); ++k) {
        const auto& pk = plan.kernels[k];
        for (const auto& n : pk.covered) {
            group_of.emplace(n.get(), k);
        }
        const std::string name = "aikg_" + pk.name;
        ov::OutputVector inputs;
        std::vector<ov::element::Type> port_types;
        for (size_t i = 0; i < pk.inputs.size(); ++i) {
            const auto& t = pk.inputs[i];
            inputs.push_back(to_type(t.node->output(t.port), t.type, name + "/in" + std::to_string(i)));
            port_types.push_back(t.type);
        }
        std::vector<ov::Shape> shapes;
        for (const auto& t : pk.outputs) {
            shapes.push_back(t.shape);
            port_types.push_back(t.type);
        }
        Built b;
        b.op = std::make_shared<AiKernelGenSubgraph>(inputs,
                                                     pk.loaded_so.string(),
                                                     pk.dir.string(),
                                                     key,
                                                     2,
                                                     ov::element::f32,
                                                     shapes,
                                                     port_types);
        b.op->set_friendly_name(name);
        ov::NodeVector covered(pk.covered.begin(), pk.covered.end());
        ov::copy_runtime_info(covered, b.op);
        for (size_t j = 0; j < pk.outputs.size(); ++j) {
            const auto& t = pk.outputs[j];
            b.outs.push_back(
                to_type(b.op->output(j), t.node->get_output_element_type(t.port), name + "/out" + std::to_string(j)));
        }
        built.push_back(std::move(b));
    }
    for (size_t k = 0; k < plan.kernels.size(); ++k) {
        const auto& pk = plan.kernels[k];
        for (size_t j = 0; j < pk.outputs.size(); ++j) {
            const auto live = pk.outputs[j].node->output(pk.outputs[j].port);
            const auto& repl = built[k].outs[j];
            for (auto consumer : live.get_target_inputs()) {
                const auto g = group_of.find(consumer.get_node());
                if (g != group_of.end() && g->second == k) {
                    continue;
                }
                if (consumer.get_node() == repl.get_node()) {
                    continue;  // the Convert inserted after this kernel's own output
                }
                consumer.replace_source_output(repl);
            }
            repl.get_tensor().add_names(live.get_tensor().get_names());
        }
    }
}

}  // namespace

bool AiKernelGenPlanTokenization::run_on_model(const std::shared_ptr<ov::Model>& model) {
    RUN_ON_MODEL_SCOPE(AiKernelGenPlanTokenization);
    if (m_config.mode == Mode::Off || ov::op::util::has_op_with_type<ov::op::v0::FakeQuantize>(model) ||
        ov::op::util::has_op_with_type<AiKernelGenSubgraph>(model)) {
        return false;
    }
    // dynamic or stateful models (LLMs) are handled by contract v3 after the CPU opset conversion
    if (model->is_dynamic() || !model->get_variables().empty()) {
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const bool per_kernel = m_config.granularity == Config::AiKernelGenGranularity::PerKernel;
    const int threads = std::max(1, m_threads);
    NameNormalizer names;
    std::string where = "contract v2 request";
    try {
#if !defined(__linux__)
        throw std::runtime_error("aikernelgen is only supported on Linux");
#endif
        auto ops = model->get_ordered_ops();
        check_preconditions(model, ops);
        names.apply(ops);
        const auto req = write_request(model, m_config, m_precision, threads);
        where = "request " + req.dir.string();
        const Bridge bridge = make_bridge(m_config);
        const bool cache_hit = obtain_plan(req.dir, m_config, bridge);
        const auto plan = read_plan(req.dir, ops, m_config, m_precision, threads);
        size_t covered = 0;
        for (const auto& pk : plan.kernels) {
            covered += pk.covered.size();
        }
        apply_plan(plan, req.key);
        model->validate_nodes_and_infer_types();
        if (m_config.mode == Mode::Async) {
            launch_async_agent(req.dir, m_config, bridge);
        }

        size_t uncovered = 0;
        for (const auto& op : model->get_ordered_ops()) {
            if (!is_boundary_node(op) && !ov::is_type<AiKernelGenSubgraph>(op) &&
                op->get_friendly_name().rfind("aikg_", 0) != 0) {
                ++uncovered;
            }
        }
        std::string details;
        for (const auto& pk : plan.kernels) {
            details += (details.empty() ? "" : "; ") + pk.name + ": dir=" + pk.dir.string() +
                       " source=" + (pk.source.empty() ? "unknown" : pk.source);
        }
        const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t0);
        log_info("v2 mode=" + std::string(mode_name(m_config.mode)) + " granularity=" +
                 (per_kernel ? "PER_KERNEL" : "STITCHED") + " precision=" + precision_name(m_precision) +
                 " threads=" + std::to_string(threads) + " request=" + req.dir.string() + " (" +
                 (cache_hit ? "cache-hit" : (m_config.mode == Mode::Agent ? "agent-built" : "built")) + ") -> " +
                 std::to_string(plan.kernels.size()) + " AiKernelGen kernel(s), " + std::to_string(covered) +
                 " covered / " + std::to_string(uncovered) + " uncovered node(s)" +
                 (names.renamed() ? ", " + std::to_string(names.renamed()) + " node(s) renamed" : std::string{}) +
                 " in " + std::to_string(ms.count()) + " ms: " + details);
        return true;
    } catch (const std::exception& e) {
        names.revert();
        log_warning("float model (" + where + "): " + e.what());
    }
    return false;
}

}  // namespace ov::intel_cpu
