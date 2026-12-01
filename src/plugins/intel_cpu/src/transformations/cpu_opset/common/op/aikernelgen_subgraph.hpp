// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "openvino/core/attribute_visitor.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/op.hpp"

namespace ov::intel_cpu {

/**
 * A group of nodes replaced by an externally generated kernel (aikernelgen).
 *  - abi 1 (contract v1, int8 MLP chain): one i8 input [B, K], one i8 output [B, N],
 *    kernel.so implements `void aikg_run(const int8_t*, int8_t*)`.
 *  - abi 2 (contract v2, float plan): N inputs / M outputs of `element_type` (f32), static shapes of any rank,
 *    kernel.so implements `void aikg_run2(const void* const*, void* const*, const aikg_threads*)`.
 *    `port_types` optionally overrides the element type per port (inputs first, then outputs), e.g. f16 boundary
 *    tensors of a kernel planned on an f16-converted graph.
 * kernel_so is the (private copy of the) shared library, kernel_dir the aikernelgen kernel directory.
 */
class AiKernelGenSubgraph : public ov::op::Op {
public:
    OPENVINO_OP("AiKernelGenSubgraph", "cpu_plugin_opset");

    AiKernelGenSubgraph() = default;
    AiKernelGenSubgraph(const ov::OutputVector& inputs,
                        std::string kernel_so,
                        std::string kernel_dir,
                        std::string key,
                        int64_t abi,
                        ov::element::Type element_type,
                        const std::vector<ov::Shape>& output_shapes,
                        const std::vector<ov::element::Type>& port_types = {});

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;
    bool visit_attributes(ov::AttributeVisitor& visitor) override;
    void validate_and_infer_types() override;

    const std::string& get_kernel_so() const {
        return m_kernel_so;
    }
    const std::string& get_kernel_dir() const {
        return m_kernel_dir;
    }
    const std::string& get_key() const {
        return m_key;
    }
    int64_t get_abi() const {
        return m_abi;
    }
    const ov::element::Type& get_kernel_element_type() const {
        return m_element_type;
    }
    std::vector<ov::Shape> get_output_shapes() const;
    std::vector<ov::element::Type> get_port_types() const;
    ov::element::Type get_input_type(size_t i) const;
    ov::element::Type get_output_type(size_t i) const;

private:
    std::string m_kernel_so;
    std::string m_kernel_dir;
    std::string m_key;
    int64_t m_abi = 1;
    ov::element::Type m_element_type = ov::element::i8;
    // output shapes, flattened: ranks + concatenated dims (AttributeVisitor friendly)
    std::vector<int64_t> m_output_ranks;
    std::vector<int64_t> m_output_dims;
    // per-port element type names (inputs, then outputs); empty: every port is m_element_type
    std::vector<std::string> m_port_types;
};

}  // namespace ov::intel_cpu
