// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "aikernelgen_subgraph.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "openvino/core/attribute_visitor.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/shape.hpp"
#include "openvino/core/type/element_type.hpp"
#include "transformations/itt.hpp"

namespace ov::intel_cpu {

AiKernelGenSubgraph::AiKernelGenSubgraph(const ov::OutputVector& inputs,
                                         std::string kernel_so,
                                         std::string kernel_dir,
                                         std::string key,
                                         int64_t abi,
                                         ov::element::Type element_type,
                                         const std::vector<ov::Shape>& output_shapes,
                                         const std::vector<ov::element::Type>& port_types)
    : Op(inputs),
      m_kernel_so(std::move(kernel_so)),
      m_kernel_dir(std::move(kernel_dir)),
      m_key(std::move(key)),
      m_abi(abi),
      m_element_type(element_type) {
    for (const auto& shape : output_shapes) {
        m_output_ranks.push_back(static_cast<int64_t>(shape.size()));
        for (const auto d : shape) {
            m_output_dims.push_back(static_cast<int64_t>(d));
        }
    }
    for (const auto& type : port_types) {
        m_port_types.push_back(type.get_type_name());
    }
    constructor_validate_and_infer_types();
}

std::vector<ov::Shape> AiKernelGenSubgraph::get_output_shapes() const {
    std::vector<ov::Shape> shapes;
    size_t pos = 0;
    for (const auto rank : m_output_ranks) {
        OPENVINO_ASSERT(rank >= 0 && pos + static_cast<size_t>(rank) <= m_output_dims.size(),
                        "AiKernelGenSubgraph: inconsistent output shape attributes");
        ov::Shape shape;
        for (int64_t i = 0; i < rank; ++i) {
            shape.push_back(static_cast<size_t>(m_output_dims[pos++]));
        }
        shapes.push_back(std::move(shape));
    }
    return shapes;
}

std::vector<ov::element::Type> AiKernelGenSubgraph::get_port_types() const {
    std::vector<ov::element::Type> types;
    for (const auto& name : m_port_types) {
        types.emplace_back(name);
    }
    return types;
}

ov::element::Type AiKernelGenSubgraph::get_input_type(size_t i) const {
    return m_port_types.empty() ? m_element_type : ov::element::Type(m_port_types.at(i));
}

ov::element::Type AiKernelGenSubgraph::get_output_type(size_t i) const {
    return m_port_types.empty() ? m_element_type : ov::element::Type(m_port_types.at(get_input_size() + i));
}

std::shared_ptr<ov::Node> AiKernelGenSubgraph::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    INTERNAL_OP_SCOPE(AiKernelGenSubgraph_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    return std::make_shared<AiKernelGenSubgraph>(new_args,
                                                 m_kernel_so,
                                                 m_kernel_dir,
                                                 m_key,
                                                 m_abi,
                                                 m_element_type,
                                                 get_output_shapes(),
                                                 get_port_types());
}

bool AiKernelGenSubgraph::visit_attributes(ov::AttributeVisitor& visitor) {
    INTERNAL_OP_SCOPE(AiKernelGenSubgraph_visit_attributes);
    visitor.on_attribute("kernel_so", m_kernel_so);
    visitor.on_attribute("kernel_dir", m_kernel_dir);
    visitor.on_attribute("key", m_key);
    visitor.on_attribute("abi", m_abi);
    visitor.on_attribute("element_type", m_element_type);
    visitor.on_attribute("output_ranks", m_output_ranks);
    visitor.on_attribute("output_dims", m_output_dims);
    visitor.on_attribute("port_types", m_port_types);
    return true;
}

void AiKernelGenSubgraph::validate_and_infer_types() {
    INTERNAL_OP_SCOPE(AiKernelGenSubgraph_validate_and_infer_types);
    NODE_VALIDATION_CHECK(this, m_abi == 1 || m_abi == 2, "Unsupported kernel ABI ", m_abi);
    const auto shapes = get_output_shapes();
    NODE_VALIDATION_CHECK(this, !shapes.empty(), "At least one output is required");
    NODE_VALIDATION_CHECK(this,
                          m_port_types.empty() || m_port_types.size() == get_input_size() + shapes.size(),
                          "port_types must list every input and output");
    if (m_abi == 1) {
        NODE_VALIDATION_CHECK(this,
                              get_input_size() == 1 && shapes.size() == 1 && m_element_type == ov::element::i8,
                              "ABI v1 kernels have exactly one i8 input and one i8 output");
    }
    for (size_t i = 0; i < get_input_size(); ++i) {
        NODE_VALIDATION_CHECK(this,
                              get_input_element_type(i) == get_input_type(i),
                              "Input ",
                              i,
                              " must be ",
                              get_input_type(i),
                              ", got ",
                              get_input_element_type(i));
        NODE_VALIDATION_CHECK(this,
                              get_input_partial_shape(i).is_static(),
                              "Input ",
                              i,
                              " must have a static shape, got ",
                              get_input_partial_shape(i));
    }
    for (size_t i = 0; i < shapes.size(); ++i) {
        set_output_type(i, get_output_type(i), shapes[i]);
    }
}

}  // namespace ov::intel_cpu
