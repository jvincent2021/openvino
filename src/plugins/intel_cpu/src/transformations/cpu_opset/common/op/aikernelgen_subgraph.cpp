// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "aikernelgen_subgraph.hpp"

#include <cstdint>
#include <memory>
#include <string>
#include <utility>

#include "openvino/core/attribute_visitor.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/type/element_type.hpp"
#include "transformations/itt.hpp"

namespace ov::intel_cpu {

AiKernelGenSubgraph::AiKernelGenSubgraph(const ov::Output<Node>& input,
                                         std::string kernel_so,
                                         std::string kernel_dir,
                                         std::string key,
                                         int64_t input_size,
                                         int64_t output_size)
    : Op({input}),
      m_kernel_so(std::move(kernel_so)),
      m_kernel_dir(std::move(kernel_dir)),
      m_key(std::move(key)),
      m_input_size(input_size),
      m_output_size(output_size) {
    validate_and_infer_types();
}

std::shared_ptr<ov::Node> AiKernelGenSubgraph::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    INTERNAL_OP_SCOPE(AiKernelGenSubgraph_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    return std::make_shared<AiKernelGenSubgraph>(new_args.at(0),
                                                 m_kernel_so,
                                                 m_kernel_dir,
                                                 m_key,
                                                 m_input_size,
                                                 m_output_size);
}

bool AiKernelGenSubgraph::visit_attributes(ov::AttributeVisitor& visitor) {
    INTERNAL_OP_SCOPE(AiKernelGenSubgraph_visit_attributes);
    visitor.on_attribute("kernel_so", m_kernel_so);
    visitor.on_attribute("kernel_dir", m_kernel_dir);
    visitor.on_attribute("key", m_key);
    visitor.on_attribute("input_size", m_input_size);
    visitor.on_attribute("output_size", m_output_size);
    return true;
}

void AiKernelGenSubgraph::validate_and_infer_types() {
    INTERNAL_OP_SCOPE(AiKernelGenSubgraph_validate_and_infer_types);
    NODE_VALIDATION_CHECK(this,
                          get_input_element_type(0) == ov::element::i8,
                          "Input must be i8, got ",
                          get_input_element_type(0));
    NODE_VALIDATION_CHECK(this, m_input_size > 0 && m_output_size > 0, "input/output sizes must be positive");
    const auto expected_in = ov::PartialShape{1, m_input_size};
    NODE_VALIDATION_CHECK(this,
                          get_input_partial_shape(0).compatible(expected_in),
                          "Input shape must be ",
                          expected_in,
                          ", got ",
                          get_input_partial_shape(0));
    set_output_type(0, ov::element::i8, ov::PartialShape{1, m_output_size});
}

}  // namespace ov::intel_cpu
