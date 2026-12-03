// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "aikernelgen_fc.hpp"

#include <cstddef>
#include <memory>
#include <utility>

#include "openvino/core/attribute_visitor.hpp"
#include "openvino/core/except.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/partial_shape.hpp"
#include "openvino/core/type/element_type.hpp"
#include "transformations/itt.hpp"

namespace ov::intel_cpu {

AiKernelGenFC::AiKernelGenFC(const ov::OutputVector& inputs, Attributes attrs) : Op(inputs), m_attrs(std::move(attrs)) {
    constructor_validate_and_infer_types();
}

int AiKernelGenFC::bias_port() const {
    return m_attrs.has_bias ? 2 : -1;
}

int AiKernelGenFC::scale_port() const {
    return m_attrs.has_scale ? 2 + static_cast<int>(m_attrs.has_bias) : -1;
}

int AiKernelGenFC::zp_port() const {
    return m_attrs.has_zp ? 2 + static_cast<int>(m_attrs.has_bias) + static_cast<int>(m_attrs.has_scale) : -1;
}

std::shared_ptr<ov::Node> AiKernelGenFC::clone_with_new_inputs(const ov::OutputVector& new_args) const {
    INTERNAL_OP_SCOPE(AiKernelGenFC_clone_with_new_inputs);
    check_new_args_count(this, new_args);
    return std::make_shared<AiKernelGenFC>(new_args, m_attrs);
}

bool AiKernelGenFC::visit_attributes(ov::AttributeVisitor& visitor) {
    INTERNAL_OP_SCOPE(AiKernelGenFC_visit_attributes);
    visitor.on_attribute("kernel_so", m_attrs.kernel_so);
    visitor.on_attribute("kernel_dir", m_attrs.kernel_dir);
    visitor.on_attribute("key", m_attrs.key);
    visitor.on_attribute("x_type", m_attrs.x_type);
    visitor.on_attribute("y_type", m_attrs.y_type);
    visitor.on_attribute("output_type", m_attrs.output_type);
    visitor.on_attribute("has_bias", m_attrs.has_bias);
    visitor.on_attribute("has_scale", m_attrs.has_scale);
    visitor.on_attribute("has_zp", m_attrs.has_zp);
    visitor.on_attribute("threads", m_attrs.threads);
    return true;
}

void AiKernelGenFC::validate_and_infer_types() {
    INTERNAL_OP_SCOPE(AiKernelGenFC_validate_and_infer_types);
    const size_t expected = 2 + static_cast<size_t>(m_attrs.has_bias) + static_cast<size_t>(m_attrs.has_scale) +
                            static_cast<size_t>(m_attrs.has_zp);
    NODE_VALIDATION_CHECK(this, get_input_size() == expected, "Expected ", expected, " inputs, got ", get_input_size());
    const auto& w_shape = get_input_partial_shape(1);
    NODE_VALIDATION_CHECK(this,
                          w_shape.is_static() && w_shape.size() == 2,
                          "Weights must have a static [N, K] shape, got ",
                          w_shape);
    const auto& x_shape = get_input_partial_shape(0);
    NODE_VALIDATION_CHECK(this, x_shape.rank().is_static() && x_shape.size() >= 1, "Input must have a static rank");
    NODE_VALIDATION_CHECK(this,
                          x_shape[x_shape.size() - 1].compatible(w_shape[1]),
                          "Input last dimension ",
                          x_shape[x_shape.size() - 1],
                          " does not match K = ",
                          w_shape[1]);
    auto y_shape = x_shape;
    y_shape[y_shape.size() - 1] = w_shape[0];
    set_output_type(0, m_attrs.output_type, y_shape);
}

}  // namespace ov::intel_cpu
