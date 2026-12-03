// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
#include <memory>
#include <string>

#include "openvino/core/attribute_visitor.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/node_output.hpp"
#include "openvino/core/node_vector.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/op/op.hpp"

namespace ov::intel_cpu {

/**
 * A FullyConnected node executed by an externally generated kernel (aikernelgen contract v3, kernel ABI v3).
 * Inputs: X [..., K] (dynamic leading dims), W Constant [N, K], then the optional Constants bias [N],
 * decompression scale and decompression zero point, in this order and present as flagged by has_bias / has_scale /
 * has_zp. Output: [..., N] of `output_type` (the element type of the replaced node).
 * x_type / y_type are the kernel's activation / output precisions at run time (after the inference precision
 * enforcement of the CPU graph, e.g. bf16 for an f32 tensor under a bf16 hint); the constants are passed to the kernel
 * by pointer in their own element types.
 */
class AiKernelGenFC : public ov::op::Op {
public:
    OPENVINO_OP("AiKernelGenFC", "cpu_plugin_opset");

    struct Attributes {
        std::string kernel_so;
        std::string kernel_dir;
        std::string key;
        ov::element::Type x_type = ov::element::f32;
        ov::element::Type y_type = ov::element::f32;
        ov::element::Type output_type = ov::element::f32;
        bool has_bias = false;
        bool has_scale = false;
        bool has_zp = false;
        int64_t threads = 1;
    };

    AiKernelGenFC() = default;
    AiKernelGenFC(const ov::OutputVector& inputs, Attributes attrs);

    std::shared_ptr<ov::Node> clone_with_new_inputs(const ov::OutputVector& new_args) const override;
    bool visit_attributes(ov::AttributeVisitor& visitor) override;
    void validate_and_infer_types() override;

    const Attributes& get_attrs() const {
        return m_attrs;
    }
    // input port of the optional constants, or -1 if absent
    int bias_port() const;
    int scale_port() const;
    int zp_port() const;

private:
    Attributes m_attrs;
};

}  // namespace ov::intel_cpu
