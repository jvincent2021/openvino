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
#include "openvino/op/op.hpp"

namespace ov::intel_cpu {

/**
 * A whole int8 MLP chain replaced by an externally generated kernel (aikernelgen, contract/ABI v1).
 * Input: i8 [1, input_size]. Output: i8 [1, output_size].
 * kernel_so is the shared library implementing `void aikg_run(const int8_t*, int8_t*)`,
 * kernel_dir is the aikernelgen kernel directory (contract.json, weights.bin, meta.json).
 */
class AiKernelGenSubgraph : public ov::op::Op {
public:
    OPENVINO_OP("AiKernelGenSubgraph", "cpu_plugin_opset");

    AiKernelGenSubgraph() = default;
    AiKernelGenSubgraph(const ov::Output<Node>& input,
                        std::string kernel_so,
                        std::string kernel_dir,
                        std::string key,
                        int64_t input_size,
                        int64_t output_size);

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
    int64_t get_input_size() const {
        return m_input_size;
    }
    int64_t get_output_size() const {
        return m_output_size;
    }

private:
    std::string m_kernel_so;
    std::string m_kernel_dir;
    std::string m_key;
    int64_t m_input_size = 0;
    int64_t m_output_size = 0;
};

}  // namespace ov::intel_cpu
