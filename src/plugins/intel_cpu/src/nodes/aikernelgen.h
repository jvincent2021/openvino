// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <string>

#include "graph_context.h"
#include "node.h"
#include "openvino/core/node.hpp"
#include "openvino/core/type/element_type.hpp"
#include "utils/aikernelgen_kernel.hpp"

namespace ov::intel_cpu::node {

/**
 * Executes an externally generated (aikernelgen) kernel.so:
 *  - ABI v1: a whole int8 MLP chain (or one fused layer of it), one i8 input, one i8 output;
 *  - ABI v2: a fused float sub-graph with N f32 inputs and M f32 outputs (plain layouts); the kernel may parallelise
 *    over the stream's own worker threads through the aikg_threads callbacks.
 * Reported implementation type: impl_desc_type::aikernelgen.
 */
class AiKernelGen : public Node {
public:
    AiKernelGen(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context);

    void getSupportedDescriptors() override {}
    void initSupportedPrimitiveDescriptors() override;
    void execute(const dnnl::stream& strm) override;
    void executeDynamicImpl(const dnnl::stream& strm) override;
    bool created() const override;
    bool needPrepareParams() const override {
        return false;
    }

    const std::string& getKernelDir() const {
        return m_kernelDir;
    }

    static bool isSupportedOperation(const std::shared_ptr<const ov::Node>& op, std::string& errorMessage) noexcept;

private:
    std::shared_ptr<AiKgKernel> m_kernel;
    std::string m_kernelDir;
    std::vector<ov::element::Type> m_inputPrecisions;
    std::vector<ov::element::Type> m_outputPrecisions;
};

}  // namespace ov::intel_cpu::node
