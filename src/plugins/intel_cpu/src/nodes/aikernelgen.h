// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <cstdint>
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
 *    over the stream's own worker threads through the aikg_threads callbacks;
 *  - ABI v3: one FullyConnected (AiKernelGenFC) with a dynamic activation [..., K] -> [..., N]; the weight / bias /
 *    decompression Constants stay node inputs owned by OpenVINO and are handed to aikg_prepare by pointer once.
 * Reported implementation type: impl_desc_type::aikernelgen.
 */
class AiKernelGen : public Node {
public:
    AiKernelGen(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context);
    ~AiKernelGen() override;

    void getSupportedDescriptors() override {}
    void initSupportedPrimitiveDescriptors() override;
    void createPrimitive() override;
    void execute(const dnnl::stream& strm) override;
    void executeDynamicImpl(const dnnl::stream& strm) override;
    bool created() const override;
    bool needPrepareParams() const override {
        return false;
    }

    const std::string& getKernelDir() const {
        return m_kernelDir;
    }
    // ABI v3 FullyConnected kernel: executed in the inference precision like FullyConnected
    bool isFullyConnectedKernel() const {
        return m_fc;
    }
    // bytes the ABI v3 kernel reported to have allocated in aikg_prepare
    int64_t getExtraBytes() const {
        return m_extraBytes;
    }

    static bool isSupportedOperation(const std::shared_ptr<const ov::Node>& op, std::string& errorMessage) noexcept;

private:
    std::shared_ptr<AiKgKernel> m_kernel;
    std::string m_kernelDir;
    std::vector<ov::element::Type> m_inputPrecisions;
    std::vector<ov::element::Type> m_outputPrecisions;
    // ABI v3
    bool m_fc = false;
    int m_fcThreads = 1;
    int m_biasPort = -1;
    int m_scalePort = -1;
    int m_zpPort = -1;
    void* m_fcHandle = nullptr;
    int64_t m_extraBytes = 0;
};

}  // namespace ov::intel_cpu::node
