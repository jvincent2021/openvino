// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "aikernelgen.h"

#include <cstdint>
#include <memory>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <string>

#include "cpu_types.h"
#include "graph_context.h"
#include "memory_desc/cpu_memory_desc.h"
#include "node.h"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/type.hpp"
#include "openvino/core/type/element_type.hpp"
#include "shape_inference/shape_inference_cpu.hpp"
#include "transformations/cpu_opset/common/op/aikernelgen_subgraph.hpp"
#include "utils/aikernelgen_kernel.hpp"

namespace ov::intel_cpu::node {

bool AiKernelGen::isSupportedOperation(const std::shared_ptr<const ov::Node>& op, std::string& errorMessage) noexcept {
    try {
        if (!ov::as_type_ptr<const AiKernelGenSubgraph>(op)) {
            errorMessage = "Only AiKernelGenSubgraph from CPU internal opset is supported";
            return false;
        }
    } catch (...) {
        return false;
    }
    return true;
}

AiKernelGen::AiKernelGen(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context)
    : Node(op, context, NgraphShapeInferFactory(op)) {
    std::string errorMessage;
    if (!isSupportedOperation(op, errorMessage)) {
        OPENVINO_THROW_NOT_IMPLEMENTED(errorMessage);
    }
    const auto aikg = ov::as_type_ptr<const AiKernelGenSubgraph>(op);
    m_kernelDir = aikg->get_kernel_dir();
    // Each node holds its own reference to the library, so later on-disk replacements of the kernel do not affect it.
    std::string error;
    m_kernel = load_aikg_kernel(aikg->get_kernel_so(), error);
    if (!m_kernel) {
        CPU_NODE_THROW(error);
    }
}

void AiKernelGen::initSupportedPrimitiveDescriptors() {
    if (!supportedPrimitiveDescriptors.empty()) {
        return;
    }
    addSupportedPrimDesc({{LayoutType::ncsp, ov::element::i8}},
                         {{LayoutType::ncsp, ov::element::i8}},
                         impl_desc_type::aikernelgen);
}

void AiKernelGen::execute([[maybe_unused]] const dnnl::stream& strm) {
    m_kernel->run(getSrcDataAtPortAs<const int8_t>(0), getDstDataAtPortAs<int8_t>(0));
}

void AiKernelGen::executeDynamicImpl(const dnnl::stream& strm) {
    execute(strm);
}

bool AiKernelGen::created() const {
    return getType() == Type::AiKernelGen;
}

}  // namespace ov::intel_cpu::node
