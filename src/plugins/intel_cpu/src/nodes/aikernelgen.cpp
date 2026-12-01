// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "aikernelgen.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <string>
#include <vector>

#include "cpu_types.h"
#include "graph_context.h"
#include "memory_desc/cpu_memory_desc.h"
#include "node.h"
#include "onednn/iml_type_mapper.h"
#include "openvino/core/except.hpp"
#include "openvino/core/node.hpp"
#include "openvino/core/parallel.hpp"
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
    for (size_t i = 0; i < aikg->get_input_size(); ++i) {
        m_inputPrecisions.push_back(aikg->get_input_type(i));
    }
    for (size_t i = 0; i < aikg->get_output_size(); ++i) {
        m_outputPrecisions.push_back(aikg->get_output_type(i));
    }
    // Each node holds its own reference to the library, so later on-disk replacements of the kernel do not affect it.
    std::string error;
    m_kernel = load_aikg_kernel(aikg->get_kernel_so(), static_cast<int>(aikg->get_abi()), error);
    if (!m_kernel) {
        CPU_NODE_THROW(error);
    }
    // the kernel boundary precision is part of the kernel ABI: no bf16/f16 enforcement on this node
    keepOriginalPrecision = true;
}

void AiKernelGen::initSupportedPrimitiveDescriptors() {
    if (!supportedPrimitiveDescriptors.empty()) {
        return;
    }
    std::vector<PortConfigurator> inputs;
    for (const auto& precision : m_inputPrecisions) {
        inputs.emplace_back(LayoutType::ncsp, precision);
    }
    std::vector<PortConfigurator> outputs;
    for (const auto& precision : m_outputPrecisions) {
        outputs.emplace_back(LayoutType::ncsp, precision);
    }
    addSupportedPrimDesc(inputs, outputs, impl_desc_type::aikernelgen);
}

namespace {

// aikg_threads::parallel_for on top of the plugin threading: the calling stream's TBB arena (or OMP team), i.e. the
// same pinned workers that all other CPU nodes of this stream use.
void aikg_parallel_for([[maybe_unused]] void* pool, int n, void (*fn)(int i, void* arg), void* arg) {
    if (n <= 0) {
        return;
    }
    ov::parallel_nt_static(n, [&](const int ithr, [[maybe_unused]] const int nthr) {
        fn(ithr, arg);
    });
}

}  // namespace

void AiKernelGen::execute([[maybe_unused]] const dnnl::stream& strm) {
    if (m_kernel->abi == 1) {
        m_kernel->run(getSrcDataAtPortAs<const int8_t>(0), getDstDataAtPortAs<int8_t>(0));
        return;
    }
    const size_t n_in = getOriginalInputsNumber();
    const size_t n_out = getOriginalOutputsNumber();
    constexpr size_t small = 8;
    const void* in_small[small];
    void* out_small[small];
    std::vector<const void*> in_vec;
    std::vector<void*> out_vec;
    const void** in_ptrs = in_small;
    void** out_ptrs = out_small;
    if (n_in > small) {
        in_vec.resize(n_in);
        in_ptrs = in_vec.data();
    }
    if (n_out > small) {
        out_vec.resize(n_out);
        out_ptrs = out_vec.data();
    }
    for (size_t i = 0; i < n_in; ++i) {
        in_ptrs[i] = getSrcDataAtPort(i);
    }
    for (size_t i = 0; i < n_out; ++i) {
        out_ptrs[i] = getDstDataAtPort(i);
    }
    const aikg_threads thr{std::max(1, parallel_get_max_threads()), nullptr, &aikg_parallel_for};
    m_kernel->run2(in_ptrs, out_ptrs, &thr);
}

void AiKernelGen::executeDynamicImpl(const dnnl::stream& strm) {
    execute(strm);
}

bool AiKernelGen::created() const {
    return getType() == Type::AiKernelGen;
}

}  // namespace ov::intel_cpu::node
