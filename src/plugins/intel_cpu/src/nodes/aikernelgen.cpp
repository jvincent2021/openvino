// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#include "aikernelgen.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <oneapi/dnnl/dnnl_common.hpp>
#include <string>
#include <unordered_map>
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
#include "transformations/cpu_opset/common/op/aikernelgen_fc.hpp"
#include "transformations/cpu_opset/common/op/aikernelgen_subgraph.hpp"
#include "utils/aikernelgen_kernel.hpp"

namespace ov::intel_cpu::node {

bool AiKernelGen::isSupportedOperation(const std::shared_ptr<const ov::Node>& op, std::string& errorMessage) noexcept {
    try {
        if (!ov::as_type_ptr<const AiKernelGenSubgraph>(op) && !ov::as_type_ptr<const AiKernelGenFC>(op)) {
            errorMessage = "Only AiKernelGenSubgraph / AiKernelGenFC from CPU internal opset are supported";
            return false;
        }
    } catch (...) {
        return false;
    }
    return true;
}

namespace {

// ABI v3: [..., K] -> [..., N]
class FCKernelShapeInfer : public ShapeInferEmptyPads {
public:
    explicit FCKernelShapeInfer(size_t n) : m_n(n) {}

    Result infer(const std::vector<std::reference_wrapper<const VectorDims>>& input_shapes,
                 [[maybe_unused]] const std::unordered_map<size_t, MemoryPtr>& data_dependency) override {
        VectorDims dims = input_shapes[0].get();
        dims.back() = m_n;
        return {{std::move(dims)}, ShapeInferStatus::success};
    }

    [[nodiscard]] port_mask_t get_port_mask() const override {
        return EMPTY_PORT_MASK;
    }

private:
    size_t m_n;
};

class AiKernelGenShapeInferFactory : public ShapeInferFactory {
public:
    explicit AiKernelGenShapeInferFactory(std::shared_ptr<ov::Node> op) : m_op(std::move(op)) {}

    [[nodiscard]] ShapeInferPtr makeShapeInfer() const override {
        if (ov::is_type<const AiKernelGenFC>(m_op)) {
            return std::make_shared<FCKernelShapeInfer>(m_op->get_input_shape(1)[0]);
        }
        return NgraphShapeInferFactory(m_op).makeShapeInfer();
    }

private:
    std::shared_ptr<ov::Node> m_op;
};

}  // namespace

AiKernelGen::AiKernelGen(const std::shared_ptr<ov::Node>& op, const GraphContext::CPtr& context)
    : Node(op, context, AiKernelGenShapeInferFactory(op)) {
    std::string errorMessage;
    if (!isSupportedOperation(op, errorMessage)) {
        OPENVINO_THROW_NOT_IMPLEMENTED(errorMessage);
    }
    if (const auto fc = ov::as_type_ptr<const AiKernelGenFC>(op)) {
        const auto& attrs = fc->get_attrs();
        m_fc = true;
        m_kernelDir = attrs.kernel_dir;
        m_fcThreads = static_cast<int>(attrs.threads);
        m_biasPort = fc->bias_port();
        m_scalePort = fc->scale_port();
        m_zpPort = fc->zp_port();
        m_inputPrecisions.push_back(attrs.x_type);
        for (size_t i = 1; i < fc->get_input_size(); ++i) {
            m_inputPrecisions.push_back(fc->get_input_element_type(i));
        }
        m_outputPrecisions.push_back(attrs.y_type);
        // one dlopen per kernel file, shared by every node of the same signature
        std::string error;
        m_kernel = load_aikg_kernel_shared(attrs.kernel_so, 3, error);
        if (!m_kernel) {
            CPU_NODE_THROW(error);
        }
        // reported as layer type "AiKernelGen" (like the stock "FullyConnected" it replaces)
        setTypeStr("AiKernelGen");
        return;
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

AiKernelGen::~AiKernelGen() {
    if (m_fcHandle != nullptr) {
        m_kernel->release(m_fcHandle);
    }
}

void AiKernelGen::createPrimitive() {
    if (m_fc && m_fcHandle == nullptr) {
        const auto describe = [this](int port) {
            aikg_const c{nullptr, {0, 0, 0, 0}, 0, AIKG_DT_NONE};
            if (port < 0) {
                return c;
            }
            const auto& mem = getSrcMemoryAtPort(port);
            const auto& dims = mem->getStaticDims();
            CPU_NODE_ASSERT(dims.size() <= 4, "constant input ", port, " has rank ", dims.size());
            c.data = mem->getData();
            c.ndim = static_cast<int>(dims.size());
            for (size_t i = 0; i < dims.size(); ++i) {
                c.dims[i] = static_cast<int64_t>(dims[i]);
            }
            c.dtype = aikg_dtype_code(mem->getPrecision());
            return c;
        };
        const aikg_fc_consts consts{describe(1), describe(m_scalePort), describe(m_zpPort), describe(m_biasPort)};
        int64_t extra = 0;
        m_fcHandle = m_kernel->prepare(&consts, m_fcThreads, &extra);
        CPU_NODE_ASSERT(m_fcHandle != nullptr, "aikg_prepare failed (kernel ", m_kernelDir, ")");
        m_extraBytes = extra;
    }
    Node::createPrimitive();
}

void AiKernelGen::execute([[maybe_unused]] const dnnl::stream& strm) {
    if (m_fc) {
        const auto& dims = getSrcMemoryAtPort(0)->getStaticDims();
        int64_t rows = 1;
        for (size_t i = 0; i + 1 < dims.size(); ++i) {
            rows *= static_cast<int64_t>(dims[i]);
        }
        if (rows == 0) {
            return;
        }
        const aikg_threads thr{std::max(1, parallel_get_max_threads()), nullptr, &aikg_parallel_for};
        m_kernel->run3(m_fcHandle, getSrcDataAtPort(0), rows, getDstDataAtPort(0), &thr);
        return;
    }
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
