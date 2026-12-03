// Copyright (C) 2018-2026 Intel Corporation
// SPDX-License-Identifier: Apache-2.0
//

#pragma once

#include <memory>
#include <utility>

#include "config.h"
#include "openvino/core/model.hpp"
#include "openvino/core/type/element_type.hpp"
#include "openvino/pass/pass.hpp"

namespace ov::intel_cpu {

/**
 * @brief aikernelgen contract v3 (LLM / dynamic or stateful models): runs after the CPU specific opset conversion and
 * replaces every internal FullyConnected / FullyConnectedCompressed node with constant weights (and constant bias,
 * decompression scale and zero point) by an AiKernelGenFC node (kernel ABI v3). One kernel is built per distinct
 * signature (<cache>/v3/<key>/signature.json, `python -m ovaikg kernel3`) and shared by all nodes of that signature.
 * All or nothing: the model is left untouched (with a "[AIKERNELGEN]" warning on stderr) if any kernel fails.
 */
class AiKernelGenFCTokenization : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("AiKernelGenFCTokenization");
    AiKernelGenFCTokenization(Config::AiKernelGenConfig config, ov::element::Type precision, int threads)
        : m_config(std::move(config)),
          m_precision(precision),
          m_threads(threads) {}

    bool run_on_model(const std::shared_ptr<ov::Model>& model) override;

private:
    Config::AiKernelGenConfig m_config;
    ov::element::Type m_precision;
    int m_threads;
};

}  // namespace ov::intel_cpu
