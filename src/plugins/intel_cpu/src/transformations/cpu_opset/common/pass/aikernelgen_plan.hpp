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
 * @brief aikernelgen contract v2 (generic float models): serialises the model (static shapes, unique friendly names,
 * no FakeQuantize) as OpenVINO IR into <cache>/<key>/ together with request.json, asks the bridge for a plan
 * (`python -m ovaikg plan`), validates plan.json and replaces every planned node group by one AiKernelGenSubgraph
 * (ABI v2, N f32 inputs / M f32 outputs). All or nothing: the model is left untouched (with a "[AIKERNELGEN]"
 * warning on stderr) if anything fails.
 */
class AiKernelGenPlanTokenization : public ov::pass::ModelPass {
public:
    OPENVINO_MODEL_PASS_RTTI("AiKernelGenPlanTokenization");
    AiKernelGenPlanTokenization(Config::AiKernelGenConfig config, ov::element::Type precision, int threads)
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
