// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include "video_core/renderer_metal/mtl_common.h"
#include "video_core/shader/generator/profile.h"

namespace Metal {

class Instance;
class Scheduler;

/// Caches compiled shaders (MTL::Function), render pipeline states and depth-stencil states.
/// Owner: Agent C. The public API beyond the constructor is designed by Agent C and consumed by
/// the rasterizer (Agent D).
class PipelineCache {
public:
    explicit PipelineCache(const Instance& instance, Scheduler& scheduler);
    ~PipelineCache();

    PipelineCache(const PipelineCache&) = delete;
    PipelineCache& operator=(const PipelineCache&) = delete;

    [[nodiscard]] const Pica::Shader::Profile& GetProfile() const noexcept {
        return profile;
    }

private:
    const Instance& instance;
    Scheduler& scheduler;
    Pica::Shader::Profile profile{};
};

} // namespace Metal
