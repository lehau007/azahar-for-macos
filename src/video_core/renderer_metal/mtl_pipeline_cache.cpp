// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// STUB (Phase 0). Owner: Agent C.

#include "video_core/renderer_metal/mtl_pipeline_cache.h"

namespace Metal {

PipelineCache::PipelineCache(const Instance& instance_, Scheduler& scheduler_)
    : instance{instance_}, scheduler{scheduler_} {}

PipelineCache::~PipelineCache() = default;

} // namespace Metal
