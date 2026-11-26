// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// STUB (Phase 0). Owner: Agent B.

#include "video_core/renderer_metal/mtl_blit_helper.h"

namespace Metal {

BlitHelper::BlitHelper(const Instance& instance_, Scheduler& scheduler_)
    : instance{instance_}, scheduler{scheduler_} {}

BlitHelper::~BlitHelper() = default;

} // namespace Metal
