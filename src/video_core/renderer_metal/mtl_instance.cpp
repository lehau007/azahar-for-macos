// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// STUB (Phase 0). Owner: Agent A.

#include "common/logging/log.h"
#include "video_core/renderer_metal/mtl_instance.h"

namespace Metal {

Instance::Instance() {
    LOG_CRITICAL(Render, "Metal::Instance is a stub");
}

Instance::~Instance() = default;

std::string Instance::GetDeviceName() const {
    return {};
}

bool Instance::IsAppleSilicon() const {
    return false;
}

bool Instance::SupportsFramebufferFetch() const {
    return false;
}

bool Instance::SupportsRasterOrderGroups() const {
    return false;
}

bool Instance::SupportsTextureAtomics() const {
    return false;
}

u32 Instance::GetBufferOffsetAlignment() const {
    return 256;
}

} // namespace Metal
