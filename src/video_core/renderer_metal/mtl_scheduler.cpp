// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// STUB (Phase 0). Owner: Agent A.

#include "video_core/renderer_metal/mtl_instance.h"
#include "video_core/renderer_metal/mtl_scheduler.h"

namespace Metal {

Scheduler::Scheduler(const Instance& instance_) : instance{instance_} {}

Scheduler::~Scheduler() = default;

MTL::CommandBuffer* Scheduler::GetCommandBuffer() {
    return nullptr;
}

MTL::BlitCommandEncoder* Scheduler::GetBlitEncoder() {
    return nullptr;
}

MTL::ComputeCommandEncoder* Scheduler::GetComputeEncoder() {
    return nullptr;
}

MTL::RenderCommandEncoder* Scheduler::GetRenderEncoder(MTL::RenderPassDescriptor*) {
    return nullptr;
}

void Scheduler::EndEncoding() {}

void Scheduler::Flush() {}

void Scheduler::Finish() {}

void Scheduler::Wait(u64) {}

bool Scheduler::IsFree(u64) const {
    return false;
}

} // namespace Metal
