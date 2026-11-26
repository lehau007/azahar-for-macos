// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// Owner: Agent D (core), Agents E/F (feature sections).
// Phase 0 implemented only the RasterizerCache forwarding (identical to the Vulkan backend);
// drawing is still a stub.

#include "video_core/pica/pica_core.h"
#include "video_core/renderer_metal/mtl_instance.h"
#include "video_core/renderer_metal/mtl_rasterizer.h"
#include "video_core/renderer_metal/mtl_scheduler.h"

namespace Metal {

RasterizerMetal::RasterizerMetal(Memory::MemorySystem& memory, Pica::PicaCore& pica,
                                 VideoCore::CustomTexManager& custom_tex_manager,
                                 VideoCore::RendererBase& renderer, const Instance& instance_,
                                 Scheduler& scheduler_)
    : RasterizerAccelerated{memory, pica}, instance{instance_}, scheduler{scheduler_},
      pipeline_cache{instance, scheduler}, runtime{instance, scheduler},
      res_cache{memory, custom_tex_manager, runtime, regs, renderer} {}

RasterizerMetal::~RasterizerMetal() = default;

void RasterizerMetal::TickFrame() {}

void RasterizerMetal::DrawTriangles() {
    vertex_batch.clear();
}

void RasterizerMetal::FlushAll() {
    res_cache.FlushAll();
}

void RasterizerMetal::FlushRegion(PAddr addr, u32 size) {
    res_cache.FlushRegion(addr, size);
}

void RasterizerMetal::InvalidateRegion(PAddr addr, u32 size) {
    res_cache.InvalidateRegion(addr, size);
}

void RasterizerMetal::FlushAndInvalidateRegion(PAddr addr, u32 size) {
    res_cache.FlushRegion(addr, size);
    res_cache.InvalidateRegion(addr, size);
}

void RasterizerMetal::ClearAll(bool flush) {
    res_cache.ClearAll(flush);
}

bool RasterizerMetal::AccelerateDisplayTransfer(const Pica::DisplayTransferConfig& config) {
    return res_cache.AccelerateDisplayTransfer(config);
}

bool RasterizerMetal::AccelerateTextureCopy(const Pica::DisplayTransferConfig& config) {
    return res_cache.AccelerateTextureCopy(config);
}

bool RasterizerMetal::AccelerateFill(const Pica::MemoryFillConfig& config) {
    return res_cache.AccelerateFill(config);
}

bool RasterizerMetal::AccelerateDrawBatch(bool) {
    return false;
}

bool RasterizerMetal::AccelerateDisplay(const Pica::FramebufferConfig&, PAddr, u32, ScreenInfo&) {
    return false;
}

} // namespace Metal
