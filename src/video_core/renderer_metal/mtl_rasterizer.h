// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include "video_core/rasterizer_accelerated.h"
#include "video_core/renderer_metal/mtl_pipeline_cache.h"
#include "video_core/renderer_metal/mtl_stream_buffer.h"
#include "video_core/renderer_metal/mtl_texture_runtime.h"

namespace VideoCore {
class CustomTexManager;
class RendererBase;
} // namespace VideoCore

namespace Pica {
struct DisplayTransferConfig;
struct MemoryFillConfig;
struct FramebufferConfig;
} // namespace Pica

namespace Metal {

class Instance;
class Scheduler;

/// Information about a guest framebuffer resolved to a host texture, used by the presenter.
struct ScreenInfo {
    MTL::Texture* texture{}; ///< Non-owning; valid until the next rasterizer call.
    Common::Rectangle<f32> texcoords{0.f, 0.f, 1.f, 1.f};
};

/// Hardware rasterizer. The constructor signature and the RasterizerInterface overrides are
/// the contract used by the tests; everything else is up to the owner.
/// Owner: Agent D (core), Agents E/F (feature sections).
class RasterizerMetal : public VideoCore::RasterizerAccelerated {
public:
    explicit RasterizerMetal(Memory::MemorySystem& memory, Pica::PicaCore& pica,
                             VideoCore::CustomTexManager& custom_tex_manager,
                             VideoCore::RendererBase& renderer, const Instance& instance,
                             Scheduler& scheduler);
    ~RasterizerMetal() override;

    void TickFrame();

    void DrawTriangles() override;
    void FlushAll() override;
    void FlushRegion(PAddr addr, u32 size) override;
    void InvalidateRegion(PAddr addr, u32 size) override;
    void FlushAndInvalidateRegion(PAddr addr, u32 size) override;
    void ClearAll(bool flush) override;
    bool AccelerateDisplayTransfer(const Pica::DisplayTransferConfig& config) override;
    bool AccelerateTextureCopy(const Pica::DisplayTransferConfig& config) override;
    bool AccelerateFill(const Pica::MemoryFillConfig& config) override;
    bool AccelerateDrawBatch(bool is_indexed) override;

    /// Resolves a guest framebuffer to a cached host texture for presentation.
    bool AccelerateDisplay(const Pica::FramebufferConfig& config, PAddr framebuffer_addr,
                           u32 pixel_stride, ScreenInfo& screen_info);

    /// Test hook: direct access to the surface cache.
    [[nodiscard]] RasterizerCache& GetResCache() noexcept {
        return res_cache;
    }

    /// Test hook: number of AccelerateDrawBatch calls that returned true (hardware vertex
    /// shader path). Must be maintained by the implementation.
    [[nodiscard]] u64 GetAcceleratedDrawCount() const noexcept {
        return accelerated_draw_count;
    }

private:
    const Instance& instance;
    Scheduler& scheduler;
    PipelineCache pipeline_cache;
    TextureRuntime runtime;
    RasterizerCache res_cache;
    u64 accelerated_draw_count{};
};

} // namespace Metal
