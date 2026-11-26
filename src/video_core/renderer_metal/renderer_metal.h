// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <memory>
#include "video_core/renderer_base.h"
#include "video_core/renderer_metal/mtl_instance.h"
#include "video_core/renderer_metal/mtl_rasterizer.h"
#include "video_core/renderer_metal/mtl_scheduler.h"

namespace Core {
class System;
}

namespace Memory {
class MemorySystem;
}

namespace Pica {
class PicaCore;
}

namespace Metal {

/// Presents the emulated screens to the CAMetalLayer given in the window's WindowSystemInfo
/// (render_surface). When render_surface is null the renderer runs headless: it renders into
/// an offscreen texture and only screenshots are produced.
/// Owner: Agent G.
class RendererMetal : public VideoCore::RendererBase {
public:
    /// Production constructor: takes memory and custom textures from `system`.
    explicit RendererMetal(Core::System& system, Pica::PicaCore& pica, Frontend::EmuWindow& window,
                           Frontend::EmuWindow* secondary_window);

    /// Injection constructor for tests (system need not be powered on; system.perf_stats must
    /// be set if SwapBuffers() is called).
    explicit RendererMetal(Core::System& system, Memory::MemorySystem& memory,
                           Pica::PicaCore& pica, VideoCore::CustomTexManager& custom_tex_manager,
                           Frontend::EmuWindow& window, Frontend::EmuWindow* secondary_window);

    ~RendererMetal() override;

    [[nodiscard]] VideoCore::RasterizerInterface* Rasterizer() override {
        return &rasterizer;
    }

    void NotifySurfaceChanged(bool second) override;

    /// PresentFrame() followed by RendererBase::EndFrame().
    void SwapBuffers() override;

    /// Everything SwapBuffers() does except the frame bookkeeping in EndFrame() (which needs a
    /// powered-on System): latch the LCD framebuffers (PrepareRendertarget equivalent), service
    /// a pending screenshot request synchronously (the callback has been invoked when this
    /// returns), and present to the CAMetalLayer when there is one. Called directly by tests.
    ///
    /// Screenshot contract (same as the Vulkan backend): settings.screenshot_bits receives
    /// layout.width * layout.height pixels, 4 bytes each in B, G, R, A order, row 0 = top of
    /// the layout; the callback argument is false (rows are not flipped).
    void PresentFrame();
    void TryPresent(int timeout_ms, bool is_secondary) override {}

private:
    Memory::MemorySystem& memory;
    Pica::PicaCore& pica;
    Instance instance;
    Scheduler scheduler;
    RasterizerMetal rasterizer;
};

} // namespace Metal
