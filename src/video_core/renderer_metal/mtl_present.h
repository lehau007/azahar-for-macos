// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <atomic>
#include "common/common_types.h"
#include "video_core/renderer_metal/mtl_common.h"

namespace Frontend {
class EmuWindow;
}

namespace Metal {

class Instance;
class Scheduler;

/// The CAMetalLayer of one emulator window (WindowSystemInfo::render_surface). A window without
/// a layer (headless) is valid: AcquireDrawable() then always returns null.
/// Owner: Agent G.
class PresentWindow {
public:
    /// Pixel format of the drawables (and of every presentation pipeline).
    static constexpr MTL::PixelFormat FORMAT = MTL::PixelFormatBGRA8Unorm;

    explicit PresentWindow(Frontend::EmuWindow& window, const Instance& instance,
                           Scheduler& scheduler);
    ~PresentWindow();

    PresentWindow(const PresentWindow&) = delete;
    PresentWindow& operator=(const PresentWindow&) = delete;

    /// Flags the window surface as changed (new layer or resize). Thread safe: the layer is
    /// re-read from the window on the next AcquireDrawable() on the render thread.
    void NotifySurfaceChanged() noexcept {
        surface_changed.store(true, std::memory_order_release);
    }

    /// True when the window currently has a CAMetalLayer.
    [[nodiscard]] bool HasSurface() noexcept;

    /// Returns the next drawable of the layer with drawableSize = width x height, or null when
    /// there is no layer or no drawable is available. The drawable is autoreleased: the caller
    /// must have an autorelease pool alive until it has been presented.
    [[nodiscard]] CA::MetalDrawable* AcquireDrawable(u32 width, u32 height);

    /// Schedules the presentation of a drawable on the current command buffer. The drawable is
    /// shown once that command buffer is submitted (Scheduler::Flush/Finish).
    void Present(CA::MetalDrawable* drawable);

private:
    /// Re-reads render_surface from the window and configures the layer.
    void UpdateSurface();

private:
    Frontend::EmuWindow& window;
    const Instance& instance;
    Scheduler& scheduler;
    Ref<CA::MetalLayer> layer;
    std::atomic_bool surface_changed{true};
    bool vsync{};
};

} // namespace Metal
