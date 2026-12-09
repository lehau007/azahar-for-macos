// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <memory>
#include <vector>
#include "common/math_util.h"
#include "common/settings.h"
#include "common/vector_math.h"
#include "video_core/renderer_base.h"
#include "video_core/renderer_metal/mtl_instance.h"
#include "video_core/renderer_metal/mtl_present.h"
#include "video_core/renderer_metal/mtl_rasterizer.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/renderer_metal/mtl_stream_buffer.h"

namespace Core {
class System;
}

namespace Memory {
class MemorySystem;
}

namespace Pica {
class PicaCore;
struct FramebufferConfig;
} // namespace Pica

namespace Metal {

/// Uniform block of the presentation shaders (must match PresentDrawInfo in the MSL source).
struct PresentDrawInfo {
    Common::Vec2f target_size;  ///< Render target size in pixels
    Common::Vec2f padding;
    Common::Vec4f i_resolution; ///< Source size (w, h, 1/w, 1/h), for post-processing
    Common::Vec4f o_resolution; ///< Output size (h, w, 1/h, 1/w), as in the Vulkan backend
    s32 screen_id_l = 0;
    s32 screen_id_r = 0;
    s32 layer = 0;
    s32 reverse_interlaced = 0;
};
static_assert(sizeof(PresentDrawInfo) == 64, "PresentDrawInfo does not match the MSL layout");

/// Presents the emulated screens to the CAMetalLayer given in the window's WindowSystemInfo
/// (render_surface). When render_surface is null the renderer runs headless: it renders into
/// an offscreen texture and only screenshots are produced.
/// Owner: Agent G.
class RendererMetal : public VideoCore::RendererBase {
    static constexpr std::size_t PRESENT_PIPELINES = 3;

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

    // Window presentation contract (tests, src/tests/video_core/metal/t7_present.cpp):
    //  - Every PresentFrame() with a CAMetalLayer renders the window layout into a presentation
    //    frame and presents it; no frame is dropped (same as the Vulkan backend).
    //  - With Settings::values.async_presentation (default on) the drawable is acquired and
    //    presented on a separate thread, so PresentFrame() does not wait for a drawable unless
    //    every presentation frame is still queued. Without it, presentation happens in
    //    PresentFrame().

    /// Number of frames presented to the main window so far (drawable presentation committed).
    [[nodiscard]] u64 PresentedFrameCount() const;

    /// Blocks until every frame handed to the main window has been presented.
    void WaitPresentIdle();

    /// Reads back the image of the last frame presented to the main window, as rendered for the
    /// window layout: width * height pixels, 4 bytes each in B, G, R, A order, row 0 at the top.
    /// Returns false if no frame has been presented yet. Waits for presentation to be idle.
    [[nodiscard]] bool ReadLastPresentedFrame(std::vector<u8>& bgra, u32& width, u32& height);

protected:
    void LimitFramesAheadOfGpu() override;

private:
    /// A latched LCD screen: the texture the presenter samples for it this frame.
    struct PresentScreen {
        /// Presenter-owned RGBA8 texture used for LCD color fills and CPU uploads.
        Ref<MTL::Texture> texture;
        u32 width{};
        u32 height{};
        /// What is sampled: `texture` or a rasterizer cache surface (retained for the frame).
        Ref<MTL::Texture> display;
        /// Same convention as ScreenInfo::texcoords.
        Common::Rectangle<f32> texcoords{0.f, 0.f, 1.f, 1.f};
    };

    void CompileShaders();
    void BuildPipelines();

    /// Latches the three LCD screens (top left, top right, bottom) for this frame.
    void PrepareRendertarget();
    void LoadFBToScreenInfo(const Pica::FramebufferConfig& framebuffer, PresentScreen& screen,
                            bool right_eye);
    /// Decodes the framebuffer on the CPU into the screen's own texture.
    void LoadFBFromMemory(const Pica::FramebufferConfig& framebuffer, PAddr framebuffer_addr,
                          PresentScreen& screen);
    void FillScreen(Common::Vec3<u8> color, PresentScreen& screen);
    void ConfigureScreenTexture(PresentScreen& screen, u32 width, u32 height);

    /// One draw of the presentation pass, collected by DrawScreens() and encoded by a recorded
    /// closure (the screen textures are retained until then).
    struct PresentDraw {
        bool cursor{};
        std::array<float, 24> vertices{};
        u32 vertex_bytes{};
        u32 vertex_count{};
        PresentDrawInfo info{};
        Ref<MTL::Texture> screen_l;
        Ref<MTL::Texture> screen_r;
        float opacity{1.0f}; ///< Blend color alpha (opacity of the second layer)
    };

    /// Records the drawing of the layout into `target` (cleared to the background color first).
    void DrawScreens(MTL::Texture* target, const Layout::FramebufferLayout& layout);
    void DrawTopScreen(const Layout::FramebufferLayout& layout,
                       const Common::Rectangle<u32>& top_screen);
    void DrawBottomScreen(const Layout::FramebufferLayout& layout,
                          const Common::Rectangle<u32>& bottom_screen);
    void DrawSingleScreen(u32 screen_id_l, u32 screen_id_r, float x, float y, float w, float h,
                          Layout::DisplayOrientation orientation);
    void DrawCursor(const Layout::FramebufferLayout& layout);
    void ApplySecondLayerOpacity(float alpha);

    /// Renders and reads back a pending screenshot request.
    void RenderScreenshot();
    /// Renders the layout into a presentation frame of the window on the current command
    /// buffer. Returns null when the window has nothing to present to.
    [[nodiscard]] PresentWindow::Frame* RenderToWindow(PresentWindow& window,
                                                       const Layout::FramebufferLayout& layout);

    [[nodiscard]] static std::size_t PipelineIndex(Settings::StereoRenderOption render_3d);

private:
    Memory::MemorySystem& memory;
    Pica::PicaCore& pica;
    Instance instance;
    Scheduler scheduler;
    RasterizerMetal rasterizer;
    StreamBuffer upload_buffer;
    PresentWindow main_window;
    std::unique_ptr<PresentWindow> second_window;

    Ref<MTL::Library> library;
    Ref<MTL::Function> present_vertex;
    std::array<Ref<MTL::Function>, PRESENT_PIPELINES> present_fragments;
    std::array<Ref<MTL::RenderPipelineState>, PRESENT_PIPELINES> present_pipelines;
    Ref<MTL::Function> cursor_vertex;
    Ref<MTL::Function> cursor_fragment;
    Ref<MTL::RenderPipelineState> cursor_pipeline;
    std::array<Ref<MTL::SamplerState>, 2> samplers; ///< [0] linear, [1] nearest

    std::array<PresentScreen, 3> screens;
    PresentDrawInfo draw_info{};
    std::vector<PresentDraw> present_draws;
    float second_layer_opacity{1.0f};
    std::size_t current_pipeline{};
    u64 previous_game_frame_tick{};
};

} // namespace Metal
