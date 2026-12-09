// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <atomic>
#include <condition_variable>
#include <mutex>
#include <queue>
#include <vector>
#include "common/common_types.h"
#include "common/polyfill_thread.h"
#include "video_core/renderer_metal/mtl_common.h"

namespace Frontend {
class EmuWindow;
}

namespace Metal {

class Instance;
class Scheduler;

/// Presents frames to the CAMetalLayer of one emulator window (WindowSystemInfo::render_surface).
/// A window without a layer (headless) is valid: HasSurface() is then false.
///
/// Same design as the Vulkan PresentWindow: the renderer draws the window layout into an
/// offscreen presentation frame taken from a small pool (GetRenderFrame), commits the command
/// buffer that renders it and queues the frame (Present). With
/// Settings::values.async_presentation a present thread takes the queued frames in order,
/// acquires a drawable, copies the frame into it, presents it and returns the frame to the pool.
/// Without it, Present() does the same on the calling thread. No frame is dropped.
///
/// Threading: every method except NotifySurfaceChanged() is called from the render thread. The
/// layer itself is only touched by the presenting side (present thread, or the render thread
/// when presentation is synchronous).
/// Owner: Agent G.
class PresentWindow {
public:
    /// Pixel format of the frames and drawables (and of every presentation pipeline).
    static constexpr MTL::PixelFormat FORMAT = MTL::PixelFormatBGRA8Unorm;

    /// An offscreen presentation frame (BGRA8, the size of the window layout).
    struct Frame {
        Ref<MTL::Texture> texture;
        u32 width{};
        u32 height{};
        /// Layer and vsync state the frame is presented with (latched by Present()).
        Ref<CA::MetalLayer> layer;
        bool vsync{};
        /// Command buffer that copied the frame into a drawable; the frame is not rendered into
        /// again before it completed.
        Ref<MTL::CommandBuffer> present_cmdbuf;
    };

    explicit PresentWindow(Frontend::EmuWindow& window, const Instance& instance);
    ~PresentWindow();

    PresentWindow(const PresentWindow&) = delete;
    PresentWindow& operator=(const PresentWindow&) = delete;

    /// Flags the window surface as changed (new layer). Thread safe: the layer is re-read from
    /// the window on the next HasSurface() on the render thread.
    void NotifySurfaceChanged() noexcept {
        surface_changed.store(true, std::memory_order_release);
    }

    /// True when the window currently has a CAMetalLayer.
    [[nodiscard]] bool HasSurface();

    /// Returns a free presentation frame of the given size, waiting for one if every frame is
    /// still queued for presentation.
    [[nodiscard]] Frame* GetRenderFrame(u32 width, u32 height);

    /// Queues a frame for presentation. The commit of the command buffer that renders into the
    /// frame must have been recorded (Scheduler::Flush): the presentation command buffer is
    /// committed after it on the same queue, which orders the two on the GPU (hazard tracking).
    /// With the present thread the frame is handed to it by a closure recorded after that commit
    /// (executed by the scheduler's recording thread, like the Vulkan backend); without it the
    /// scheduler is drained first.
    void Present(Frame* frame, Scheduler& scheduler);

    /// Blocks until every queued frame has been presented (presentation committed).
    void WaitPresent();

    /// Number of frames whose presentation was committed.
    [[nodiscard]] u64 PresentedCount() const noexcept {
        return presented_count.load(std::memory_order_acquire);
    }

    /// Texture of the last presented frame (null before the first one). Call WaitPresent() first
    /// for it to be the last frame queued.
    [[nodiscard]] Ref<MTL::Texture> LastPresentedTexture();

private:
    void BuildCopyPipeline();

    /// Re-creates the frame texture with the given size.
    void RecreateFrame(Frame* frame, u32 width, u32 height);

    void PresentThread(std::stop_token token);

    /// Acquires a drawable of the frame's layer, copies the frame into it and presents it.
    void CopyToDrawable(Frame* frame);

    /// Applies the device, format and vsync settings to the layer if it is new or changed.
    void ConfigureLayer(CA::MetalLayer* layer, bool vsync);

private:
    Frontend::EmuWindow& window;
    const Instance& instance;
    Ref<MTL::RenderPipelineState> copy_pipeline;

    /// Layer of the window as seen by the render thread.
    Ref<CA::MetalLayer> layer;
    std::atomic_bool surface_changed{true};

    /// State of the presenting side.
    Ref<CA::MetalLayer> configured_layer;
    bool configured_vsync{};

    std::vector<Frame> frames;
    std::queue<Frame*> free_queue;
    std::queue<Frame*> present_queue;
    /// Frames queued and not yet presented (including the one being presented).
    std::size_t pending{};
    Ref<MTL::Texture> last_presented;
    std::mutex queue_mutex;
    std::condition_variable_any frame_cv;
    std::condition_variable free_cv;
    std::condition_variable idle_cv;
    std::atomic<u64> presented_count{};
    bool use_present_thread{};
    std::jthread present_thread;
};

} // namespace Metal
