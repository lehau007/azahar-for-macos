// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <objc/message.h>
#include <objc/runtime.h>
#include "common/assert.h"
#include "common/logging/log.h"
#include "common/microprofile.h"
#include "common/settings.h"
#include "common/thread.h"
#include "core/frontend/emu_window.h"
#include "video_core/renderer_metal/mtl_instance.h"
#include "video_core/renderer_metal/mtl_present.h"
#include "video_core/renderer_metal/mtl_scheduler.h"

MICROPROFILE_DEFINE(Metal_WaitPresent, "Metal", "Wait For Present", MP_RGB(128, 128, 128));

namespace Metal {

namespace {

/// Copies a presentation frame into a drawable of the same size. A render pass is used instead
/// of a blit so that the layer can keep framebufferOnly = true (display-optimized drawables).
/// BGRA8 unorm -> float -> BGRA8 unorm is exact.
constexpr std::string_view COPY_SHADER_SOURCE = R"(
#include <metal_stdlib>
using namespace metal;

vertex float4 vs_copy(uint vid [[vertex_id]]) {
    const float2 uv = float2((vid << 1) & 2, vid & 2);
    return float4(uv * 2.0 - 1.0, 0.0, 1.0);
}

fragment float4 fs_copy(float4 position [[position]], texture2d<float> frame [[texture(0)]]) {
    return frame.read(uint2(position.xy));
}
)";

/// Number of presentation frames when the layer does not tell (CAMetalLayer default).
constexpr std::size_t DEFAULT_FRAME_COUNT = 3;

/// CAMetalLayer.displaySyncEnabled is not wrapped by metal-cpp.
void SetDisplaySyncEnabled(CA::MetalLayer* layer, bool enabled) {
    static const SEL selector = sel_registerName("setDisplaySyncEnabled:");
    if (!class_respondsToSelector(object_getClass(reinterpret_cast<id>(layer)), selector)) {
        return;
    }
    reinterpret_cast<void (*)(void*, SEL, BOOL)>(objc_msgSend)(layer, selector,
                                                               enabled ? YES : NO);
}

/// CAMetalLayer.maximumDrawableCount is not wrapped by metal-cpp.
std::size_t MaximumDrawableCount(CA::MetalLayer* layer) {
    static const SEL selector = sel_registerName("maximumDrawableCount");
    if (!layer ||
        !class_respondsToSelector(object_getClass(reinterpret_cast<id>(layer)), selector)) {
        return DEFAULT_FRAME_COUNT;
    }
    const auto count =
        reinterpret_cast<NS::UInteger (*)(void*, SEL)>(objc_msgSend)(layer, selector);
    return std::clamp<std::size_t>(count, 2, 3);
}

const char* ErrorString(const NS::Error* error) {
    return error ? error->localizedDescription()->utf8String() : "unknown error";
}

} // Anonymous namespace

PresentWindow::PresentWindow(Frontend::EmuWindow& window_, const Instance& instance_)
    : window{window_}, instance{instance_},
      use_present_thread{Settings::values.async_presentation.GetValue()} {
    AutoreleasePool pool;
    BuildCopyPipeline();

    // One presentation frame per drawable of the layer, as the Vulkan backend uses one per
    // swapchain image.
    auto* surface = static_cast<CA::MetalLayer*>(window.GetWindowInfo().render_surface);
    frames.resize(MaximumDrawableCount(surface));
    for (Frame& frame : frames) {
        free_queue.push(&frame);
    }

    if (use_present_thread) {
        present_thread = std::jthread([this](std::stop_token token) { PresentThread(token); });
    }
}

PresentWindow::~PresentWindow() {
    // Frames still queued are dropped; a presentation in progress completes first.
    if (present_thread.joinable()) {
        // The present thread waits on frame_cv with its stop token, but the stop callback of
        // std::condition_variable_any (libc++) notifies without holding queue_mutex. A stop
        // request that lands between the thread's predicate check and its wait is then lost
        // and the join hangs forever. Request the stop, synchronize with queue_mutex and notify
        // ourselves, so the thread either sees the stop flag or is already waiting and receives
        // the notification (as StatefulThreadWorker does).
        present_thread.request_stop();
        {
            std::scoped_lock lock{queue_mutex};
        }
        frame_cv.notify_all();
        present_thread.join();
    }
    AutoreleasePool pool;
    for (Frame& frame : frames) {
        if (frame.present_cmdbuf) {
            frame.present_cmdbuf->waitUntilCompleted();
        }
    }
    frames.clear();
    last_presented.reset();
    configured_layer.reset();
    layer.reset();
}

void PresentWindow::BuildCopyPipeline() {
    MTL::Device* device = instance.GetDevice();
    MTL::CompileOptions* options = MTL::CompileOptions::alloc()->init();
    NS::Error* error = nullptr;
    const Ref<MTL::Library> library =
        Adopt(device->newLibrary(MakeNSString(COPY_SHADER_SOURCE), options, &error));
    options->release();
    if (!library) {
        LOG_CRITICAL(Render, "Failed to compile the Metal frame copy shaders: {}",
                     ErrorString(error));
        UNREACHABLE();
    }
    const Ref<MTL::Function> vertex = Adopt(library->newFunction(MakeNSString("vs_copy")));
    const Ref<MTL::Function> fragment = Adopt(library->newFunction(MakeNSString("fs_copy")));
    ASSERT(vertex && fragment);

    MTL::RenderPipelineDescriptor* desc = MTL::RenderPipelineDescriptor::alloc()->init();
    desc->setVertexFunction(vertex.get());
    desc->setFragmentFunction(fragment.get());
    desc->setInputPrimitiveTopology(MTL::PrimitiveTopologyClassTriangle);
    desc->setLabel(MakeNSString("frame copy"));
    desc->colorAttachments()->object(0)->setPixelFormat(FORMAT);
    copy_pipeline = Adopt(device->newRenderPipelineState(desc, &error));
    desc->release();
    if (!copy_pipeline) {
        LOG_CRITICAL(Render, "Failed to create the frame copy pipeline: {}", ErrorString(error));
        UNREACHABLE();
    }
}

bool PresentWindow::HasSurface() {
    if (surface_changed.exchange(false, std::memory_order_acq_rel)) {
        AutoreleasePool pool;
        auto* surface = static_cast<CA::MetalLayer*>(window.GetWindowInfo().render_surface);
        if (surface != layer.get()) {
            layer = surface ? Retain(surface) : Ref<CA::MetalLayer>{};
            if (layer) {
                LOG_INFO(Render, "Presenting to CAMetalLayer {}", fmt::ptr(surface));
            }
        }
    }
    return layer.get() != nullptr;
}

PresentWindow::Frame* PresentWindow::GetRenderFrame(u32 width, u32 height) {
    MICROPROFILE_SCOPE(Metal_WaitPresent);
    Frame* frame;
    {
        // Wait for a free presentation frame.
        std::unique_lock lock{queue_mutex};
        free_cv.wait(lock, [this] { return !free_queue.empty(); });
        frame = free_queue.front();
        free_queue.pop();
    }
    // The frame was returned after its presentation was committed; the copy normally completed
    // long ago (the counterpart of the Vulkan present_done fence).
    if (frame->present_cmdbuf) {
        frame->present_cmdbuf->waitUntilCompleted();
        frame->present_cmdbuf.reset();
    }
    if (!frame->texture || frame->width != width || frame->height != height) {
        RecreateFrame(frame, width, height);
    }
    return frame;
}

void PresentWindow::RecreateFrame(Frame* frame, u32 width, u32 height) {
    AutoreleasePool pool;
    MTL::TextureDescriptor* desc =
        MTL::TextureDescriptor::texture2DDescriptor(FORMAT, width, height, false);
    desc->setUsage(MTL::TextureUsageRenderTarget | MTL::TextureUsageShaderRead);
    desc->setStorageMode(MTL::StorageModePrivate);
    // The previous texture stays alive while command buffers or last_presented reference it.
    frame->texture = Adopt(instance.GetDevice()->newTexture(desc));
    ASSERT_MSG(frame->texture, "Unable to allocate a {}x{} presentation frame", width, height);
    frame->texture->setLabel(MakeNSString("Presentation frame"));
    frame->width = width;
    frame->height = height;
}

void PresentWindow::Present(Frame* frame, Scheduler& scheduler) {
    frame->layer = layer;
    frame->vsync = Settings::values.use_vsync.GetValue();

    if (!use_present_thread) {
        // The frame's command buffer must be committed before the presentation one.
        scheduler.WaitWorker();
        CopyToDrawable(frame);
        std::scoped_lock lock{queue_mutex};
        free_queue.push(frame);
        return;
    }

    // Counted now so that WaitPresent() covers the frame before the closure ran.
    {
        std::scoped_lock lock{queue_mutex};
        ++pending;
    }
    // Executed by the recording thread after the commit of the frame's command buffer.
    scheduler.Record([this, frame](CommandContext&) {
        {
            std::scoped_lock lock{queue_mutex};
            present_queue.push(frame);
        }
        frame_cv.notify_one();
    });
    scheduler.DispatchWork();
}

void PresentWindow::WaitPresent() {
    if (!use_present_thread) {
        return;
    }
    std::unique_lock lock{queue_mutex};
    idle_cv.wait(lock, [this] { return pending == 0; });
}

Ref<MTL::Texture> PresentWindow::LastPresentedTexture() {
    std::scoped_lock lock{queue_mutex};
    return last_presented;
}

void PresentWindow::PresentThread(std::stop_token token) {
    Common::SetCurrentThreadName("MetalPresent");
    while (!token.stop_requested()) {
        Frame* frame;
        {
            std::unique_lock lock{queue_mutex};
            // Wait for presentation frames
            Common::CondvarWait(frame_cv, lock, token, [this] { return !present_queue.empty(); });
            if (token.stop_requested()) {
                return;
            }
            frame = present_queue.front();
            present_queue.pop();
        }

        CopyToDrawable(frame);

        // Free the frame for reuse
        {
            std::scoped_lock lock{queue_mutex};
            free_queue.push(frame);
            --pending;
        }
        free_cv.notify_one();
        idle_cv.notify_all();
    }
}

void PresentWindow::ConfigureLayer(CA::MetalLayer* target, bool vsync) {
    if (target != configured_layer.get()) {
        configured_layer = Retain(target);
        target->setDevice(instance.GetDevice());
        target->setPixelFormat(FORMAT);
        // The frame is copied with a render pass, so drawables never need blit or shader access.
        target->setFramebufferOnly(true);
        configured_vsync = vsync;
        SetDisplaySyncEnabled(target, vsync);
    } else if (vsync != configured_vsync) {
        configured_vsync = vsync;
        SetDisplaySyncEnabled(target, vsync);
    }
}

void PresentWindow::CopyToDrawable(Frame* frame) {
    AutoreleasePool pool;
    CA::MetalLayer* target = frame->layer.get();
    ASSERT(target && frame->texture);
    ConfigureLayer(target, frame->vsync);

    const CGSize size = target->drawableSize();
    if (static_cast<u32>(size.width) != frame->width ||
        static_cast<u32>(size.height) != frame->height) {
        target->setDrawableSize(
            CGSize{static_cast<CGFloat>(frame->width), static_cast<CGFloat>(frame->height)});
    }
    CA::MetalDrawable* drawable = target->nextDrawable();
    if (!drawable) {
        LOG_WARNING(Render, "CAMetalLayer did not return a drawable");
        return;
    }

    MTL::CommandBuffer* cmdbuf = instance.GetQueue()->commandBuffer();
    ASSERT_MSG(cmdbuf, "Unable to create a Metal command buffer");
    cmdbuf->setLabel(MakeNSString("Present"));

    MTL::RenderPassDescriptor* pass = MTL::RenderPassDescriptor::renderPassDescriptor();
    MTL::RenderPassColorAttachmentDescriptor* attachment = pass->colorAttachments()->object(0);
    attachment->setTexture(drawable->texture());
    attachment->setLoadAction(MTL::LoadActionDontCare);
    attachment->setStoreAction(MTL::StoreActionStore);
    MTL::RenderCommandEncoder* encoder = cmdbuf->renderCommandEncoder(pass);
    ASSERT(encoder);
    encoder->setRenderPipelineState(copy_pipeline.get());
    encoder->setCullMode(MTL::CullModeNone);
    encoder->setFragmentTexture(frame->texture.get(), 0);
    encoder->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger{0}, NS::UInteger{3});
    encoder->endEncoding();

    cmdbuf->presentDrawable(drawable);
    cmdbuf->addCompletedHandler([](MTL::CommandBuffer* buffer) {
        AutoreleasePool handler_pool;
        AccountGpuTime(buffer);
        if (buffer->status() == MTL::CommandBufferStatusError) {
            LOG_CRITICAL(Render, "Metal presentation command buffer failed: {}",
                         ErrorString(buffer->error()));
        }
    });
    cmdbuf->commit();

    frame->present_cmdbuf = Retain(cmdbuf);
    {
        std::scoped_lock lock{queue_mutex};
        last_presented = frame->texture;
    }
    presented_count.fetch_add(1, std::memory_order_release);
}

} // namespace Metal
