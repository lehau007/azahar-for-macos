// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <mutex>
#include <thread>
#include "common/assert.h"
#include "common/logging/log.h"
#include "video_core/renderer_metal/mtl_instance.h"
#include "video_core/renderer_metal/mtl_scheduler.h"

namespace Metal {

namespace {

/// Metal supports up to 8 color attachments per render pass.
constexpr NS::UInteger MAX_COLOR_ATTACHMENTS = 8;

/// Interval at which a blocked wait reports that it is still waiting.
constexpr u64 WAIT_REPORT_INTERVAL_MS = 5000;

/// Returns true when `requested` can be recorded into the encoder opened for `active`: same
/// attachment, same store action, and the requested pass loads the existing contents.
bool IsAttachmentCompatible(const MTL::RenderPassAttachmentDescriptor* active,
                            const MTL::RenderPassAttachmentDescriptor* requested) {
    if (active->texture() != requested->texture()) {
        return false;
    }
    if (!requested->texture()) {
        return true;
    }
    return requested->loadAction() == MTL::LoadActionLoad &&
           active->storeAction() == requested->storeAction() &&
           active->level() == requested->level() && active->slice() == requested->slice() &&
           active->depthPlane() == requested->depthPlane() &&
           active->resolveTexture() == requested->resolveTexture() &&
           active->resolveLevel() == requested->resolveLevel() &&
           active->resolveSlice() == requested->resolveSlice() &&
           active->resolveDepthPlane() == requested->resolveDepthPlane();
}

bool IsPassCompatible(const MTL::RenderPassDescriptor* active,
                      const MTL::RenderPassDescriptor* requested) {
    if (active->visibilityResultBuffer() != requested->visibilityResultBuffer() ||
        active->renderTargetArrayLength() != requested->renderTargetArrayLength() ||
        active->renderTargetWidth() != requested->renderTargetWidth() ||
        active->renderTargetHeight() != requested->renderTargetHeight() ||
        active->defaultRasterSampleCount() != requested->defaultRasterSampleCount()) {
        return false;
    }
    for (NS::UInteger i = 0; i < MAX_COLOR_ATTACHMENTS; ++i) {
        if (!IsAttachmentCompatible(active->colorAttachments()->object(i),
                                    requested->colorAttachments()->object(i))) {
            return false;
        }
    }
    return IsAttachmentCompatible(active->depthAttachment(), requested->depthAttachment()) &&
           IsAttachmentCompatible(active->stencilAttachment(), requested->stencilAttachment());
}

std::mutex gpu_time_mutex;
double gpu_busy_seconds = 0.0;
double gpu_last_end = 0.0;

} // Anonymous namespace

double GpuBusySeconds() {
    std::scoped_lock lock{gpu_time_mutex};
    return gpu_busy_seconds;
}

/// Adds the GPU interval of a completed command buffer, minus its overlap with earlier ones.
void AccountGpuTime(MTL::CommandBuffer* buffer) {
    const double start = buffer->GPUStartTime();
    const double end = buffer->GPUEndTime();
    if (end <= start) {
        return;
    }
    std::scoped_lock lock{gpu_time_mutex};
    gpu_busy_seconds += std::max(0.0, end - std::max(start, gpu_last_end));
    gpu_last_end = std::max(gpu_last_end, end);
}

Scheduler::Scheduler(const Instance& instance_) : instance{instance_} {
    ASSERT_MSG(instance.IsValid(), "Metal scheduler requires a valid instance");
    AutoreleasePool pool;
    timeline = Adopt(instance.GetDevice()->newSharedEvent());
    ASSERT_MSG(timeline, "Unable to create the Metal timeline event");
    timeline->setLabel(MakeNSString("Azahar timeline"));
}

Scheduler::~Scheduler() {
    AutoreleasePool pool;
    // The callback owner may already be gone, do not invoke it during teardown.
    on_submit = nullptr;
    if (command_buffer || active_encoder) {
        Finish();
    } else if (current_tick > 1) {
        WaitForTick(current_tick - 1);
    }
}

MTL::CommandBuffer* Scheduler::GetCommandBuffer() {
    if (!command_buffer) {
        AutoreleasePool pool;
        command_buffer = Retain(instance.GetQueue()->commandBuffer());
        ASSERT_MSG(command_buffer, "Unable to create a Metal command buffer");
    }
    return command_buffer.get();
}

MTL::BlitCommandEncoder* Scheduler::GetBlitEncoder() {
    AutoreleasePool pool;
    EndEncoding();
    MTL::BlitCommandEncoder* encoder = GetCommandBuffer()->blitCommandEncoder();
    ASSERT(encoder);
    active_encoder = Retain(static_cast<MTL::CommandEncoder*>(encoder));
    active_type = EncoderType::Blit;
    return encoder;
}

MTL::ComputeCommandEncoder* Scheduler::GetComputeEncoder() {
    AutoreleasePool pool;
    EndEncoding();
    MTL::ComputeCommandEncoder* encoder = GetCommandBuffer()->computeCommandEncoder();
    ASSERT(encoder);
    active_encoder = Retain(static_cast<MTL::CommandEncoder*>(encoder));
    active_type = EncoderType::Compute;
    return encoder;
}

MTL::RenderCommandEncoder* Scheduler::GetRenderEncoder(MTL::RenderPassDescriptor* pass) {
    ASSERT(pass);
    AutoreleasePool pool;
    if (active_type == EncoderType::Render && IsPassCompatible(active_pass.get(), pass)) {
        return static_cast<MTL::RenderCommandEncoder*>(active_encoder.get());
    }
    EndEncoding();
    MTL::RenderCommandEncoder* encoder = GetCommandBuffer()->renderCommandEncoder(pass);
    ASSERT(encoder);
    active_encoder = Retain(static_cast<MTL::CommandEncoder*>(encoder));
    active_type = EncoderType::Render;
    // Keep a private copy: the caller's descriptor is usually autoreleased and may be mutated.
    active_pass = Adopt(pass->copy());
    return encoder;
}

void Scheduler::EndEncoding() {
    if (!active_encoder) {
        return;
    }
    active_encoder->endEncoding();
    retired_encoders.push_back(std::move(active_encoder)); // leaves it empty
    active_pass.reset();
    active_type = EncoderType::None;
}

void Scheduler::Flush() {
    SubmitExecution();
}

void Scheduler::Finish() {
    const u64 presubmit_tick = CurrentTick();
    SubmitExecution();
    WaitForTick(presubmit_tick);
}

void Scheduler::Wait(u64 tick) {
    if (tick >= CurrentTick()) {
        Flush();
    }
    if (tick >= CurrentTick()) {
        LOG_ERROR(Render, "Waiting for tick {} which was never submitted (current tick {})",
                  tick, CurrentTick());
        tick = CurrentTick() - 1;
    }
    WaitForTick(tick);
}

bool Scheduler::IsFree(u64 tick) const {
    return timeline->signaledValue() >= tick;
}

void Scheduler::SubmitExecution() {
    AutoreleasePool pool;
    if (on_submit) {
        on_submit();
    }
    EndEncoding();

    // A flush always submits, even without recorded work, so that the tick gets signaled.
    MTL::CommandBuffer* cmdbuf = GetCommandBuffer();
    const u64 signal_value = current_tick;
    cmdbuf->encodeSignalEvent(timeline.get(), signal_value);
    cmdbuf->addCompletedHandler([signal_value](MTL::CommandBuffer* buffer) {
        AutoreleasePool handler_pool;
        AccountGpuTime(buffer);
        if (buffer->status() != MTL::CommandBufferStatusError) {
            return;
        }
        const NS::Error* error = buffer->error();
        LOG_CRITICAL(Render, "Metal command buffer for tick {} failed: {}", signal_value,
                     error ? error->localizedDescription()->utf8String() : "unknown error");
    });
    cmdbuf->commit();
    retired_encoders.clear();

    PruneSubmitted();
    submitted.emplace_back(signal_value, std::move(command_buffer)); // leaves it empty
    ++current_tick;
}

void Scheduler::WaitForTick(u64 tick) {
    if (IsFree(tick)) {
        return;
    }
    AutoreleasePool pool;
    if (__builtin_available(macOS 14.0, iOS 17.0, *)) {
        while (!timeline->waitUntilSignaledValue(tick, WAIT_REPORT_INTERVAL_MS)) {
            LOG_WARNING(Render, "Still waiting for tick {} (signaled {})", tick,
                        timeline->signaledValue());
        }
        return;
    }
    // Older systems lack a blocking wait on the event: wait on the command buffer that
    // signals the tick instead, then for the signal itself to become visible.
    for (const auto& [submit_tick, cmdbuf] : submitted) {
        if (submit_tick >= tick) {
            cmdbuf->waitUntilCompleted();
            break;
        }
    }
    while (!IsFree(tick)) {
        std::this_thread::yield();
    }
}

void Scheduler::PruneSubmitted() {
    while (!submitted.empty() && IsFree(submitted.front().first)) {
        submitted.pop_front();
    }
}

} // namespace Metal
