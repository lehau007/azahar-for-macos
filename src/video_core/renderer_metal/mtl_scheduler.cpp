// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <mutex>
#include <thread>
#include "common/assert.h"
#include "common/logging/log.h"
#include "common/thread.h"
#include "video_core/renderer_metal/mtl_instance.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/shader/generator/metal_experiment.h"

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

namespace {

bool IsAttachmentInfoCompatible(const RenderAttachment& active, const RenderAttachment& requested) {
    if (active.texture.get() != requested.texture.get()) {
        return false;
    }
    if (!requested.texture) {
        return true;
    }
    return requested.load == MTL::LoadActionLoad && active.store == requested.store &&
           active.level == requested.level && active.slice == requested.slice;
}

void SetupAttachment(MTL::RenderPassAttachmentDescriptor* desc, const RenderAttachment& attachment) {
    desc->setTexture(attachment.texture.get());
    desc->setLevel(attachment.level);
    desc->setSlice(attachment.slice);
    desc->setLoadAction(attachment.load);
    desc->setStoreAction(attachment.store);
}

} // Anonymous namespace

// ---------------------------------------------------------------------------------------------
// CommandContext (recording thread)
// ---------------------------------------------------------------------------------------------

CommandContext::CommandContext(const Instance& instance_) : instance{instance_} {}

MTL::CommandBuffer* CommandContext::CommandBuffer() {
    if (!command_buffer) {
        AutoreleasePool pool;
        command_buffer = Retain(instance.GetQueue()->commandBuffer());
        ASSERT_MSG(command_buffer, "Unable to create a Metal command buffer");
    }
    return command_buffer.get();
}

MTL::BlitCommandEncoder* CommandContext::BlitEncoder() {
    AutoreleasePool pool;
    EndEncoding();
    MTL::BlitCommandEncoder* encoder = CommandBuffer()->blitCommandEncoder();
    ASSERT(encoder);
    active_encoder = Retain(static_cast<MTL::CommandEncoder*>(encoder));
    active_type = EncoderType::Blit;
    return encoder;
}

MTL::ComputeCommandEncoder* CommandContext::ComputeEncoder() {
    AutoreleasePool pool;
    EndEncoding();
    MTL::ComputeCommandEncoder* encoder = CommandBuffer()->computeCommandEncoder();
    ASSERT(encoder);
    active_encoder = Retain(static_cast<MTL::CommandEncoder*>(encoder));
    active_type = EncoderType::Compute;
    return encoder;
}

MTL::RenderCommandEncoder* CommandContext::OpenRenderEncoder(MTL::RenderPassDescriptor* pass) {
    EndEncoding();
    MTL::RenderCommandEncoder* encoder = CommandBuffer()->renderCommandEncoder(pass);
    ASSERT(encoder);
    active_encoder = Retain(static_cast<MTL::CommandEncoder*>(encoder));
    active_type = EncoderType::Render;
    return encoder;
}

MTL::RenderCommandEncoder* CommandContext::RenderEncoder(MTL::RenderPassDescriptor* pass) {
    ASSERT(pass);
    AutoreleasePool pool;
    if (active_type == EncoderType::Render && active_pass &&
        IsPassCompatible(active_pass.get(), pass)) {
        return static_cast<MTL::RenderCommandEncoder*>(active_encoder.get());
    }
    MTL::RenderCommandEncoder* encoder = OpenRenderEncoder(pass);
    // Keep a private copy: the caller's descriptor is usually autoreleased and may be mutated.
    active_pass = Adopt(pass->copy());
    return encoder;
}

MTL::RenderCommandEncoder* CommandContext::RenderEncoder(const RenderPass& pass) {
    if (active_type == EncoderType::Render && has_active_info &&
        IsAttachmentInfoCompatible(active_info.color, pass.color) &&
        IsAttachmentInfoCompatible(active_info.depth, pass.depth) &&
        IsAttachmentInfoCompatible(active_info.stencil, pass.stencil)) {
        return static_cast<MTL::RenderCommandEncoder*>(active_encoder.get());
    }
    AutoreleasePool pool;
    MTL::RenderPassDescriptor* desc = MTL::RenderPassDescriptor::renderPassDescriptor();
    if (pass.color.texture) {
        MTL::RenderPassColorAttachmentDescriptor* color = desc->colorAttachments()->object(0);
        SetupAttachment(color, pass.color);
        color->setClearColor(pass.clear_color);
    }
    if (pass.depth.texture) {
        SetupAttachment(desc->depthAttachment(), pass.depth);
    }
    if (pass.stencil.texture) {
        SetupAttachment(desc->stencilAttachment(), pass.stencil);
    }
    MTL::RenderCommandEncoder* encoder = OpenRenderEncoder(desc);
    active_info = pass;
    has_active_info = true;
    return encoder;
}

void CommandContext::EndEncoding() {
    if (!active_encoder) {
        return;
    }
    active_encoder->endEncoding();
    retired_encoders.push_back(std::move(active_encoder)); // leaves it empty
    active_pass.reset();
    if (has_active_info) {
        active_info = RenderPass{};
        has_active_info = false;
    }
    active_type = EncoderType::None;
}

// ---------------------------------------------------------------------------------------------
// Scheduler
// ---------------------------------------------------------------------------------------------

void Scheduler::CommandChunk::ExecuteAll(CommandContext& context) {
    Command* command = first;
    while (command != nullptr) {
        Command* const next = command->GetNext();
        command->Execute(context);
        command->~Command();
        command = next;
    }
    command_offset = 0;
    first = nullptr;
    last = nullptr;
}

Scheduler::Scheduler(const Instance& instance_)
    : instance{instance_}, context{instance_},
      use_worker_thread{!Pica::Shader::Generator::MetalExperiment("AZAHAR_MTL_EXP_SYNC_RECORD")} {
    ASSERT_MSG(instance.IsValid(), "Metal scheduler requires a valid instance");
    AutoreleasePool pool;
    timeline = Adopt(instance.GetDevice()->newSharedEvent());
    ASSERT_MSG(timeline, "Unable to create the Metal timeline event");
    timeline->setLabel(MakeNSString("Azahar timeline"));
    if (use_worker_thread) {
        AcquireNewChunk();
        worker_thread = std::thread([this] { WorkerThread(); });
    }
}

Scheduler::~Scheduler() {
    AutoreleasePool pool;
    // The callback owner may already be gone, do not invoke it during teardown.
    on_submit = nullptr;
    WaitWorker();
    if (context.HasWork()) {
        Finish();
    } else if (current_tick > 1) {
        WaitCommitted(current_tick - 1);
        WaitForTick(current_tick - 1);
    }
    if (worker_thread.joinable()) {
        {
            std::scoped_lock lock{queue_mutex};
            stop_worker = true;
        }
        work_cv.notify_all();
        worker_thread.join();
    }
}

void Scheduler::AcquireNewChunk() {
    std::scoped_lock lock{reserve_mutex};
    if (chunk_reserve.empty()) {
        chunk = std::make_unique<CommandChunk>();
        return;
    }
    chunk = std::move(chunk_reserve.back());
    chunk_reserve.pop_back();
}

void Scheduler::DispatchWork() {
    if (!use_worker_thread || chunk->Empty()) {
        return;
    }
    {
        std::scoped_lock lock{queue_mutex};
        work_queue.push(std::move(chunk));
    }
    work_cv.notify_one();
    AcquireNewChunk();
}

void Scheduler::WaitWorker() {
    if (!use_worker_thread) {
        return;
    }
    DispatchWork();
    {
        std::unique_lock lock{queue_mutex};
        idle_cv.wait(lock, [this] { return work_queue.empty(); });
    }
    // The recording thread takes the execution lock before it releases the queue lock, so this
    // returns once the last chunk taken from the queue has been executed.
    std::scoped_lock lock{execution_mutex};
}

void Scheduler::WorkerThread() {
    Common::SetCurrentThreadName("MetalRecord");
    while (true) {
        std::unique_ptr<CommandChunk> work;
        {
            std::unique_lock lock{queue_mutex};
            work_cv.wait(lock, [this] { return stop_worker || !work_queue.empty(); });
            if (work_queue.empty()) {
                return; // stop requested and nothing left to execute
            }
            work = std::move(work_queue.front());
            work_queue.pop();
            // Take the execution lock before the queue lock is released (see WaitWorker).
            std::unique_lock execution_lock{execution_mutex};
            lock.unlock();
            idle_cv.notify_all();
            {
                AutoreleasePool pool;
                work->ExecuteAll(context);
            }
        }
        std::scoped_lock lock{reserve_mutex};
        chunk_reserve.push_back(std::move(work));
    }
}

MTL::CommandBuffer* Scheduler::GetCommandBuffer() {
    WaitWorker();
    return context.CommandBuffer();
}

MTL::BlitCommandEncoder* Scheduler::GetBlitEncoder() {
    WaitWorker();
    return context.BlitEncoder();
}

MTL::ComputeCommandEncoder* Scheduler::GetComputeEncoder() {
    WaitWorker();
    return context.ComputeEncoder();
}

MTL::RenderCommandEncoder* Scheduler::GetRenderEncoder(MTL::RenderPassDescriptor* pass) {
    WaitWorker();
    return context.RenderEncoder(pass);
}

void Scheduler::EndEncoding() {
    Record([](CommandContext& ctx) { ctx.EndEncoding(); });
}

void Scheduler::Flush() {
    if (on_submit) {
        on_submit();
    }
    const u64 tick = current_tick++;
    Record([this, tick](CommandContext&) { SubmitExecution(tick); });
    DispatchWork();
}

void Scheduler::Finish() {
    const u64 presubmit_tick = CurrentTick();
    Flush();
    WaitCommitted(presubmit_tick);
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
    WaitCommitted(tick);
    WaitForTick(tick);
}

bool Scheduler::IsFree(u64 tick) const {
    return timeline->signaledValue() >= tick;
}

void Scheduler::SubmitExecution(u64 tick) {
    AutoreleasePool pool;
    context.EndEncoding();

    // A flush always submits, even without recorded work, so that the tick gets signaled.
    MTL::CommandBuffer* cmdbuf = context.CommandBuffer();
    cmdbuf->encodeSignalEvent(timeline.get(), tick);
    cmdbuf->addCompletedHandler([tick](MTL::CommandBuffer* buffer) {
        AutoreleasePool handler_pool;
        AccountGpuTime(buffer);
        if (buffer->status() != MTL::CommandBufferStatusError) {
            return;
        }
        const NS::Error* error = buffer->error();
        LOG_CRITICAL(Render, "Metal command buffer for tick {} failed: {}", tick,
                     error ? error->localizedDescription()->utf8String() : "unknown error");
    });
    cmdbuf->commit();
    context.retired_encoders.clear();

    {
        std::scoped_lock lock{submitted_mutex};
        PruneSubmitted();
        submitted.emplace_back(tick, std::move(context.command_buffer)); // leaves it empty
    }
    {
        std::scoped_lock lock{commit_mutex};
        committed_tick.store(tick, std::memory_order_release);
    }
    commit_cv.notify_all();
}

void Scheduler::WaitCommitted(u64 tick) {
    if (committed_tick.load(std::memory_order_acquire) >= tick) {
        return;
    }
    DispatchWork();
    std::unique_lock lock{commit_mutex};
    commit_cv.wait(lock, [this, tick] {
        return committed_tick.load(std::memory_order_acquire) >= tick;
    });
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
    Ref<MTL::CommandBuffer> signaling;
    {
        std::scoped_lock lock{submitted_mutex};
        for (const auto& [submit_tick, cmdbuf] : submitted) {
            if (submit_tick >= tick) {
                signaling = cmdbuf;
                break;
            }
        }
    }
    if (signaling) {
        signaling->waitUntilCompleted();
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
