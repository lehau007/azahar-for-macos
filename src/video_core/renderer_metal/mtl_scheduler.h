// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <deque>
#include <functional>
#include <utility>
#include <vector>
#include "common/common_types.h"
#include "video_core/renderer_metal/mtl_common.h"

namespace Metal {

class Instance;

/// Total GPU time, in seconds, of every Metal command buffer completed so far in the process.
/// Overlapping command buffers are counted once (union of their GPU start/end intervals).
[[nodiscard]] double GpuBusySeconds();

/// Adds the GPU time of a completed command buffer to GpuBusySeconds(). Call it from the
/// completion handler of command buffers not submitted through a Scheduler.
void AccountGpuTime(MTL::CommandBuffer* buffer);

/// Records work into Metal command buffers and tracks GPU progress with monotonically
/// increasing ticks (backed by an MTL::SharedEvent).
///
/// Tick semantics (same as the Vulkan scheduler):
///  - CurrentTick() is the tick that the command buffer currently being recorded will signal.
///  - Flush() commits that command buffer and advances CurrentTick() by one.
///  - IsFree(t) is true once the GPU has completed all work up to and including tick t.
///
/// At most one encoder is open at a time; requesting a different encoder kind ends the active
/// one. Owner: Agent A.
class Scheduler {
public:
    explicit Scheduler(const Instance& instance);
    ~Scheduler();

    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    /// Returns the command buffer being recorded, creating one if needed.
    [[nodiscard]] MTL::CommandBuffer* GetCommandBuffer();

    /// Ends any open encoder and returns a blit encoder on the current command buffer.
    [[nodiscard]] MTL::BlitCommandEncoder* GetBlitEncoder();

    /// Ends any open encoder and returns a compute encoder on the current command buffer.
    [[nodiscard]] MTL::ComputeCommandEncoder* GetComputeEncoder();

    /// Returns a render encoder for the given pass. If a render encoder for an identical pass
    /// (same attachments, load actions "load", no clears) is already open it is reused.
    [[nodiscard]] MTL::RenderCommandEncoder* GetRenderEncoder(MTL::RenderPassDescriptor* pass);

    /// Ends the currently open encoder, if any.
    void EndEncoding();

    /// Commits the current command buffer without waiting.
    void Flush();

    /// Commits the current command buffer and blocks until the GPU finished it.
    void Finish();

    /// Blocks until IsFree(tick). Flushes first if tick is the current tick.
    void Wait(u64 tick);

    [[nodiscard]] u64 CurrentTick() const noexcept {
        return current_tick;
    }

    [[nodiscard]] bool IsFree(u64 tick) const;

    /// Called right before a command buffer is committed.
    void RegisterOnSubmit(std::function<void()>&& func) {
        on_submit = std::move(func);
    }

private:
    enum class EncoderType : u32 {
        None,
        Blit,
        Compute,
        Render,
    };

    /// Ends the active encoder, signals the current tick and commits the command buffer.
    void SubmitExecution();

    /// Blocks until the timeline reached `tick`. The tick must have been submitted.
    void WaitForTick(u64 tick);

    /// Releases the references to submitted command buffers that completed.
    void PruneSubmitted();

private:
    const Instance& instance;
    Ref<MTL::SharedEvent> timeline;
    Ref<MTL::CommandBuffer> command_buffer;
    Ref<MTL::CommandEncoder> active_encoder;
    EncoderType active_type{EncoderType::None};
    Ref<MTL::RenderPassDescriptor> active_pass;
    /// Encoders ended during the current command buffer. Kept alive until it is committed so
    /// that a new encoder never reuses the address of one handed out earlier in the same buffer.
    std::vector<Ref<MTL::CommandEncoder>> retired_encoders;
    std::deque<std::pair<u64, Ref<MTL::CommandBuffer>>> submitted;
    u64 current_tick{1};
    std::function<void()> on_submit;
};

} // namespace Metal
