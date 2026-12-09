// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <new>
#include <queue>
#include <thread>
#include <utility>
#include <vector>
#include "common/alignment.h"
#include "common/assert.h"
#include "common/common_types.h"
#include "video_core/renderer_metal/mtl_common.h"

namespace Metal {

class Instance;
class Scheduler;

/// Total GPU time, in seconds, of every Metal command buffer completed so far in the process.
/// Overlapping command buffers are counted once (union of their GPU start/end intervals).
[[nodiscard]] double GpuBusySeconds();

/// Adds the GPU time of a completed command buffer to GpuBusySeconds(). Call it from the
/// completion handler of command buffers not submitted through a Scheduler.
void AccountGpuTime(MTL::CommandBuffer* buffer);

/// One attachment of a RenderPass. Holds a reference to the texture, so a recorded pass keeps
/// its attachments alive until it has been encoded.
struct RenderAttachment {
    Ref<MTL::Texture> texture;
    u32 level{};
    u32 slice{};
    MTL::LoadAction load{MTL::LoadActionLoad};
    MTL::StoreAction store{MTL::StoreActionStore};
};

/// Render pass description recorded by value (no MTL::RenderPassDescriptor is created unless a
/// new render encoder is needed). A pass whose attachments all use LoadActionLoad continues the
/// open render encoder when that encoder was opened for the same attachments and store actions.
struct RenderPass {
    RenderAttachment color;
    RenderAttachment depth;
    RenderAttachment stencil;
    MTL::ClearColor clear_color{0.0, 0.0, 0.0, 0.0};
};

/// Encoding state of the scheduler: the command buffer being recorded and its open encoder.
/// Only recorded commands (Scheduler::Record) use it, on the recording thread.
///
/// At most one encoder is open at a time; requesting a different encoder kind ends the active
/// one.
class CommandContext {
public:
    CommandContext(const CommandContext&) = delete;
    CommandContext& operator=(const CommandContext&) = delete;

    /// Returns the command buffer being recorded, creating one if needed.
    [[nodiscard]] MTL::CommandBuffer* CommandBuffer();

    /// Ends any open encoder and returns a blit encoder on the current command buffer.
    [[nodiscard]] MTL::BlitCommandEncoder* BlitEncoder();

    /// Ends any open encoder and returns a compute encoder on the current command buffer.
    [[nodiscard]] MTL::ComputeCommandEncoder* ComputeEncoder();

    /// Returns a render encoder for the given pass. If a render encoder for an identical pass
    /// (same attachments, load actions "load", no clears) is already open it is reused.
    [[nodiscard]] MTL::RenderCommandEncoder* RenderEncoder(MTL::RenderPassDescriptor* pass);
    [[nodiscard]] MTL::RenderCommandEncoder* RenderEncoder(const RenderPass& pass);

    /// Ends the currently open encoder, if any.
    void EndEncoding();

private:
    friend class Scheduler;

    enum class EncoderType : u32 {
        None,
        Blit,
        Compute,
        Render,
    };

    explicit CommandContext(const Instance& instance);

    [[nodiscard]] bool HasWork() const noexcept {
        return command_buffer || active_encoder;
    }

    MTL::RenderCommandEncoder* OpenRenderEncoder(MTL::RenderPassDescriptor* pass);

    const Instance& instance;
    Ref<MTL::CommandBuffer> command_buffer;
    Ref<MTL::CommandEncoder> active_encoder;
    EncoderType active_type{EncoderType::None};
    /// Pass of the open render encoder: a private descriptor copy (descriptor requests) or
    /// the RenderPass it was opened for (has_active_info).
    Ref<MTL::RenderPassDescriptor> active_pass;
    RenderPass active_info;
    bool has_active_info{};
    /// Encoders ended during the current command buffer. Kept alive until it is committed so
    /// that a new encoder never reuses the address of one handed out earlier in the same buffer.
    std::vector<Ref<MTL::CommandEncoder>> retired_encoders;
};

/// Records work into Metal command buffers and tracks GPU progress with monotonically
/// increasing ticks (backed by an MTL::SharedEvent).
///
/// Deferred encoding (same model as the Vulkan scheduler and its worker thread): the emulation
/// thread records closures (Record) into chunks of a closure buffer; a recording thread executes
/// them in order and does all the Metal encoding, the timeline signal and the commits.
/// Closures must capture everything they use by value and keep the Metal objects they reference
/// alive (Ref); objects whose lifetime exceeds the scheduler's drain points (pipeline cache
/// entries, stream buffers) may be referenced raw. They must never call back into the Scheduler.
///
/// Tick semantics (same as the Vulkan scheduler), with ticks assigned at record time:
///  - CurrentTick() is the tick that the command buffer currently being recorded will signal.
///  - Flush() records the commit of that command buffer and advances CurrentTick() by one.
///  - IsFree(t) is true once the GPU has completed all work up to and including tick t.
///  - Wait(t) and Finish() first wait for the recording thread to have committed tick t (so
///    every closure recorded before it has been executed).
///
/// AZAHAR_MTL_EXP_SYNC_RECORD=1 (read at construction) executes closures immediately on the
/// recording caller's thread instead (A/B comparisons, debugging).
///
/// The Get*Encoder()/GetCommandBuffer() accessors are the synchronous escape hatch: they wait
/// for the recording thread to be idle and return the encoder for immediate use on the calling
/// thread, which must be the thread that records. Owner: Agent A.
class Scheduler {
public:
    explicit Scheduler(const Instance& instance);
    ~Scheduler();

    Scheduler(const Scheduler&) = delete;
    Scheduler& operator=(const Scheduler&) = delete;

    /// Records a closure `void(CommandContext&)` executed in order on the recording thread.
    template <typename T>
    void Record(T&& command) {
        if (!use_worker_thread) {
            AutoreleasePool pool;
            command(context);
            return;
        }
        if (chunk->Record(command)) {
            return;
        }
        DispatchWork();
        const bool recorded = chunk->Record(command);
        ASSERT(recorded);
    }

    /// Sends the recorded closures to the recording thread.
    void DispatchWork();

    /// Waits until the recording thread executed every recorded closure. Afterwards the
    /// encoding state may be used directly by the calling thread.
    void WaitWorker();

    /// Waits for the recording thread to be idle and returns the command buffer being recorded.
    [[nodiscard]] MTL::CommandBuffer* GetCommandBuffer();

    /// Waits for the recording thread to be idle, ends any open encoder and returns a blit
    /// encoder on the current command buffer.
    [[nodiscard]] MTL::BlitCommandEncoder* GetBlitEncoder();

    /// Same for a compute encoder.
    [[nodiscard]] MTL::ComputeCommandEncoder* GetComputeEncoder();

    /// Same for a render encoder (an identical open load pass is reused).
    [[nodiscard]] MTL::RenderCommandEncoder* GetRenderEncoder(MTL::RenderPassDescriptor* pass);

    /// Records the end of the currently open encoder.
    void EndEncoding();

    /// Records the commit of the current command buffer, without waiting.
    void Flush();

    /// Commits the current command buffer and blocks until the GPU finished it.
    void Finish();

    /// Blocks until IsFree(tick). Flushes first if tick is the current tick.
    void Wait(u64 tick);

    [[nodiscard]] u64 CurrentTick() const noexcept {
        return current_tick;
    }

    [[nodiscard]] bool IsFree(u64 tick) const;

    /// True when closures run on a recording thread (false with AZAHAR_MTL_EXP_SYNC_RECORD=1).
    [[nodiscard]] bool IsAsync() const noexcept {
        return use_worker_thread;
    }

    /// Called on the calling thread by Flush(), right before the commit is recorded.
    void RegisterOnSubmit(std::function<void()>&& func) {
        on_submit = std::move(func);
    }

private:
    class Command {
    public:
        virtual ~Command() = default;
        virtual void Execute(CommandContext& context) = 0;

        Command* GetNext() const noexcept {
            return next;
        }
        void SetNext(Command* next_) noexcept {
            next = next_;
        }

    private:
        Command* next = nullptr;
    };

    template <typename T>
    class TypedCommand final : public Command {
    public:
        explicit TypedCommand(T&& command_) : command{std::move(command_)} {}
        ~TypedCommand() override = default;

        TypedCommand(TypedCommand&&) = delete;
        TypedCommand& operator=(TypedCommand&&) = delete;

        void Execute(CommandContext& context) override {
            command(context);
        }

    private:
        T command;
    };

    /// Fixed-size buffer of recorded closures, executed and recycled as a whole (no allocation
    /// per closure).
    class CommandChunk final {
    public:
        void ExecuteAll(CommandContext& context);

        template <typename T>
        bool Record(T& command) {
            using FuncType = TypedCommand<std::decay_t<T>>;
            static_assert(sizeof(FuncType) < sizeof(data), "Command is too large");

            const std::size_t offset = Common::AlignUp(command_offset, alignof(FuncType));
            if (offset > sizeof(data) - sizeof(FuncType)) {
                return false;
            }
            Command* const current_last = last;
            last = new (data.data() + offset) FuncType(std::move(command));
            if (current_last) {
                current_last->SetNext(last);
            } else {
                first = last;
            }
            command_offset = offset + sizeof(FuncType);
            return true;
        }

        [[nodiscard]] bool Empty() const noexcept {
            return first == nullptr;
        }

    private:
        Command* first = nullptr;
        Command* last = nullptr;
        std::size_t command_offset = 0;
        alignas(std::max_align_t) std::array<u8, 0x20000> data{};
    };

    void WorkerThread();

    void AcquireNewChunk();

    /// Recording thread: ends the active encoder, signals `tick` and commits the command buffer.
    void SubmitExecution(u64 tick);

    /// Blocks until the recording thread committed the command buffer of `tick`.
    void WaitCommitted(u64 tick);

    /// Blocks until the timeline reached `tick`. The tick must have been committed.
    void WaitForTick(u64 tick);

    /// Releases the references to submitted command buffers that completed.
    void PruneSubmitted();

private:
    const Instance& instance;
    Ref<MTL::SharedEvent> timeline;
    CommandContext context;
    u64 current_tick{1};
    std::function<void()> on_submit;
    bool use_worker_thread{};

    /// Committed command buffers not known to be complete (recording thread; waits on systems
    /// without MTLSharedEvent waits).
    std::mutex submitted_mutex;
    std::deque<std::pair<u64, Ref<MTL::CommandBuffer>>> submitted;

    /// Last tick whose command buffer was committed.
    std::atomic<u64> committed_tick{0};
    std::mutex commit_mutex;
    std::condition_variable commit_cv;

    std::unique_ptr<CommandChunk> chunk;
    std::queue<std::unique_ptr<CommandChunk>> work_queue;
    std::vector<std::unique_ptr<CommandChunk>> chunk_reserve;
    std::mutex execution_mutex;
    std::mutex reserve_mutex;
    std::mutex queue_mutex;
    std::condition_variable work_cv;
    std::condition_variable idle_cv;
    bool stop_worker{};
    std::thread worker_thread;
};

} // namespace Metal
