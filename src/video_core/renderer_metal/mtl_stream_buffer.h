// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <tuple>
#include <vector>
#include "common/common_types.h"
#include "video_core/renderer_metal/mtl_common.h"

namespace Metal {

class Instance;
class Scheduler;

enum class BufferType : u32 {
    Upload = 0,   ///< CPU writes, GPU reads (vertices, uniforms, texture uploads)
    Download = 1, ///< GPU writes, CPU reads (texture downloads)
    Stream = 2,   ///< Same as Upload
};

/// Ring buffer in shared (unified) memory. Map() never returns memory the GPU may still be
/// reading: when the ring wraps it waits on the scheduler tick that last used that range.
/// Owner: Agent A.
class StreamBuffer final {
public:
    explicit StreamBuffer(const Instance& instance, Scheduler& scheduler, u64 size,
                          BufferType type = BufferType::Stream);
    ~StreamBuffer();

    StreamBuffer(const StreamBuffer&) = delete;
    StreamBuffer& operator=(const StreamBuffer&) = delete;

    /// Reserves `size` bytes aligned to `alignment`.
    /// Returns {pointer, offset in buffer, invalidated (true if the ring wrapped)}.
    [[nodiscard]] std::tuple<u8*, u32, bool> Map(u32 size, u64 alignment);

    /// Commits `size` bytes (<= the mapped size) of the last Map().
    void Commit(u32 size);

    [[nodiscard]] MTL::Buffer* Handle() const noexcept {
        return buffer.get();
    }

    [[nodiscard]] u64 Size() const noexcept {
        return buffer_size;
    }

private:
    /// Waits for the watches of the previous lap that overlap [0, requested_upper_bound).
    void WaitPendingOperations(u64 requested_upper_bound);

private:
    struct Watch {
        u64 tick{};
        u64 upper_bound{};
    };

    const Instance& instance;
    Scheduler& scheduler;
    Ref<MTL::Buffer> buffer;
    u8* mapped{};
    u64 buffer_size{};
    BufferType type;
    u32 offset{};
    u32 mapped_size{};
    std::vector<Watch> current_watches;
    std::vector<Watch> previous_watches;
    std::size_t wait_cursor{};
    u64 wait_bound{};
};

} // namespace Metal
