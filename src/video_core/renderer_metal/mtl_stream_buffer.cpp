// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <limits>
#include <string_view>
#include <utility>
#include <fmt/format.h>
#include "common/alignment.h"
#include "common/assert.h"
#include "video_core/renderer_metal/mtl_instance.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/renderer_metal/mtl_stream_buffer.h"

namespace Metal {

namespace {

std::string_view BufferTypeName(BufferType type) {
    switch (type) {
    case BufferType::Upload:
        return "Upload";
    case BufferType::Download:
        return "Download";
    case BufferType::Stream:
        return "Stream";
    default:
        return "Invalid";
    }
}

} // Anonymous namespace

StreamBuffer::StreamBuffer(const Instance& instance_, Scheduler& scheduler_, u64 size,
                           BufferType type_)
    : instance{instance_}, scheduler{scheduler_}, buffer_size{size}, type{type_} {
    ASSERT_MSG(instance.IsValid(), "Metal stream buffer requires a valid instance");
    ASSERT_MSG(size > 0 && size <= std::numeric_limits<u32>::max(),
               "Invalid stream buffer size {}", size);
    AutoreleasePool pool;
    // Shared storage lives in unified memory: CPU writes are visible to the GPU (and vice
    // versa once the work completed) without explicit flushes.
    buffer = Adopt(instance.GetDevice()->newBuffer(size, MTL::ResourceStorageModeShared));
    ASSERT_MSG(buffer, "Unable to allocate a {} byte stream buffer", size);
    buffer->setLabel(MakeNSString(fmt::format("Stream buffer ({})", BufferTypeName(type))));
    mapped = static_cast<u8*>(buffer->contents());
}

StreamBuffer::~StreamBuffer() = default;

std::tuple<u8*, u32, bool> StreamBuffer::Map(u32 size, u64 alignment) {
    ASSERT_MSG(size <= buffer_size, "Requested size {} exceeds the stream buffer size {}", size,
               buffer_size);
    mapped_size = size;

    if (alignment > 0) {
        offset = Common::AlignUp(offset, alignment);
    }

    bool invalidate{false};
    if (u64{offset} + size > buffer_size) {
        // The ring wrapped. The watches of the lap that just ended guard the memory we are about
        // to reuse. If nothing was committed during that lap, the watches of the lap before
        // still apply and the wait progress through them remains valid.
        invalidate = true;
        offset = 0;
        if (!current_watches.empty()) {
            std::swap(previous_watches, current_watches);
            current_watches.clear();
            wait_cursor = 0;
            wait_bound = 0;
        }
    }

    WaitPendingOperations(u64{offset} + size);
    return std::make_tuple(mapped + offset, offset, invalidate);
}

void StreamBuffer::Commit(u32 size) {
    ASSERT_MSG(size <= mapped_size, "Reserved size {} is too small compared to {}", mapped_size,
               size);
    offset += size;

    // Allocations recorded during the same tick share a single watch.
    const u64 tick = scheduler.CurrentTick();
    if (!current_watches.empty() && current_watches.back().tick == tick) {
        current_watches.back().upper_bound = offset;
    } else {
        current_watches.push_back(Watch{.tick = tick, .upper_bound = offset});
    }
}

void StreamBuffer::WaitPendingOperations(u64 requested_upper_bound) {
    while (requested_upper_bound > wait_bound && wait_cursor < previous_watches.size()) {
        const Watch& watch = previous_watches[wait_cursor];
        wait_bound = watch.upper_bound;
        scheduler.Wait(watch.tick);
        ++wait_cursor;
    }
}

} // namespace Metal
