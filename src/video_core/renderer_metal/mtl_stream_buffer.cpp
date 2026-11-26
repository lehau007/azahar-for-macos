// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// STUB (Phase 0). Owner: Agent A.

#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/renderer_metal/mtl_stream_buffer.h"

namespace Metal {

StreamBuffer::StreamBuffer(const Instance& instance_, Scheduler& scheduler_, u64 size,
                           BufferType type_)
    : instance{instance_}, scheduler{scheduler_}, buffer_size{size}, type{type_} {}

StreamBuffer::~StreamBuffer() = default;

std::tuple<u8*, u32, bool> StreamBuffer::Map(u32, u64) {
    return {nullptr, 0, false};
}

void StreamBuffer::Commit(u32) {}

} // namespace Metal
