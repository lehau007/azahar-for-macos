// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <string>
#include "common/common_types.h"
#include "video_core/renderer_metal/mtl_common.h"

namespace Metal {

/// Owns the Metal device and command queue and reports device capabilities.
/// Owner: Agent A.
class Instance {
public:
    /// Uses MTL::CreateSystemDefaultDevice(). IsValid() is false when no device exists.
    Instance();
    ~Instance();

    Instance(const Instance&) = delete;
    Instance& operator=(const Instance&) = delete;

    [[nodiscard]] bool IsValid() const noexcept {
        return device.get() != nullptr;
    }

    [[nodiscard]] MTL::Device* GetDevice() const noexcept {
        return device.get();
    }

    [[nodiscard]] MTL::CommandQueue* GetQueue() const noexcept {
        return queue.get();
    }

    [[nodiscard]] std::string GetDeviceName() const;

    /// True on Apple GPU family 7+ (M1 and later).
    [[nodiscard]] bool IsAppleSilicon() const;

    /// Programmable blending: fragment shaders can read the current attachment color.
    [[nodiscard]] bool SupportsFramebufferFetch() const;

    /// Raster order groups (replacement for fragment shader interlock).
    [[nodiscard]] bool SupportsRasterOrderGroups() const;

    /// Atomic operations on r32uint textures (needed for shadow rendering).
    [[nodiscard]] bool SupportsTextureAtomics() const;

    /// Minimum alignment for buffer offsets bound with setVertexBuffer/setFragmentBuffer.
    [[nodiscard]] u32 GetBufferOffsetAlignment() const;

private:
    Ref<MTL::Device> device;
    Ref<MTL::CommandQueue> queue;
};

} // namespace Metal
