// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include "video_core/renderer_metal/mtl_common.h"

namespace Metal {

class Instance;
class Scheduler;

/// GPU helpers for operations Metal has no direct equivalent for: depth/stencil <-> color
/// reinterpretation, D24S8 packing for downloads, filtered scaling blits.
/// Owner: Agent B. The public API beyond the constructor is designed by Agent B.
class BlitHelper {
public:
    explicit BlitHelper(const Instance& instance, Scheduler& scheduler);
    ~BlitHelper();

    BlitHelper(const BlitHelper&) = delete;
    BlitHelper& operator=(const BlitHelper&) = delete;

private:
    const Instance& instance;
    Scheduler& scheduler;
};

} // namespace Metal
