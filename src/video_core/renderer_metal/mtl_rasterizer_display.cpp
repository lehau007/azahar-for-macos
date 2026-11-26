// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// Owner: Agent G. Kept apart from mtl_rasterizer.cpp (Agent D) so both can work in parallel.

#include "video_core/renderer_metal/mtl_rasterizer.h"

namespace Metal {

bool RasterizerMetal::AccelerateDisplay(const Pica::FramebufferConfig&, PAddr, u32, ScreenInfo&) {
    return false;
}

} // namespace Metal
