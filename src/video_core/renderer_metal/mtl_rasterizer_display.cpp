// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// Owner: Agent G. Kept apart from mtl_rasterizer.cpp (Agent D) so both can work in parallel.

#include <algorithm>
#include "video_core/pica/regs_external.h"
#include "video_core/renderer_metal/mtl_rasterizer.h"

namespace Metal {

bool RasterizerMetal::AccelerateDisplay(const Pica::FramebufferConfig& config,
                                        PAddr framebuffer_addr, u32 pixel_stride,
                                        ScreenInfo& screen_info) {
    if (framebuffer_addr == 0) [[unlikely]] {
        return false;
    }

    VideoCore::SurfaceParams src_params;
    src_params.addr = framebuffer_addr;
    src_params.width = std::min(config.width.Value(), pixel_stride);
    src_params.height = config.height;
    src_params.stride = pixel_stride;
    src_params.is_tiled = false;
    src_params.pixel_format = VideoCore::PixelFormatFromGPUPixelFormat(config.color_format);
    src_params.UpdateParams();

    const auto [src_surface_id, src_rect] =
        res_cache.GetSurfaceSubRect(src_params, VideoCore::ScaleMatch::Ignore, true);
    if (!src_surface_id) {
        return false;
    }

    Surface& src_surface = res_cache.GetSurface(src_surface_id);
    MTL::Texture* texture = src_surface.Texture();
    if (!texture) {
        return false;
    }
    const u32 scaled_width = src_surface.GetScaledWidth();
    const u32 scaled_height = src_surface.GetScaledHeight();

    // Same convention as the Vulkan backend: left/right are rows (v), top/bottom columns (u).
    // Texture row 0 is the first row of the surface in memory.
    screen_info.texcoords = Common::Rectangle<f32>(
        static_cast<f32>(src_rect.bottom) / static_cast<f32>(scaled_height),
        static_cast<f32>(src_rect.left) / static_cast<f32>(scaled_width),
        static_cast<f32>(src_rect.top) / static_cast<f32>(scaled_height),
        static_cast<f32>(src_rect.right) / static_cast<f32>(scaled_width));
    screen_info.texture = texture;
    return true;
}

} // namespace Metal
