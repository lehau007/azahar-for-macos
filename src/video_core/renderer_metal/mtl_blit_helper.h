// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <span>
#include <unordered_map>
#include "common/common_types.h"
#include "common/math_util.h"
#include "common/vector_math.h"
#include "video_core/rasterizer_cache/pixel_format.h"
#include "video_core/renderer_metal/mtl_common.h"

namespace Metal {

class Instance;
class Scheduler;

/// GPU helpers for operations Metal has no direct equivalent for: scaled/filtered blits,
/// partial clears, depth/stencil <-> color reinterpretation.
///
/// Every operation is a single full-viewport triangle drawn into the destination rectangle with
/// a small runtime-compiled MSL library. Coordinates follow the rasterizer cache convention:
/// rect.bottom/rect.top are texture rows (bottom <= top unless the rectangle is flipped) and
/// texture row 0 is the first row of the texture. Owner: Agent B.
class BlitHelper {
public:
    /// A rectangle of one level/slice of a texture.
    struct Region {
        MTL::Texture* texture{};
        u32 level{};
        u32 slice{};
        Common::Rectangle<u32> rect{};
    };

    explicit BlitHelper(const Instance& instance, Scheduler& scheduler);
    ~BlitHelper();

    BlitHelper(const BlitHelper&) = delete;
    BlitHelper& operator=(const BlitHelper&) = delete;

    /// Color blit with format conversion. Flipped source rectangles flip the image. With
    /// linear = false every destination pixel copies exactly one source texel (nearest), so
    /// integer scale round trips are bit exact. Source and destination must be different
    /// textures.
    void BlitColor(const Region& src, const Region& dst, bool linear);

    /// Nearest blit between two textures of the same depth(/stencil) format.
    void BlitDepthStencil(const Region& src, const Region& dst);

    /// Fills the destination rectangle with a constant.
    void ClearColor(const Region& dst, const Common::Vec4f& color);
    void ClearDepthStencil(const Region& dst, float depth, u8 stencil);

    /// Reinterprets the PICA memory representation of the source pixels as dst_format, pixel
    /// by pixel (both formats must have the same bits per pixel). Returns false for format
    /// pairs that are not supported (4-bit and compressed formats).
    bool Reinterpret(const Region& src, VideoCore::PixelFormat src_format, const Region& dst,
                     VideoCore::PixelFormat dst_format);

private:
    enum class Program : u32 {
        BlitNearest,
        BlitLinear,
        BlitDepth,
        BlitDepthStencil,
        ClearColor,
        ClearDepth,
        ClearDepthStencil,
        ReinterpretColorToColor,
        ReinterpretDepthToColor,
        ReinterpretDepthStencilToColor,
        ReinterpretColorToDepth,
        ReinterpretColorToDepthStencil,
        Count,
    };

    struct Params;

    MTL::RenderPipelineState* GetPipeline(Program program, MTL::PixelFormat color,
                                          MTL::PixelFormat depth, MTL::PixelFormat stencil);

    void Draw(Program program, const Region& dst, const Params& params,
              std::span<MTL::Texture* const> textures, bool linear);

private:
    const Instance& instance;
    Scheduler& scheduler;
    Ref<MTL::Library> library;
    Ref<MTL::Function> vertex_function;
    std::array<Ref<MTL::Function>, static_cast<std::size_t>(Program::Count)> fragment_functions;
    std::unordered_map<u64, Ref<MTL::RenderPipelineState>> pipelines;
    Ref<MTL::DepthStencilState> depth_stencil_write;
    Ref<MTL::DepthStencilState> depth_write;
    Ref<MTL::DepthStencilState> depth_stencil_none;
    Ref<MTL::SamplerState> linear_sampler;
};

/// True for Metal depth or depth/stencil formats.
[[nodiscard]] bool IsDepthFormat(MTL::PixelFormat format);

/// True for Metal formats with a stencil plane.
[[nodiscard]] bool HasStencil(MTL::PixelFormat format);

} // namespace Metal
