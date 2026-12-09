// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include "common/assert.h"
#include "common/common_types.h"
#include "video_core/custom_textures/custom_format.h"
#include "video_core/pica/regs_texturing.h"
#include "video_core/rasterizer_cache/pixel_format.h"
#include "video_core/renderer_metal/mtl_common.h"

/// PICA -> Metal format and sampler state tables. Owner: Agent B.
namespace PicaToMTL {

/// How the pixel data of a surface is laid out in the staging buffer and on the GPU.
enum class StagingLayout : u32 {
    Direct,       ///< Staging bytes are copied to the texture as is.
    D24ToFloat,   ///< Staging holds u32 (low 24 bits = depth); the texture is Depth32Float.
    D24S8ToFloat, ///< Staging holds u32 (depth << 8 | stencil); the texture is
                  ///< Depth32Float_Stencil8. 5 bytes per pixel are reserved to deinterleave.
};

struct FormatInfo {
    MTL::PixelFormat native = MTL::PixelFormatInvalid;
    /// Bytes per pixel the rasterizer cache allocates in the staging buffer.
    u32 staging_bpp = 0;
    /// Bytes per pixel of the native texture format (per plane for depth/stencil).
    u32 native_bpp = 0;
    /// Uploads/downloads use the converted (RGBA8 host order) variant of the CPU texture codec.
    bool needs_conversion = false;
    StagingLayout layout = StagingLayout::Direct;
    bool is_depth = false;
    bool has_stencil = false;
};

/**
 * Returns the host representation of a PICA pixel format.
 *
 * Choices (all chosen so that memory -> texture -> memory is bit exact):
 *  - RGBA8: PICA stores ABGR byte order; no Metal format matches, so the CPU codec swaps to
 *    RGBA8Unorm (needs_conversion).
 *  - RGB8: no 3-byte Metal format; the codec expands to RGBA8Unorm with alpha = 255.
 *  - RGB565 / RGB5A1 / RGBA4: PICA packs them MSB first (R in the top bits) into a little
 *    endian u16. Metal names packed formats LSB first, so B5G6R5Unorm / A1BGR5Unorm /
 *    ABGR4Unorm have exactly the PICA bit layout and the raw u16 is uploaded unchanged. These
 *    formats only exist on Apple GPUs; elsewhere they fall back to RGBA8 + codec conversion.
 *  - Texture formats (IA8 ... ETC1A4): the codec always decodes them to RGBA8.
 *  - D16: Depth16Unorm, raw copy.
 *  - D24: no 24-bit depth on Apple GPUs. Depth32Float; the u24 <-> float conversion is done
 *    here (not by the codec, whose float conversion truncates and is not exact).
 *  - D24S8: Depth32Float_Stencil8; depth and stencil are deinterleaved on the CPU and copied
 *    per plane (MTLBlitOptionDepthFromDepthStencil / StencilFromDepthStencil).
 */
inline FormatInfo GetFormatInfo(VideoCore::PixelFormat format, bool packed16_supported) {
    using VideoCore::PixelFormat;
    const FormatInfo rgba8_converted{
        .native = MTL::PixelFormatRGBA8Unorm,
        .staging_bpp = 4,
        .native_bpp = 4,
        .needs_conversion = true,
    };
    const auto packed16 = [&](MTL::PixelFormat native) {
        if (!packed16_supported) {
            return rgba8_converted;
        }
        return FormatInfo{.native = native, .staging_bpp = 2, .native_bpp = 2};
    };

    switch (format) {
    case PixelFormat::RGBA8:
    case PixelFormat::RGB8:
        return rgba8_converted;
    case PixelFormat::RGB5A1:
        return packed16(MTL::PixelFormatA1BGR5Unorm);
    case PixelFormat::RGB565:
        return packed16(MTL::PixelFormatB5G6R5Unorm);
    case PixelFormat::RGBA4:
        return packed16(MTL::PixelFormatABGR4Unorm);
    case PixelFormat::IA8:
    case PixelFormat::RG8:
    case PixelFormat::I8:
    case PixelFormat::A8:
    case PixelFormat::IA4:
    case PixelFormat::I4:
    case PixelFormat::A4:
    case PixelFormat::ETC1:
    case PixelFormat::ETC1A4:
        // Always decoded to RGBA8 by the codec; the converted tables do not exist for these.
        return FormatInfo{.native = MTL::PixelFormatRGBA8Unorm, .staging_bpp = 4, .native_bpp = 4};
    case PixelFormat::D16:
        return FormatInfo{
            .native = MTL::PixelFormatDepth16Unorm,
            .staging_bpp = 2,
            .native_bpp = 2,
            .is_depth = true,
        };
    case PixelFormat::D24:
        return FormatInfo{
            .native = MTL::PixelFormatDepth32Float,
            .staging_bpp = 4,
            .native_bpp = 4,
            .layout = StagingLayout::D24ToFloat,
            .is_depth = true,
        };
    case PixelFormat::D24S8:
        return FormatInfo{
            .native = MTL::PixelFormatDepth32Float_Stencil8,
            .staging_bpp = 5,
            .native_bpp = 4,
            .layout = StagingLayout::D24S8ToFloat,
            .is_depth = true,
            .has_stencil = true,
        };
    default:
        return FormatInfo{};
    }
}

struct CustomFormatInfo {
    MTL::PixelFormat native = MTL::PixelFormatInvalid;
    u32 block_width = 1;
    u32 block_height = 1;
    u32 block_bytes = 4;
};

inline CustomFormatInfo GetCustomFormatInfo(VideoCore::CustomPixelFormat format) {
    using VideoCore::CustomPixelFormat;
    switch (format) {
    case CustomPixelFormat::RGBA8:
        return {MTL::PixelFormatRGBA8Unorm, 1, 1, 4};
    case CustomPixelFormat::BC1:
        return {MTL::PixelFormatBC1_RGBA, 4, 4, 8};
    case CustomPixelFormat::BC3:
        return {MTL::PixelFormatBC3_RGBA, 4, 4, 16};
    case CustomPixelFormat::BC5:
        return {MTL::PixelFormatBC5_RGUnorm, 4, 4, 16};
    case CustomPixelFormat::BC7:
        return {MTL::PixelFormatBC7_RGBAUnorm, 4, 4, 16};
    case CustomPixelFormat::ASTC4:
        return {MTL::PixelFormatASTC_4x4_LDR, 4, 4, 16};
    case CustomPixelFormat::ASTC6:
        return {MTL::PixelFormatASTC_6x6_LDR, 6, 6, 16};
    case CustomPixelFormat::ASTC8:
        return {MTL::PixelFormatASTC_8x6_LDR, 8, 6, 16};
    default:
        return {};
    }
}

/// Converts a PICA 24-bit depth value to the float stored in Depth32Float textures.
/// IEEE single division is correctly rounded, so the result is the nearest float to d / M and
/// DepthFromFloat recovers d exactly.
inline float DepthToFloat(u32 d24) {
    return static_cast<float>(d24 & 0xFFFFFF) / 16777215.0f;
}

/// Converts a Depth32Float value back to PICA 24-bit depth (round to nearest). f * M is exact in
/// double precision (24 bit x 24 bit mantissas), so this is the exact inverse of DepthToFloat.
inline u32 DepthFromFloat(float f) {
    const double scaled = static_cast<double>(f) * 16777215.0;
    if (!(scaled > 0.0)) {
        return 0;
    }
    if (scaled >= 16777215.0) {
        return 0xFFFFFF;
    }
    return static_cast<u32>(scaled + 0.5);
}

inline MTL::SamplerMinMagFilter TextureFilterMode(
    Pica::TexturingRegs::TextureConfig::TextureFilter mode) {
    using TextureFilter = Pica::TexturingRegs::TextureConfig::TextureFilter;
    switch (mode) {
    case TextureFilter::Linear:
        return MTL::SamplerMinMagFilterLinear;
    case TextureFilter::Nearest:
        return MTL::SamplerMinMagFilterNearest;
    default:
        UNIMPLEMENTED_MSG("Unknown texture filtering mode {}", mode);
        return MTL::SamplerMinMagFilterLinear;
    }
}

inline MTL::SamplerMipFilter TextureMipFilterMode(
    Pica::TexturingRegs::TextureConfig::TextureFilter mode) {
    using TextureFilter = Pica::TexturingRegs::TextureConfig::TextureFilter;
    switch (mode) {
    case TextureFilter::Linear:
        return MTL::SamplerMipFilterLinear;
    case TextureFilter::Nearest:
        return MTL::SamplerMipFilterNearest;
    default:
        UNIMPLEMENTED_MSG("Unknown texture mip filtering mode {}", mode);
        return MTL::SamplerMipFilterLinear;
    }
}

/// Metal has no custom border colors: the fragment shader substitutes the PICA border color for
/// coordinates outside the texture. The sampler border color only matters for linear filtering at
/// the edge (see Sampler). ClampToEdge2 / ClampToBorder2 repeat negative coordinates, which the
/// shader emulates, and clamp positive ones.
inline MTL::SamplerAddressMode WrapMode(Pica::TexturingRegs::TextureConfig::WrapMode mode) {
    using WrapMode = Pica::TexturingRegs::TextureConfig::WrapMode;
    switch (mode) {
    case WrapMode::ClampToEdge:
    case WrapMode::ClampToEdge2:
    case WrapMode::ClampToBorder2:
        return MTL::SamplerAddressModeClampToEdge;
    case WrapMode::ClampToBorder:
        return MTL::SamplerAddressModeClampToBorderColor;
    case WrapMode::Repeat:
    case WrapMode::Repeat2:
    case WrapMode::Repeat3:
        return MTL::SamplerAddressModeRepeat;
    case WrapMode::MirroredRepeat:
        return MTL::SamplerAddressModeMirrorRepeat;
    default:
        UNIMPLEMENTED_MSG("Unknown texture wrap mode {}", mode);
        return MTL::SamplerAddressModeClampToEdge;
    }
}

} // namespace PicaToMTL
