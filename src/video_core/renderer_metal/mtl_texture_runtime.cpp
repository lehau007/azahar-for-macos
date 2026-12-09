// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <cstring>
#include <limits>
#include <vector>
#include "common/alignment.h"
#include "common/assert.h"
#include "common/logging/log.h"
#include "video_core/custom_textures/material.h"
#include "video_core/rasterizer_cache/texture_codec.h"
#include "video_core/renderer_metal/mtl_blit_helper.h"
#include "video_core/renderer_metal/mtl_instance.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/renderer_metal/mtl_texture_runtime.h"

namespace Metal {

namespace {

using VideoCore::PixelFormat;
using VideoCore::SurfaceType;
using VideoCore::TextureType;
using PicaToMTL::StagingLayout;

constexpr u64 UPLOAD_BUFFER_SIZE = 64 * 1024 * 1024;
constexpr u64 DOWNLOAD_BUFFER_SIZE = 16 * 1024 * 1024;

/// Converts the cache's (left, bottom, extent) copy description into a rectangle.
Common::Rectangle<u32> MakeRect(VideoCore::Offset offset, VideoCore::Extent extent) {
    return Common::Rectangle<u32>{offset.x, offset.y + extent.height, offset.x + extent.width,
                                  offset.y};
}

u32 LevelSize(NS::UInteger size, u32 level) {
    return std::max<u32>(static_cast<u32>(size) >> level, 1u);
}

/// Deinterleaves staging data in place for the depth/stencil upload copies. Returns the offset
/// of the stencil plane (D24S8) or 0.
u32 PrepareDepthUpload(StagingLayout layout, std::span<u8> mapped, u32 num_pixels) {
    u8* data = mapped.data();
    switch (layout) {
    case StagingLayout::D24ToFloat:
        for (u32 i = 0; i < num_pixels; ++i) {
            const u32 d24 = VideoCore::LoadFromBytes<u32>(data + 4 * i);
            VideoCore::StoreToBytes(data + 4 * i, PicaToMTL::DepthToFloat(d24));
        }
        return 0;
    case StagingLayout::D24S8ToFloat: {
        u8* stencil = data + 4 * num_pixels;
        for (u32 i = 0; i < num_pixels; ++i) {
            const u32 d24s8 = VideoCore::LoadFromBytes<u32>(data + 4 * i);
            stencil[i] = static_cast<u8>(d24s8 & 0xFF);
            VideoCore::StoreToBytes(data + 4 * i, PicaToMTL::DepthToFloat(d24s8 >> 8));
        }
        return 4 * num_pixels;
    }
    default:
        return 0;
    }
}

/// Inverse of PrepareDepthUpload, run on the CPU once the download copies completed.
void FinishDepthDownload(StagingLayout layout, std::span<u8> mapped, u32 num_pixels) {
    u8* data = mapped.data();
    switch (layout) {
    case StagingLayout::D24ToFloat:
        for (u32 i = 0; i < num_pixels; ++i) {
            const float depth = VideoCore::LoadFromBytes<float>(data + 4 * i);
            VideoCore::StoreToBytes(data + 4 * i, PicaToMTL::DepthFromFloat(depth));
        }
        break;
    case StagingLayout::D24S8ToFloat: {
        const u8* stencil = data + 4 * num_pixels;
        for (u32 i = 0; i < num_pixels; ++i) {
            const float depth = VideoCore::LoadFromBytes<float>(data + 4 * i);
            const u32 value = (PicaToMTL::DepthFromFloat(depth) << 8) | stencil[i];
            VideoCore::StoreToBytes(data + 4 * i, value);
        }
        break;
    }
    default:
        break;
    }
}

} // Anonymous namespace

TextureRuntime::TextureRuntime(const Instance& instance_, Scheduler& scheduler_)
    : instance{instance_}, scheduler{scheduler_},
      blit_helper{std::make_unique<BlitHelper>(instance, scheduler)},
      upload_buffer{instance, scheduler, UPLOAD_BUFFER_SIZE, BufferType::Upload},
      download_buffer{instance, scheduler, DOWNLOAD_BUFFER_SIZE, BufferType::Download},
      packed16_supported{instance.GetDevice()->supportsFamily(MTL::GPUFamilyApple1)} {}

TextureRuntime::~TextureRuntime() = default;

PicaToMTL::FormatInfo TextureRuntime::GetFormatInfo(VideoCore::PixelFormat format) const {
    return PicaToMTL::GetFormatInfo(format, packed16_supported);
}

bool TextureRuntime::SupportsCustomFormat(VideoCore::CustomPixelFormat pixel_format) const {
    MTL::Device* device = instance.GetDevice();
    switch (pixel_format) {
    case VideoCore::CustomPixelFormat::RGBA8:
        return true;
    case VideoCore::CustomPixelFormat::BC1:
    case VideoCore::CustomPixelFormat::BC3:
    case VideoCore::CustomPixelFormat::BC5:
    case VideoCore::CustomPixelFormat::BC7:
        return device->supportsBCTextureCompression();
    case VideoCore::CustomPixelFormat::ASTC4:
    case VideoCore::CustomPixelFormat::ASTC6:
    case VideoCore::CustomPixelFormat::ASTC8:
        return device->supportsFamily(MTL::GPUFamilyApple2);
    default:
        return false;
    }
}

u64 TextureRuntime::GetResourceTick() {
    return scheduler.CurrentTick();
}

u64 TextureRuntime::GetResourceFreeTick() {
    // Few command buffers are in flight, so walking back to the last completed one is cheap.
    u64 tick = scheduler.CurrentTick() - 1;
    while (tick > 0 && !scheduler.IsFree(tick)) {
        --tick;
    }
    return tick;
}

void TextureRuntime::Finish() {
    scheduler.Finish();
}

VideoCore::StagingData TextureRuntime::FindStaging(u32 size, bool upload) {
    StreamBuffer& buffer = upload ? upload_buffer : download_buffer;
    const auto [data, offset, invalidate] = buffer.Map(size, 16);
    return VideoCore::StagingData{
        .size = size,
        .offset = offset,
        .mapped = std::span{data, size},
    };
}

Ref<MTL::Texture> TextureRuntime::CreateTexture(u32 width, u32 height, u32 levels,
                                                TextureType type, MTL::PixelFormat format,
                                                u8 samples, std::string_view label) const {
    AutoreleasePool pool;
    MTL::TextureDescriptor* desc = MTL::TextureDescriptor::alloc()->init();
    if (samples > 1) {
        desc->setTextureType(MTL::TextureType2DMultisample);
        desc->setSampleCount(samples);
        levels = 1;
    } else if (type == TextureType::CubeMap) {
        desc->setTextureType(MTL::TextureTypeCube);
    } else {
        desc->setTextureType(MTL::TextureType2D);
    }
    desc->setPixelFormat(format);
    desc->setWidth(width);
    desc->setHeight(height);
    desc->setMipmapLevelCount(levels);
    desc->setStorageMode(MTL::StorageModePrivate);

    const bool is_compressed =
        format == MTL::PixelFormatBC1_RGBA || format == MTL::PixelFormatBC3_RGBA ||
        format == MTL::PixelFormatBC5_RGUnorm || format == MTL::PixelFormatBC7_RGBAUnorm ||
        format == MTL::PixelFormatASTC_4x4_LDR || format == MTL::PixelFormatASTC_6x6_LDR ||
        format == MTL::PixelFormatASTC_8x6_LDR;
    MTL::TextureUsage usage = MTL::TextureUsageShaderRead;
    if (!is_compressed) {
        // PixelFormatView: stencil views of depth/stencil textures, r32uint storage views of
        // RGBA8 textures.
        usage |= MTL::TextureUsageRenderTarget | MTL::TextureUsagePixelFormatView;
    }
    if (format == MTL::PixelFormatRGBA8Unorm && samples == 1) {
        usage |= MTL::TextureUsageShaderWrite;
    }
    desc->setUsage(usage);

    Ref<MTL::Texture> texture = Adopt(instance.GetDevice()->newTexture(desc));
    desc->release();
    ASSERT_MSG(texture, "Failed to allocate a {}x{} texture", width, height);
    if (!label.empty()) {
        texture->setLabel(MakeNSString(label));
    }
    return texture;
}

bool TextureRuntime::Reinterpret(Surface& source, Surface& dest,
                                 const VideoCore::TextureCopy& copy) {
    const PixelFormat src_format = source.pixel_format;
    const PixelFormat dst_format = dest.pixel_format;
    ASSERT_MSG(src_format != dst_format, "Reinterpretation with the same format is invalid");
    if (!source.Texture() || !dest.Texture()) {
        return false;
    }

    const BlitHelper::Region src{
        .texture = source.Texture(),
        .level = copy.src_level,
        .slice = copy.src_layer,
        .rect = MakeRect(copy.src_offset, copy.extent),
    };
    const BlitHelper::Region dst{
        .texture = dest.Texture(),
        .level = copy.dst_level,
        .slice = copy.dst_layer,
        .rect = MakeRect(copy.dst_offset, copy.extent),
    };
    if (blit_helper->Reinterpret(src, src_format, dst, dst_format)) {
        return true;
    }
    LOG_WARNING(Render, "Unimplemented reinterpretation {} -> {}",
                VideoCore::PixelFormatAsString(src_format),
                VideoCore::PixelFormatAsString(dst_format));
    return false;
}

bool TextureRuntime::ClearTexture(Surface& surface, const VideoCore::TextureClear& clear) {
    MTL::Texture* texture = surface.Texture();
    if (!texture) {
        return false;
    }
    const BlitHelper::Region dst{
        .texture = texture,
        .level = clear.texture_level,
        .slice = clear.texture_layer,
        .rect = clear.texture_rect,
    };
    if (surface.info.is_depth) {
        blit_helper->ClearDepthStencil(dst, clear.value.depth, clear.value.stencil);
    } else {
        blit_helper->ClearColor(dst, clear.value.color);
    }
    return true;
}

bool TextureRuntime::CopyTextures(Surface& source, Surface& dest,
                                  std::span<const VideoCore::TextureCopy> copies) {
    MTL::Texture* src_texture = source.Texture();
    MTL::Texture* dst_texture = dest.Texture();
    if (!src_texture || !dst_texture) {
        return false;
    }

    if (src_texture->pixelFormat() != dst_texture->pixelFormat()) {
        // Different host formats cannot be copied byte wise; convert through a nearest blit.
        if (source.info.is_depth || dest.info.is_depth) {
            return false;
        }
        for (const VideoCore::TextureCopy& copy : copies) {
            const VideoCore::TextureBlit blit{
                .src_level = copy.src_level,
                .dst_level = copy.dst_level,
                .src_layer = copy.src_layer,
                .dst_layer = copy.dst_layer,
                .src_rect = MakeRect(copy.src_offset, copy.extent),
                .dst_rect = MakeRect(copy.dst_offset, copy.extent),
            };
            BlitTextures(source, dest, blit);
        }
        return true;
    }

    struct CopyRegion {
        u32 src_layer, src_level, src_x, src_y;
        u32 dst_layer, dst_level, dst_x, dst_y;
        u32 width, height;
    };
    std::vector<CopyRegion> regions;
    regions.reserve(copies.size());
    for (const VideoCore::TextureCopy& copy : copies) {
        // Clamp to both textures so a mismatch (e.g. cube faces of a lower scale) cannot read or
        // write outside a level.
        const u32 src_w = LevelSize(src_texture->width(), copy.src_level);
        const u32 src_h = LevelSize(src_texture->height(), copy.src_level);
        const u32 dst_w = LevelSize(dst_texture->width(), copy.dst_level);
        const u32 dst_h = LevelSize(dst_texture->height(), copy.dst_level);
        if (copy.src_offset.x >= src_w || copy.src_offset.y >= src_h ||
            copy.dst_offset.x >= dst_w || copy.dst_offset.y >= dst_h) {
            continue;
        }
        const u32 width = std::min({copy.extent.width, src_w - copy.src_offset.x,
                                    dst_w - copy.dst_offset.x});
        const u32 height = std::min({copy.extent.height, src_h - copy.src_offset.y,
                                     dst_h - copy.dst_offset.y});
        if (width == 0 || height == 0) {
            continue;
        }
        regions.push_back(CopyRegion{copy.src_layer, copy.src_level, copy.src_offset.x,
                                     copy.src_offset.y, copy.dst_layer, copy.dst_level,
                                     copy.dst_offset.x, copy.dst_offset.y, width, height});
    }
    // Same as before deferred encoding: a blit encoder is opened even when every region was
    // clamped away (it ends the open render pass).
    scheduler.Record([src = Retain(src_texture), dst = Retain(dst_texture),
                      regions = std::move(regions)](CommandContext& ctx) {
        MTL::BlitCommandEncoder* encoder = ctx.BlitEncoder();
        for (const CopyRegion& region : regions) {
            encoder->copyFromTexture(src.get(), region.src_layer, region.src_level,
                                     MTL::Origin::Make(region.src_x, region.src_y, 0),
                                     MTL::Size::Make(region.width, region.height, 1), dst.get(),
                                     region.dst_layer, region.dst_level,
                                     MTL::Origin::Make(region.dst_x, region.dst_y, 0));
        }
    });
    return true;
}

bool TextureRuntime::BlitTextures(Surface& source, Surface& dest,
                                  const VideoCore::TextureBlit& blit) {
    MTL::Texture* src_texture = source.Texture();
    MTL::Texture* dst_texture = dest.Texture();
    if (!src_texture || !dst_texture) {
        return false;
    }

    AutoreleasePool pool;
    BlitHelper::Region src{
        .texture = src_texture,
        .level = blit.src_level,
        .slice = blit.src_layer,
        .rect = blit.src_rect,
    };
    const BlitHelper::Region dst{
        .texture = dst_texture,
        .level = blit.dst_level,
        .slice = blit.dst_layer,
        .rect = blit.dst_rect,
    };

    // A blit within one texture (e.g. between mip levels) cannot sample the render target, so
    // the source rectangle goes through a temporary copy.
    Ref<MTL::Texture> temporary;
    if (src_texture == dst_texture) {
        const Common::Rectangle<u32>& rect = blit.src_rect;
        const u32 x = std::min(rect.left, rect.right);
        const u32 y = std::min(rect.bottom, rect.top);
        const u32 width = rect.GetWidth();
        const u32 height = rect.GetHeight();
        temporary = CreateTexture(width, height, 1, TextureType::Texture2D,
                                  src_texture->pixelFormat(), 1, {});
        scheduler.Record([src = Retain(src_texture), tmp = temporary, layer = blit.src_layer,
                          level = blit.src_level, x, y, width, height](CommandContext& ctx) {
            ctx.BlitEncoder()->copyFromTexture(src.get(), layer, level, MTL::Origin::Make(x, y, 0),
                                               MTL::Size::Make(width, height, 1), tmp.get(), 0, 0,
                                               MTL::Origin::Make(0, 0, 0));
        });
        src.texture = temporary.get();
        src.level = 0;
        src.slice = 0;
        src.rect = Common::Rectangle<u32>{rect.left - x, rect.top - y, rect.right - x,
                                          rect.bottom - y};
    }

    if (source.info.is_depth || dest.info.is_depth) {
        if (src.texture->pixelFormat() != dst_texture->pixelFormat()) {
            return false;
        }
        blit_helper->BlitDepthStencil(src, dst);
        return true;
    }

    // Minification (display transfer downscaling) filters linearly: halving lands every sample
    // exactly between two (or four) texels, which yields the box filter of the PICA. Everything
    // else is nearest so that resolution scaled copies stay exact.
    const bool linear = blit.src_rect.GetWidth() > blit.dst_rect.GetWidth() ||
                        blit.src_rect.GetHeight() > blit.dst_rect.GetHeight();
    blit_helper->BlitColor(src, dst, linear);
    return true;
}

void TextureRuntime::GenerateMipmaps(Surface& surface) {
    if (VideoCore::IsCustomFormatCompressed(surface.custom_format)) {
        LOG_ERROR(Render, "Generating mipmaps for compressed formats unsupported!");
        return;
    }
    MTL::Texture* texture = surface.Texture();
    if (!texture || surface.info.is_depth || texture->mipmapLevelCount() <= 1) {
        return;
    }
    scheduler.Record([texture = Retain(texture)](CommandContext& ctx) {
        ctx.BlitEncoder()->generateMipmaps(texture.get());
    });
}

bool TextureRuntime::NeedsConversion(const Surface& surface) const {
    return surface.info.needs_conversion;
}

Surface::Surface(TextureRuntime& runtime_, const VideoCore::SurfaceParams& params,
                 const VideoCore::SurfaceFlagBits& initial_flag_bits)
    : SurfaceBase{params, initial_flag_bits}, runtime{&runtime_} {
    if (pixel_format == PixelFormat::Invalid) {
        return;
    }

    info = runtime->GetFormatInfo(pixel_format);
    if (True(flags & VideoCore::SurfaceFlagBits::ShadowSource) && !info.is_depth &&
        info.native != MTL::PixelFormatRGBA8Unorm) {
        // Shadow sources are accessed as r32uint storage views and must be RGBA8.
        info = PicaToMTL::FormatInfo{
            .native = MTL::PixelFormatRGBA8Unorm,
            .staging_bpp = 4,
            .native_bpp = 4,
            .needs_conversion = true,
        };
    }
    ASSERT_MSG(info.native != MTL::PixelFormatInvalid && levels >= 1,
               "Texture allocation parameters are invalid");
    CreateTextures();
}

Surface::Surface(TextureRuntime& runtime_, const VideoCore::SurfaceBase& surface,
                 const VideoCore::Material* mat)
    : SurfaceBase{surface}, runtime{&runtime_} {
    const PicaToMTL::CustomFormatInfo custom = PicaToMTL::GetCustomFormatInfo(mat->format);
    info = PicaToMTL::FormatInfo{
        .native = custom.native,
        .staging_bpp = 4,
        .native_bpp = 4,
    };
    if (custom.native == MTL::PixelFormatInvalid) {
        return;
    }
    const std::string label = DebugName(false, true);
    textures[Type::Base] = runtime->CreateTexture(mat->width, mat->height, levels, texture_type,
                                                  custom.native, 1, label);
    if (mat->Map(VideoCore::MapType::Normal)) {
        textures[Type::Custom] = runtime->CreateTexture(mat->width, mat->height, levels,
                                                        texture_type, custom.native, 1, label);
    }
    current = Type::Base;
    custom_format = mat->format;
    material = mat;
}

Surface::~Surface() = default;

u32 Surface::Layers() const noexcept {
    return texture_type == TextureType::CubeMap ? 6 : 1;
}

void Surface::CreateTextures() {
    textures[Type::Base] = runtime->CreateTexture(width, height, levels, texture_type,
                                                  info.native, 1, DebugName(false));
    if (res_scale != 1) {
        textures[Type::Scaled] =
            runtime->CreateTexture(GetScaledWidth(), GetScaledHeight(), levels, texture_type,
                                   info.native, 1, DebugName(true));
    }
    if (sample_count > 1) {
        textures[Type::MultiSampled] =
            runtime->CreateTexture(GetScaledWidth(), GetScaledHeight(), 1, texture_type,
                                   info.native, sample_count, DebugName(true, false, sample_count));
    }
    current = res_scale != 1 ? Type::Scaled : Type::Base;
}

MTL::Texture* Surface::Texture(Type type) const noexcept {
    return textures[type == Type::Current ? current : type].get();
}

MTL::Texture* Surface::DepthView() noexcept {
    // Sampling a depth(/stencil) texture as depth2d reads the depth plane directly.
    return info.is_depth ? Texture() : nullptr;
}

MTL::Texture* Surface::StencilView() noexcept {
    if (!info.has_stencil || !Texture()) {
        return nullptr;
    }
    if (!stencil_view) {
        AutoreleasePool pool;
        stencil_view = Adopt(Texture()->newTextureView(MTL::PixelFormatX32_Stencil8));
    }
    return stencil_view.get();
}

MTL::Texture* Surface::StorageView() noexcept {
    if (!Texture() || info.native != MTL::PixelFormatRGBA8Unorm) {
        return nullptr;
    }
    if (!storage_view) {
        AutoreleasePool pool;
        storage_view = Adopt(Texture()->newTextureView(MTL::PixelFormatR32Uint));
    }
    return storage_view.get();
}

MTL::Texture* Surface::CopyTexture() {
    MTL::Texture* source = Texture();
    if (!source) {
        return nullptr;
    }
    AutoreleasePool pool;
    Ref<MTL::Texture>& copy = textures[Type::Copy];
    // The current texture changes when the surface is scaled up after the copy was made.
    if (!copy || copy->width() != source->width() || copy->height() != source->height() ||
        copy->pixelFormat() != source->pixelFormat()) {
        copy = runtime->CreateTexture(static_cast<u32>(source->width()),
                                      static_cast<u32>(source->height()), levels, texture_type,
                                      source->pixelFormat(), 1, DebugName(res_scale != 1));
    }
    // Ends the render pass that wrote the source, so the copy sees those draws.
    runtime->scheduler.Record([source = Retain(source), copy = copy](CommandContext& ctx) {
        ctx.BlitEncoder()->copyFromTexture(source.get(), copy.get());
    });
    return copy.get();
}

void Surface::Upload(const VideoCore::BufferTextureCopy& upload,
                     const VideoCore::StagingData& staging) {
    AutoreleasePool pool;
    MTL::Texture* base = Texture(Type::Base);
    ASSERT(base);

    const Common::Rectangle<u32> rect = upload.texture_rect;
    const u32 rect_width = rect.GetWidth();
    const u32 rect_height = rect.GetHeight();
    const u32 num_pixels = rect_width * rect_height;
    const u32 bytes_per_row = rect_width * info.native_bpp;
    const MTL::Origin origin = MTL::Origin::Make(rect.left, rect.bottom, 0);
    const MTL::Size size = MTL::Size::Make(rect_width, rect_height, 1);
    MTL::Buffer* buffer = runtime->upload_buffer.Handle();

    const u32 stencil_offset = PrepareDepthUpload(info.layout, staging.mapped, num_pixels);

    runtime->scheduler.Record([buffer, base = Retain(base), offset = upload.buffer_offset,
                               level = upload.texture_level, bytes_per_row, rect_height,
                               rect_width, num_pixels, origin, size, stencil_offset,
                               has_stencil = info.has_stencil](CommandContext& ctx) {
        MTL::BlitCommandEncoder* encoder = ctx.BlitEncoder();
        if (has_stencil) {
            encoder->copyFromBuffer(buffer, offset, bytes_per_row, bytes_per_row * rect_height,
                                    size, base.get(), 0, level, origin,
                                    MTL::BlitOptionDepthFromDepthStencil);
            encoder->copyFromBuffer(buffer, offset + stencil_offset, rect_width, num_pixels, size,
                                    base.get(), 0, level, origin,
                                    MTL::BlitOptionStencilFromDepthStencil);
        } else {
            encoder->copyFromBuffer(buffer, offset, bytes_per_row, bytes_per_row * rect_height,
                                    size, base.get(), 0, level, origin);
        }
    });
    runtime->upload_buffer.Commit(staging.size);

    if (res_scale != 1) {
        ASSERT_MSG(textures[Type::Scaled], "Scaled allocation missing during upload");
        const VideoCore::TextureBlit blit{
            .src_level = upload.texture_level,
            .dst_level = upload.texture_level,
            .src_rect = rect,
            .dst_rect = rect * res_scale,
        };
        BlitScale(blit, true);
    }
}

void Surface::UploadCustom(const VideoCore::Material* material, u32 level) {
    AutoreleasePool pool;
    const PicaToMTL::CustomFormatInfo custom = PicaToMTL::GetCustomFormatInfo(material->format);
    const auto upload = [&](Type type, const VideoCore::CustomTexture* texture) {
        MTL::Texture* target = Texture(type);
        if (!target || !texture) {
            return;
        }
        const u32 tex_width = texture->width;
        const u32 tex_height = texture->height;
        const u32 blocks_x = Common::AlignUp(tex_width, custom.block_width) / custom.block_width;
        const u32 blocks_y =
            Common::AlignUp(tex_height, custom.block_height) / custom.block_height;
        const u32 bytes_per_row = blocks_x * custom.block_bytes;
        const u32 custom_size = static_cast<u32>(texture->data.size());
        if (bytes_per_row * blocks_y > custom_size || level >= target->mipmapLevelCount()) {
            LOG_ERROR(Render, "Custom texture data does not match its size");
            return;
        }

        auto& buffer = runtime->upload_buffer;
        const auto [data, offset, invalidate] = buffer.Map(custom_size, 16);
        std::memcpy(data, texture->data.data(), custom_size);
        buffer.Commit(custom_size);

        const u32 copy_width = std::min(tex_width, LevelSize(target->width(), level));
        const u32 copy_height = std::min(tex_height, LevelSize(target->height(), level));
        runtime->scheduler.Record([source = buffer.Handle(), offset = offset, bytes_per_row,
                                   blocks_y, copy_width, copy_height, target = Retain(target),
                                   level](CommandContext& ctx) {
            ctx.BlitEncoder()->copyFromBuffer(source, offset, bytes_per_row,
                                              bytes_per_row * blocks_y,
                                              MTL::Size::Make(copy_width, copy_height, 1),
                                              target.get(), 0, level, MTL::Origin::Make(0, 0, 0));
        });
    };

    upload(Type::Base, material->textures[0]);
    upload(Type::Custom, material->Map(VideoCore::MapType::Normal));
}

void Surface::Download(const VideoCore::BufferTextureCopy& download,
                       const VideoCore::StagingData& staging) {
    AutoreleasePool pool;
    MTL::Texture* base = Texture(Type::Base);
    ASSERT(base);

    const Common::Rectangle<u32> rect = download.texture_rect;
    if (res_scale != 1) {
        const VideoCore::TextureBlit blit{
            .src_level = download.texture_level,
            .dst_level = download.texture_level,
            .src_rect = rect * res_scale,
            .dst_rect = rect,
        };
        BlitScale(blit, false);
    }

    const u32 rect_width = rect.GetWidth();
    const u32 rect_height = rect.GetHeight();
    const u32 num_pixels = rect_width * rect_height;
    const u32 bytes_per_row = rect_width * info.native_bpp;
    const MTL::Origin origin = MTL::Origin::Make(rect.left, rect.bottom, 0);
    const MTL::Size size = MTL::Size::Make(rect_width, rect_height, 1);
    MTL::Buffer* buffer = runtime->download_buffer.Handle();

    runtime->scheduler.Record([buffer, base = Retain(base), offset = download.buffer_offset,
                               level = download.texture_level, bytes_per_row, rect_height,
                               rect_width, num_pixels, origin, size,
                               has_stencil = info.has_stencil](CommandContext& ctx) {
        MTL::BlitCommandEncoder* encoder = ctx.BlitEncoder();
        if (has_stencil) {
            encoder->copyFromTexture(base.get(), 0, level, origin, size, buffer, offset,
                                     bytes_per_row, bytes_per_row * rect_height,
                                     MTL::BlitOptionDepthFromDepthStencil);
            encoder->copyFromTexture(base.get(), 0, level, origin, size, buffer,
                                     offset + 4 * num_pixels, rect_width, num_pixels,
                                     MTL::BlitOptionStencilFromDepthStencil);
        } else {
            encoder->copyFromTexture(base.get(), 0, level, origin, size, buffer, offset,
                                     bytes_per_row, bytes_per_row * rect_height);
        }
    });

    // The cache encodes the staging data right after this call returns: execute every recorded
    // closure and wait for the GPU.
    runtime->scheduler.Finish();
    FinishDepthDownload(info.layout, staging.mapped, num_pixels);
    runtime->download_buffer.Commit(staging.size);
}

void Surface::BlitScale(const VideoCore::TextureBlit& blit, bool up_scale) {
    const Type src_type = up_scale ? Type::Base : Type::Scaled;
    const Type dst_type = up_scale ? Type::Scaled : Type::Base;
    const BlitHelper::Region src{
        .texture = Texture(src_type),
        .level = blit.src_level,
        .slice = blit.src_layer,
        .rect = blit.src_rect,
    };
    const BlitHelper::Region dst{
        .texture = Texture(dst_type),
        .level = blit.dst_level,
        .slice = blit.dst_layer,
        .rect = blit.dst_rect,
    };
    if (info.is_depth) {
        runtime->blit_helper->BlitDepthStencil(src, dst);
    } else {
        runtime->blit_helper->BlitColor(src, dst, false);
    }
}

void Surface::ScaleUp(u32 new_scale, u8 new_sample_count) {
    const bool res_scale_modified = res_scale != new_scale;
    const bool has_textures = static_cast<bool>(textures[Type::Base]) && !IsCustom();

    if (res_scale_modified && new_scale > 1) {
        res_scale = new_scale;
        if (has_textures) {
            AutoreleasePool pool;
            textures[Type::Scaled] =
                runtime->CreateTexture(GetScaledWidth(), GetScaledHeight(), levels, texture_type,
                                       info.native, 1, DebugName(true));
            textures[Type::Copy].reset();
            current = Type::Scaled;
            stencil_view.reset();
            storage_view.reset();
            depth_view.reset();

            for (u32 level = 0; level < levels; level++) {
                for (u32 layer = 0; layer < Layers(); layer++) {
                    const VideoCore::TextureBlit blit{
                        .src_level = level,
                        .dst_level = level,
                        .src_layer = layer,
                        .dst_layer = layer,
                        .src_rect = GetRect(level),
                        .dst_rect = GetScaledRect(level),
                    };
                    BlitScale(blit, true);
                }
            }
        }
    }

    if ((res_scale_modified || sample_count != new_sample_count) && new_sample_count > 1) {
        sample_count = new_sample_count;
        if (has_textures) {
            textures[Type::MultiSampled] = runtime->CreateTexture(
                GetScaledWidth(), GetScaledHeight(), 1, texture_type, info.native, sample_count,
                DebugName(res_scale != 1, false, sample_count));
        }
    }
}

u32 Surface::GetInternalBytesPerPixel() const {
    return info.staging_bpp != 0 ? info.staging_bpp : 4;
}

Framebuffer::Framebuffer(TextureRuntime&, const VideoCore::FramebufferParams& params,
                         Surface* color, Surface* depth_stencil)
    : VideoCore::FramebufferParams{params},
      res_scale{color ? color->res_scale : (depth_stencil ? depth_stencil->res_scale : 1u)},
      sample_count{color ? color->sample_count
                         : (depth_stencil ? depth_stencil->sample_count : u8{1})} {
    if (shadow_rendering && !color) {
        return;
    }

    width = height = std::numeric_limits<u32>::max();
    const auto prepare = [&](u32 index, Surface* surface) {
        const auto extent = surface->RealExtent();
        width = std::min(width, extent.width);
        height = std::min(height, extent.height);
        formats[index] = surface->pixel_format;
        attachments[index] = Retain(surface->Texture());
    };

    if (shadow_rendering) {
        const auto extent = color->RealExtent();
        width = extent.width;
        height = extent.height;
        formats[0] = color->pixel_format;
        attachments[0] = Retain(color->StorageView());
        return;
    }

    if (color) {
        prepare(0, color);
    }
    if (depth_stencil) {
        prepare(1, depth_stencil);
    }
    if (sample_count > 1) {
        if (color) {
            attachments[2] = Retain(color->Texture(Type::MultiSampled));
            formats[2] = color->pixel_format;
        }
        if (depth_stencil) {
            attachments[3] = Retain(depth_stencil->Texture(Type::MultiSampled));
            formats[3] = depth_stencil->pixel_format;
        }
    }
    if (!color && !depth_stencil) {
        width = height = 0;
    }
}

Framebuffer::~Framebuffer() = default;

Sampler::Sampler(TextureRuntime& runtime, const VideoCore::SamplerParams& params) {
    AutoreleasePool pool;
    MTL::SamplerDescriptor* desc = MTL::SamplerDescriptor::alloc()->init();
    desc->setMinFilter(PicaToMTL::TextureFilterMode(params.min_filter));
    desc->setMagFilter(PicaToMTL::TextureFilterMode(params.mag_filter));
    desc->setMipFilter(PicaToMTL::TextureMipFilterMode(params.mip_filter));
    desc->setSAddressMode(PicaToMTL::WrapMode(params.wrap_s));
    desc->setTAddressMode(PicaToMTL::WrapMode(params.wrap_t));
    // Use the exact PICA border color when Metal has it (RGBA, red in the low byte).
    desc->setBorderColor(params.border_color == 0xFF000000 ? MTL::SamplerBorderColorOpaqueBlack
                         : params.border_color == 0xFFFFFFFF
                             ? MTL::SamplerBorderColorOpaqueWhite
                             : MTL::SamplerBorderColorTransparentBlack);
    desc->setLodMinClamp(static_cast<float>(params.lod_min));
    desc->setLodMaxClamp(static_cast<float>(std::max(params.lod_min, params.lod_max)));
    sampler = Adopt(runtime.GetInstance().GetDevice()->newSamplerState(desc));
    desc->release();
}

Sampler::~Sampler() = default;

// Debug groups are not pushed: a scope can span a Finish() (downloads), which would leave the
// push and the pop on different command buffers.
DebugScope::DebugScope(TextureRuntime& runtime, Common::Vec4f, std::string_view)
    : scheduler{runtime.GetScheduler()} {}

DebugScope::~DebugScope() = default;

} // namespace Metal
