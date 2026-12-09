// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <memory>
#include <string_view>
#include <span>
#include <fmt/format.h>
#include "common/vector_math.h"
#include "video_core/rasterizer_cache/framebuffer_base.h"
#include "video_core/rasterizer_cache/rasterizer_cache_base.h"
#include "video_core/rasterizer_cache/surface_base.h"
#include "video_core/renderer_metal/mtl_common.h"
#include "video_core/renderer_metal/mtl_stream_buffer.h"
#include "video_core/renderer_metal/pica_to_mtl.h"

namespace VideoCore {
struct Material;
}

namespace Metal {

class Instance;
class Scheduler;
class BlitHelper;
class Surface;

/// Which texture of a surface to use. Mirrors the Vulkan backend.
enum Type {
    Current = -1,
    Base = 0,
    Scaled,
    MultiSampled,
    Custom,
    Copy,
    Num,
};

/// Provides texture manipulation functions to the rasterizer cache.
/// The public interface is the contract required by VideoCore::RasterizerCache<Traits>.
/// Owner: Agent B.
class TextureRuntime {
    friend class Surface;

public:
    explicit TextureRuntime(const Instance& instance, Scheduler& scheduler);
    ~TextureRuntime();

    [[nodiscard]] const Instance& GetInstance() const noexcept {
        return instance;
    }

    [[nodiscard]] Scheduler& GetScheduler() const noexcept {
        return scheduler;
    }

    [[nodiscard]] bool SupportsCustomFormat(VideoCore::CustomPixelFormat pixel_format) const;

    /// Returns the current and the last completed scheduler tick (for surface recycling).
    u64 GetResourceTick();
    u64 GetResourceFreeTick();

    /// Waits for all GPU work to finish.
    void Finish();

    /// Maps a staging region for an upload (CPU -> GPU) or download (GPU -> CPU).
    VideoCore::StagingData FindStaging(u32 size, bool upload);

    /// Reinterprets the pixel data of source as the pixel format of dest (e.g. D24S8 -> RGBA8).
    bool Reinterpret(Surface& source, Surface& dest, const VideoCore::TextureCopy& copy);

    bool ClearTexture(Surface& surface, const VideoCore::TextureClear& clear);

    bool CopyTextures(Surface& source, Surface& dest,
                      std::span<const VideoCore::TextureCopy> copies);
    bool CopyTextures(Surface& source, Surface& dest, const VideoCore::TextureCopy& copy) {
        return CopyTextures(source, dest, std::array{copy});
    }

    bool BlitTextures(Surface& source, Surface& dest, const VideoCore::TextureBlit& blit);

    void GenerateMipmaps(Surface& surface);

    /// True if uploads/downloads of this surface need a format conversion on the CPU or GPU.
    [[nodiscard]] bool NeedsConversion(const Surface& surface) const;

    /// Host format of a PICA pixel format on this device.
    [[nodiscard]] PicaToMTL::FormatInfo GetFormatInfo(VideoCore::PixelFormat format) const;

    [[nodiscard]] BlitHelper& GetBlitHelper() noexcept {
        return *blit_helper;
    }

private:
    /// Creates a private-storage texture.
    [[nodiscard]] Ref<MTL::Texture> CreateTexture(u32 width, u32 height, u32 levels,
                                                  VideoCore::TextureType type,
                                                  MTL::PixelFormat format, u8 samples,
                                                  std::string_view label) const;

private:
    const Instance& instance;
    Scheduler& scheduler;
    std::unique_ptr<BlitHelper> blit_helper;
    StreamBuffer upload_buffer;
    StreamBuffer download_buffer;
    bool packed16_supported{};
};

class Surface : public VideoCore::SurfaceBase {
    friend class TextureRuntime;

public:
    explicit Surface(TextureRuntime& runtime, const VideoCore::SurfaceParams& params,
                     const VideoCore::SurfaceFlagBits& initial_flag_bits = {});
    explicit Surface(TextureRuntime& runtime, const VideoCore::SurfaceBase& surface,
                     const VideoCore::Material* material);
    ~Surface();

    Surface(const Surface&) = delete;
    Surface& operator=(const Surface&) = delete;
    Surface(Surface&& o) noexcept = default;
    Surface& operator=(Surface&& o) noexcept = default;

    /// Texture used for sampling / rendering. Type::Current selects the active one.
    [[nodiscard]] MTL::Texture* Texture(Type type = Type::Current) const noexcept;

    /// Depth-only / stencil-only views of a depth-stencil surface (for sampling).
    [[nodiscard]] MTL::Texture* DepthView() noexcept;
    [[nodiscard]] MTL::Texture* StencilView() noexcept;

    /// r32uint view used for shadow rendering (atomics).
    [[nodiscard]] MTL::Texture* StorageView() noexcept;

    /// Copy of the current texture (all levels), refreshed on every call. Used to sample a
    /// surface that is also the render target.
    [[nodiscard]] MTL::Texture* CopyTexture();

    [[nodiscard]] u32 GetResScale() const noexcept {
        return res_scale;
    }

    void Upload(const VideoCore::BufferTextureCopy& upload, const VideoCore::StagingData& staging);
    void UploadCustom(const VideoCore::Material* material, u32 level);
    void Download(const VideoCore::BufferTextureCopy& download,
                  const VideoCore::StagingData& staging);
    void ScaleUp(u32 new_scale, u8 new_sample_count);

    [[nodiscard]] u32 GetInternalBytesPerPixel() const;

private:
    /// Allocates the base (and scaled / multisampled) textures.
    void CreateTextures();

    /// Nearest blit between the base and the scaled texture.
    void BlitScale(const VideoCore::TextureBlit& blit, bool up_scale);

    /// Number of array slices of the textures (6 for cube maps).
    [[nodiscard]] u32 Layers() const noexcept;

public:
    TextureRuntime* runtime;
    PicaToMTL::FormatInfo info{};
    std::array<Ref<MTL::Texture>, Type::Num> textures{};
    Type current{};
    Ref<MTL::Texture> depth_view;
    Ref<MTL::Texture> stencil_view;
    Ref<MTL::Texture> storage_view;
};

class Framebuffer : public VideoCore::FramebufferParams {
public:
    explicit Framebuffer(TextureRuntime& runtime, const VideoCore::FramebufferParams& params,
                         Surface* color, Surface* depth_stencil);
    ~Framebuffer();

    Framebuffer(const Framebuffer&) = delete;
    Framebuffer& operator=(const Framebuffer&) = delete;
    Framebuffer(Framebuffer&&) noexcept = default;
    Framebuffer& operator=(Framebuffer&&) noexcept = default;

    [[nodiscard]] VideoCore::PixelFormat Format(VideoCore::SurfaceType type) const noexcept {
        return formats[Index(type)];
    }

    [[nodiscard]] MTL::Texture* Attachment(VideoCore::SurfaceType type) const noexcept {
        return attachments[Index(type)].get();
    }

    [[nodiscard]] u32 Scale() const noexcept {
        return res_scale;
    }

    [[nodiscard]] u8 Samples() const noexcept {
        return sample_count;
    }

    [[nodiscard]] u32 Width() const noexcept {
        return width;
    }

    [[nodiscard]] u32 Height() const noexcept {
        return height;
    }

private:
    std::array<Ref<MTL::Texture>, 4> attachments{};
    std::array<VideoCore::PixelFormat, 4> formats{
        VideoCore::PixelFormat::Invalid, VideoCore::PixelFormat::Invalid,
        VideoCore::PixelFormat::Invalid, VideoCore::PixelFormat::Invalid};
    u32 width{};
    u32 height{};
    u32 res_scale{1};
    u8 sample_count{1};
};

class Sampler {
public:
    Sampler(TextureRuntime& runtime, const VideoCore::SamplerParams& params);
    ~Sampler();

    Sampler(const Sampler&) = delete;
    Sampler& operator=(const Sampler&) = delete;
    Sampler(Sampler&&) noexcept = default;
    Sampler& operator=(Sampler&&) noexcept = default;

    [[nodiscard]] MTL::SamplerState* Handle() const noexcept {
        return sampler.get();
    }

private:
    Ref<MTL::SamplerState> sampler;
};

/// Debug group pushed on the current command buffer for GPU captures.
class DebugScope {
public:
    template <typename... T>
    explicit DebugScope(TextureRuntime& runtime, Common::Vec4f color,
                        fmt::format_string<T...> format, T... args)
        : DebugScope{runtime, color, fmt::format(format, std::forward<T>(args)...)} {}
    explicit DebugScope(TextureRuntime& runtime, Common::Vec4f color, std::string_view label);
    ~DebugScope();

private:
    Scheduler& scheduler;
};

struct Traits {
    using Runtime = Metal::TextureRuntime;
    using Surface = Metal::Surface;
    using Sampler = Metal::Sampler;
    using Framebuffer = Metal::Framebuffer;
    using DebugScope = Metal::DebugScope;
};

using RasterizerCache = VideoCore::RasterizerCache<Traits>;

} // namespace Metal
