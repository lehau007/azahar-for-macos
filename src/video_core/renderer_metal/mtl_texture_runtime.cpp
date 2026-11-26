// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// STUB (Phase 0). Owner: Agent B.

#include "video_core/renderer_metal/mtl_blit_helper.h"
#include "video_core/renderer_metal/mtl_instance.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/renderer_metal/mtl_texture_runtime.h"

namespace Metal {

namespace {
constexpr u64 UPLOAD_BUFFER_SIZE = 32 * 1024 * 1024;
constexpr u64 DOWNLOAD_BUFFER_SIZE = 16 * 1024 * 1024;
} // Anonymous namespace

TextureRuntime::TextureRuntime(const Instance& instance_, Scheduler& scheduler_)
    : instance{instance_}, scheduler{scheduler_},
      blit_helper{std::make_unique<BlitHelper>(instance, scheduler)},
      upload_buffer{instance, scheduler, UPLOAD_BUFFER_SIZE, BufferType::Upload},
      download_buffer{instance, scheduler, DOWNLOAD_BUFFER_SIZE, BufferType::Download} {}

TextureRuntime::~TextureRuntime() = default;

bool TextureRuntime::SupportsCustomFormat(VideoCore::CustomPixelFormat) const {
    return false;
}

u64 TextureRuntime::GetResourceTick() {
    return scheduler.CurrentTick();
}

u64 TextureRuntime::GetResourceFreeTick() {
    return 0;
}

void TextureRuntime::Finish() {
    scheduler.Finish();
}

VideoCore::StagingData TextureRuntime::FindStaging(u32 size, bool) {
    return {.size = size, .offset = 0, .mapped = {}};
}

bool TextureRuntime::Reinterpret(Surface&, Surface&, const VideoCore::TextureCopy&) {
    return false;
}

bool TextureRuntime::ClearTexture(Surface&, const VideoCore::TextureClear&) {
    return false;
}

bool TextureRuntime::CopyTextures(Surface&, Surface&, std::span<const VideoCore::TextureCopy>) {
    return false;
}

bool TextureRuntime::BlitTextures(Surface&, Surface&, const VideoCore::TextureBlit&) {
    return false;
}

void TextureRuntime::GenerateMipmaps(Surface&) {}

bool TextureRuntime::NeedsConversion(const Surface&) const {
    return false;
}

Surface::Surface(TextureRuntime& runtime_, const VideoCore::SurfaceParams& params,
                 const VideoCore::SurfaceFlagBits& initial_flag_bits)
    : SurfaceBase{params, initial_flag_bits}, runtime{&runtime_} {}

Surface::Surface(TextureRuntime& runtime_, const VideoCore::SurfaceBase& surface,
                 const VideoCore::Material*)
    : SurfaceBase{surface}, runtime{&runtime_} {}

Surface::~Surface() = default;

MTL::Texture* Surface::Texture(Type type) const noexcept {
    return textures[type == Type::Current ? current : type].get();
}

MTL::Texture* Surface::DepthView() noexcept {
    return depth_view.get();
}

MTL::Texture* Surface::StencilView() noexcept {
    return stencil_view.get();
}

MTL::Texture* Surface::StorageView() noexcept {
    return storage_view.get();
}

void Surface::Upload(const VideoCore::BufferTextureCopy&, const VideoCore::StagingData&) {}

void Surface::UploadCustom(const VideoCore::Material*, u32) {}

void Surface::Download(const VideoCore::BufferTextureCopy&, const VideoCore::StagingData&) {}

void Surface::ScaleUp(u32 new_scale, u8 new_sample_count) {
    res_scale = new_scale;
    sample_count = new_sample_count;
}

u32 Surface::GetInternalBytesPerPixel() const {
    return 4;
}

Framebuffer::Framebuffer(TextureRuntime&, const VideoCore::FramebufferParams& params,
                         Surface* color, Surface* depth_stencil)
    : VideoCore::FramebufferParams{params},
      res_scale{color ? color->res_scale : (depth_stencil ? depth_stencil->res_scale : 1u)} {}

Framebuffer::~Framebuffer() = default;

Sampler::Sampler(TextureRuntime&, const VideoCore::SamplerParams&) {}

Sampler::~Sampler() = default;

DebugScope::DebugScope(TextureRuntime& runtime, Common::Vec4f, std::string_view)
    : scheduler{runtime.GetScheduler()} {}

DebugScope::~DebugScope() = default;

} // namespace Metal
