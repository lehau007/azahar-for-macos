// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <cmath>
#include <cstring>
#include "common/assert.h"
#include "common/color.h"
#include "common/logging/log.h"
#include "common/microprofile.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/frontend/emu_window.h"
#include "core/memory.h"
#include "core/perf_stats.h"
#include "video_core/pica/pica_core.h"
#include "video_core/renderer_metal/renderer_metal.h"

MICROPROFILE_DEFINE(Metal_RenderFrame, "Metal", "Render Frame", MP_RGB(128, 128, 64));

namespace Metal {

namespace {

/// Presentation shaders. Vertices are given in layout pixels (y = 0 at the top) and converted to
/// Metal NDC (y up) in the vertex shader. Texture row 0 is the first row of the framebuffer in
/// memory, as in the rasterizer cache.
constexpr std::string_view PRESENT_SHADER_SOURCE = R"(
#include <metal_stdlib>
using namespace metal;

struct PresentDrawInfo {
    float2 target_size;
    float2 padding;
    float4 i_resolution;
    float4 o_resolution;
    int screen_id_l;
    int screen_id_r;
    int layer;
    int reverse_interlaced;
};

struct ScreenVertex {
    float2 position;
    float2 tex_coord;
};

struct VertexOut {
    float4 position [[position]];
    float2 tex_coord;
};

vertex VertexOut vs_present(uint vid [[vertex_id]],
                            constant ScreenVertex* vertices [[buffer(0)]],
                            constant PresentDrawInfo& info [[buffer(1)]]) {
    const float2 p = vertices[vid].position / info.target_size;
    VertexOut out;
    out.position = float4(p.x * 2.0 - 1.0, 1.0 - p.y * 2.0, 0.0, 1.0);
    out.tex_coord = vertices[vid].tex_coord;
    return out;
}

fragment float4 fs_present(VertexOut in [[stage_in]],
                           texture2d<float> screen_l [[texture(0)]],
                           sampler screen_sampler [[sampler(0)]]) {
    return float4(screen_l.sample(screen_sampler, in.tex_coord).rgb, 1.0);
}

// Anaglyph Red-Cyan shader based on Dubois algorithm
// Constants taken from the paper:
// "Conversion of a Stereo Pair to Anaglyph with
// the Least-Squares Projection Method"
// Eric Dubois, March 2009
constant float3x3 anaglyph_l = float3x3(float3( 0.437, 0.449, 0.164),
                                        float3(-0.062,-0.062,-0.024),
                                        float3(-0.048,-0.050,-0.017));
constant float3x3 anaglyph_r = float3x3(float3(-0.011,-0.032,-0.007),
                                        float3( 0.377, 0.761, 0.009),
                                        float3(-0.026,-0.093, 1.234));

fragment float4 fs_present_anaglyph(VertexOut in [[stage_in]],
                                    texture2d<float> screen_l [[texture(0)]],
                                    texture2d<float> screen_r [[texture(1)]],
                                    sampler screen_sampler [[sampler(0)]]) {
    const float4 color_l = screen_l.sample(screen_sampler, in.tex_coord);
    const float4 color_r = screen_r.sample(screen_sampler, in.tex_coord);
    return float4(color_l.rgb * anaglyph_l + color_r.rgb * anaglyph_r, 1.0);
}

// Alternates the eyes on every row of the render target.
fragment float4 fs_present_interlaced(VertexOut in [[stage_in]],
                                      constant PresentDrawInfo& info [[buffer(0)]],
                                      texture2d<float> screen_l [[texture(0)]],
                                      texture2d<float> screen_r [[texture(1)]],
                                      sampler screen_sampler [[sampler(0)]]) {
    const int row = int(in.position.y);
    if ((row % 2) == info.reverse_interlaced) {
        return float4(screen_l.sample(screen_sampler, in.tex_coord).rgb, 1.0);
    }
    return float4(screen_r.sample(screen_sampler, in.tex_coord).rgb, 1.0);
}

// Cursor crosshair: vertices in NDC with y pointing down (the Vulkan convention).
vertex float4 vs_cursor(uint vid [[vertex_id]], constant float2* vertices [[buffer(0)]]) {
    return float4(vertices[vid].x, -vertices[vid].y, 0.0, 1.0);
}

fragment float4 fs_cursor() {
    return float4(1.0);
}
)";

constexpr std::array<const char*, 3> PRESENT_FRAGMENT_NAMES = {
    "fs_present",
    "fs_present_anaglyph",
    "fs_present_interlaced",
};

struct ScreenRectVertex {
    ScreenRectVertex() = default;
    ScreenRectVertex(float x, float y, float u, float v)
        : position{Common::MakeVec(x, y)}, tex_coord{Common::MakeVec(u, v)} {}

    Common::Vec2f position;
    Common::Vec2f tex_coord;
};
static_assert(sizeof(ScreenRectVertex) == 16);

/// Room for the CPU-decoded LCD framebuffers of a few frames (3 screens x 400x240 RGBA8 each).
constexpr u64 UPLOAD_BUFFER_SIZE = 8 * 1024 * 1024;

/// Real LCD framebuffers are 240 x 400 at most.
constexpr u32 MAX_LCD_DIMENSION = 1024;

const char* ErrorString(const NS::Error* error) {
    return error ? error->localizedDescription()->utf8String() : "unknown error";
}

bool IsValidFormat(Pica::PixelFormat format) {
    switch (format) {
    case Pica::PixelFormat::RGBA8:
    case Pica::PixelFormat::RGB8:
    case Pica::PixelFormat::RGB565:
    case Pica::PixelFormat::RGB5A1:
    case Pica::PixelFormat::RGBA4:
        return true;
    }
    return false;
}

Common::Vec4<u8> DecodePixel(Pica::PixelFormat format, const u8* src) {
    switch (format) {
    case Pica::PixelFormat::RGBA8:
        return Common::Color::DecodeRGBA8(src);
    case Pica::PixelFormat::RGB8:
        return Common::Color::DecodeRGB8(src);
    case Pica::PixelFormat::RGB565:
        return Common::Color::DecodeRGB565(src);
    case Pica::PixelFormat::RGB5A1:
        return Common::Color::DecodeRGB5A1(src);
    case Pica::PixelFormat::RGBA4:
        return Common::Color::DecodeRGBA4(src);
    }
    return {0, 0, 0, 255};
}

} // Anonymous namespace

RendererMetal::RendererMetal(Core::System& system, Pica::PicaCore& pica,
                             Frontend::EmuWindow& window, Frontend::EmuWindow* secondary_window)
    : RendererMetal{system, system.Memory(), pica, system.CustomTexManager(), window,
                    secondary_window} {}

RendererMetal::RendererMetal(Core::System& system, Memory::MemorySystem& memory_,
                             Pica::PicaCore& pica_,
                             VideoCore::CustomTexManager& custom_tex_manager,
                             Frontend::EmuWindow& window, Frontend::EmuWindow* secondary_window)
    : RendererBase{system, window, secondary_window}, memory{memory_}, pica{pica_}, instance{},
      scheduler{instance}, rasterizer{memory, pica, custom_tex_manager, *this, instance, scheduler},
      upload_buffer{instance, scheduler, UPLOAD_BUFFER_SIZE, BufferType::Upload},
      main_window{window, instance} {
    AutoreleasePool pool;
    CompileShaders();
    BuildPipelines();
    if (secondary_window) {
        second_window = std::make_unique<PresentWindow>(*secondary_window, instance);
    }
}

RendererMetal::~RendererMetal() {
    AutoreleasePool pool;
    scheduler.Finish();
    for (auto& screen : screens) {
        screen.display.reset();
        screen.texture.reset();
    }
}

void RendererMetal::CompileShaders() {
    MTL::Device* device = instance.GetDevice();
    MTL::CompileOptions* options = MTL::CompileOptions::alloc()->init();
    NS::Error* error = nullptr;
    library = Adopt(device->newLibrary(MakeNSString(PRESENT_SHADER_SOURCE), options, &error));
    options->release();
    if (!library) {
        LOG_CRITICAL(Render, "Failed to compile the Metal present shaders: {}",
                     ErrorString(error));
        UNREACHABLE();
    }

    present_vertex = Adopt(library->newFunction(MakeNSString("vs_present")));
    ASSERT(present_vertex);
    for (std::size_t i = 0; i < PRESENT_PIPELINES; ++i) {
        present_fragments[i] = Adopt(library->newFunction(MakeNSString(PRESENT_FRAGMENT_NAMES[i])));
        ASSERT_MSG(present_fragments[i], "Missing present function {}", PRESENT_FRAGMENT_NAMES[i]);
    }
    cursor_vertex = Adopt(library->newFunction(MakeNSString("vs_cursor")));
    cursor_fragment = Adopt(library->newFunction(MakeNSString("fs_cursor")));
    ASSERT(cursor_vertex && cursor_fragment);

    for (std::size_t i = 0; i < samplers.size(); ++i) {
        const auto filter =
            i == 0 ? MTL::SamplerMinMagFilterLinear : MTL::SamplerMinMagFilterNearest;
        MTL::SamplerDescriptor* desc = MTL::SamplerDescriptor::alloc()->init();
        desc->setMinFilter(filter);
        desc->setMagFilter(filter);
        desc->setMipFilter(MTL::SamplerMipFilterNotMipmapped);
        desc->setSAddressMode(MTL::SamplerAddressModeClampToEdge);
        desc->setTAddressMode(MTL::SamplerAddressModeClampToEdge);
        samplers[i] = Adopt(device->newSamplerState(desc));
        desc->release();
        ASSERT(samplers[i]);
    }
}

void RendererMetal::BuildPipelines() {
    MTL::Device* device = instance.GetDevice();
    const auto build = [&](MTL::Function* vertex, MTL::Function* fragment, bool cursor,
                           const char* name) {
        MTL::RenderPipelineDescriptor* desc = MTL::RenderPipelineDescriptor::alloc()->init();
        desc->setVertexFunction(vertex);
        desc->setFragmentFunction(fragment);
        desc->setInputPrimitiveTopology(MTL::PrimitiveTopologyClassTriangle);
        desc->setLabel(MakeNSString(name));
        MTL::RenderPipelineColorAttachmentDescriptor* color = desc->colorAttachments()->object(0);
        color->setPixelFormat(PresentWindow::FORMAT);
        color->setBlendingEnabled(true);
        color->setWriteMask(MTL::ColorWriteMaskAll);
        color->setRgbBlendOperation(MTL::BlendOperationAdd);
        color->setAlphaBlendOperation(MTL::BlendOperationAdd);
        if (cursor) {
            // Inverts the colors under the crosshair.
            color->setSourceRGBBlendFactor(MTL::BlendFactorOneMinusDestinationColor);
            color->setDestinationRGBBlendFactor(MTL::BlendFactorOneMinusSourceColor);
            color->setSourceAlphaBlendFactor(MTL::BlendFactorOne);
            color->setDestinationAlphaBlendFactor(MTL::BlendFactorZero);
        } else {
            // The blend color alpha is the opacity of the second layer.
            color->setSourceRGBBlendFactor(MTL::BlendFactorBlendAlpha);
            color->setDestinationRGBBlendFactor(MTL::BlendFactorOneMinusBlendAlpha);
            color->setSourceAlphaBlendFactor(MTL::BlendFactorBlendAlpha);
            color->setDestinationAlphaBlendFactor(MTL::BlendFactorOneMinusBlendAlpha);
        }
        NS::Error* error = nullptr;
        Ref<MTL::RenderPipelineState> pipeline =
            Adopt(device->newRenderPipelineState(desc, &error));
        desc->release();
        if (!pipeline) {
            LOG_CRITICAL(Render, "Failed to create present pipeline {}: {}", name,
                         ErrorString(error));
            UNREACHABLE();
        }
        return pipeline;
    };

    for (std::size_t i = 0; i < PRESENT_PIPELINES; ++i) {
        present_pipelines[i] = build(present_vertex.get(), present_fragments[i].get(), false,
                                     PRESENT_FRAGMENT_NAMES[i]);
    }
    cursor_pipeline = build(cursor_vertex.get(), cursor_fragment.get(), true, "cursor");
}

void RendererMetal::ConfigureScreenTexture(PresentScreen& screen, u32 width, u32 height) {
    if (screen.texture && screen.width == width && screen.height == height) {
        return;
    }
    AutoreleasePool pool;
    MTL::TextureDescriptor* desc = MTL::TextureDescriptor::texture2DDescriptor(
        MTL::PixelFormatRGBA8Unorm, width, height, false);
    desc->setUsage(MTL::TextureUsageShaderRead | MTL::TextureUsageRenderTarget);
    desc->setStorageMode(MTL::StorageModePrivate);
    screen.texture = Adopt(instance.GetDevice()->newTexture(desc));
    ASSERT_MSG(screen.texture, "Unable to create a {}x{} screen texture", width, height);
    screen.texture->setLabel(MakeNSString("LCD screen"));
    screen.width = width;
    screen.height = height;
}

void RendererMetal::FillScreen(Common::Vec3<u8> color, PresentScreen& screen) {
    if (!screen.texture) {
        ConfigureScreenTexture(screen, 1, 1);
    }
    RenderPass pass;
    pass.color = RenderAttachment{
        .texture = screen.texture,
        .level = 0,
        .slice = 0,
        .load = MTL::LoadActionClear,
        .store = MTL::StoreActionStore,
    };
    pass.clear_color =
        MTL::ClearColor::Make(color.r() / 255.0, color.g() / 255.0, color.b() / 255.0, 1.0);
    // The clear happens when the encoder begins; no draws are needed.
    scheduler.Record([pass = std::move(pass)](CommandContext& ctx) {
        static_cast<void>(ctx.RenderEncoder(pass));
        ctx.EndEncoding();
    });

    screen.display = screen.texture;
    screen.texcoords = {0.f, 0.f, 1.f, 1.f};
}

void RendererMetal::PrepareRendertarget() {
    const auto& framebuffer_config = pica.regs.framebuffer_config;
    const auto& regs_lcd = pica.regs_lcd;
    for (u32 i = 0; i < 3; i++) {
        const u32 fb_id = i == 2 ? 1 : 0;
        const auto& framebuffer = framebuffer_config[fb_id];
        auto& screen = screens[i];

        const auto color_fill = fb_id == 0 ? regs_lcd.color_fill_top : regs_lcd.color_fill_bottom;
        if (color_fill.is_enabled) {
            FillScreen(color_fill.AsVector(), screen);
            continue;
        }

        LoadFBToScreenInfo(framebuffer, screen, i == 1);
    }
}

void RendererMetal::LoadFBToScreenInfo(const Pica::FramebufferConfig& framebuffer,
                                       PresentScreen& screen, bool right_eye) {
    if (framebuffer.address_right1 == 0 || framebuffer.address_right2 == 0) {
        right_eye = false;
    }

    const PAddr framebuffer_addr =
        framebuffer.active_fb == 0
            ? (right_eye ? framebuffer.address_right1 : framebuffer.address_left1)
            : (right_eye ? framebuffer.address_right2 : framebuffer.address_left2);

    LOG_TRACE(Render, "0x{:08x} bytes from 0x{:08x}({}x{}), fmt {:x}",
              framebuffer.stride * framebuffer.height, framebuffer_addr, framebuffer.width.Value(),
              framebuffer.height.Value(), framebuffer.format);

    const Pica::PixelFormat format = framebuffer.color_format;
    if (!IsValidFormat(format)) {
        LOG_ERROR(Render, "Invalid LCD framebuffer format {}", static_cast<u32>(format));
        FillScreen({0, 0, 0}, screen);
        return;
    }

    const u32 bpp = Pica::BytesPerPixel(format);
    const u32 pixel_stride = framebuffer.stride / bpp;
    if (pixel_stride * bpp != framebuffer.stride || pixel_stride % 4 != 0) {
        LOG_WARNING(Render, "Unusual LCD framebuffer stride {} for format {}",
                    framebuffer.stride, static_cast<u32>(format));
    }

    ScreenInfo info{};
    if (rasterizer.AccelerateDisplay(framebuffer, framebuffer_addr, pixel_stride, info)) {
        // Keep the surface texture alive for this frame even if the cache drops the surface
        // while the remaining screens are latched.
        screen.display = Retain(info.texture);
        screen.texcoords = info.texcoords;
        return;
    }

    LoadFBFromMemory(framebuffer, framebuffer_addr, screen);
}

void RendererMetal::LoadFBFromMemory(const Pica::FramebufferConfig& framebuffer,
                                     PAddr framebuffer_addr, PresentScreen& screen) {
    const Pica::PixelFormat format = framebuffer.color_format;
    const u32 bpp = Pica::BytesPerPixel(format);
    const u32 width = framebuffer.width;
    const u32 height = framebuffer.height;
    const u32 stride = std::max<u32>(framebuffer.stride, width * bpp);
    const u32 size = stride * height;
    // The dimensions are 16-bit guest register values: bound them before computing byte sizes,
    // which would otherwise overflow or exceed the upload buffer.
    if (width == 0 || height == 0 || width > MAX_LCD_DIMENSION || height > MAX_LCD_DIMENSION ||
        framebuffer.stride > MAX_LCD_DIMENSION * 4 || framebuffer_addr == 0) {
        FillScreen({0, 0, 0}, screen);
        return;
    }

    // Make sure memory holds the latest data written by the GPU.
    rasterizer.FlushRegion(framebuffer_addr, size);
    const MemoryRef source = memory.GetPhysicalRef(framebuffer_addr);
    if (!source || source.GetSize() < size) {
        LOG_ERROR(Render, "LCD framebuffer 0x{:08x} (0x{:x} bytes) is not in valid memory",
                  framebuffer_addr, size);
        FillScreen({0, 0, 0}, screen);
        return;
    }

    ConfigureScreenTexture(screen, width, height);
    const u32 upload_size = width * height * 4;
    const auto [data, offset, invalidate] = upload_buffer.Map(upload_size, 16);
    const u8* src = source.GetPtr();
    for (u32 row = 0; row < height; ++row) {
        const u8* src_row = src + static_cast<std::size_t>(row) * stride;
        u8* dst_row = data + static_cast<std::size_t>(row) * width * 4;
        for (u32 column = 0; column < width; ++column) {
            const Common::Vec4<u8> color = DecodePixel(format, src_row + column * bpp);
            std::memcpy(dst_row + column * 4, color.AsArray(), 4);
        }
    }
    upload_buffer.Commit(upload_size);

    scheduler.Record([buffer = upload_buffer.Handle(), offset = offset, width, height, upload_size,
                      texture = screen.texture](CommandContext& ctx) {
        ctx.BlitEncoder()->copyFromBuffer(buffer, offset, width * 4, upload_size,
                                          MTL::Size::Make(width, height, 1), texture.get(), 0, 0,
                                          MTL::Origin::Make(0, 0, 0));
        ctx.EndEncoding();
    });

    screen.display = screen.texture;
    screen.texcoords = {0.f, 0.f, 1.f, 1.f};
}

std::size_t RendererMetal::PipelineIndex(Settings::StereoRenderOption render_3d) {
    switch (render_3d) {
    case Settings::StereoRenderOption::Anaglyph:
        return 1;
    case Settings::StereoRenderOption::Interlaced:
    case Settings::StereoRenderOption::ReverseInterlaced:
        return 2;
    default:
        return 0;
    }
}

void RendererMetal::ApplySecondLayerOpacity(float alpha) {
    // The blend color alpha of the following draws.
    second_layer_opacity = alpha;
}

void RendererMetal::DrawSingleScreen(u32 screen_id_l, u32 screen_id_r, float x, float y, float w,
                                     float h, Layout::DisplayOrientation orientation) {
    const PresentScreen& screen_l = screens[screen_id_l];
    const PresentScreen& screen_r = screens[screen_id_r];
    if (!screen_l.display || !screen_r.display) {
        return;
    }
    const auto& texcoords = screen_l.texcoords;

    // Texture coordinates (u, v): u runs along a framebuffer row (the screen's vertical axis,
    // column 0 at the bottom of the screen), v across rows (the screen's horizontal axis).
    std::array<ScreenRectVertex, 4> vertices;
    switch (orientation) {
    case Layout::DisplayOrientation::Landscape:
        vertices = {{
            ScreenRectVertex(x, y, texcoords.bottom, texcoords.left),
            ScreenRectVertex(x + w, y, texcoords.bottom, texcoords.right),
            ScreenRectVertex(x, y + h, texcoords.top, texcoords.left),
            ScreenRectVertex(x + w, y + h, texcoords.top, texcoords.right),
        }};
        break;
    case Layout::DisplayOrientation::Portrait:
        vertices = {{
            ScreenRectVertex(x, y, texcoords.bottom, texcoords.right),
            ScreenRectVertex(x + w, y, texcoords.top, texcoords.right),
            ScreenRectVertex(x, y + h, texcoords.bottom, texcoords.left),
            ScreenRectVertex(x + w, y + h, texcoords.top, texcoords.left),
        }};
        std::swap(h, w);
        break;
    case Layout::DisplayOrientation::LandscapeFlipped:
        vertices = {{
            ScreenRectVertex(x, y, texcoords.top, texcoords.right),
            ScreenRectVertex(x + w, y, texcoords.top, texcoords.left),
            ScreenRectVertex(x, y + h, texcoords.bottom, texcoords.right),
            ScreenRectVertex(x + w, y + h, texcoords.bottom, texcoords.left),
        }};
        break;
    case Layout::DisplayOrientation::PortraitFlipped:
        vertices = {{
            ScreenRectVertex(x, y, texcoords.top, texcoords.left),
            ScreenRectVertex(x + w, y, texcoords.bottom, texcoords.left),
            ScreenRectVertex(x, y + h, texcoords.top, texcoords.right),
            ScreenRectVertex(x + w, y + h, texcoords.bottom, texcoords.right),
        }};
        std::swap(h, w);
        break;
    default:
        LOG_ERROR(Render, "Unknown DisplayOrientation: {}", orientation);
        return;
    }

    const float tex_width = static_cast<float>(screen_l.display->width());
    const float tex_height = static_cast<float>(screen_l.display->height());
    draw_info.i_resolution =
        Common::MakeVec(tex_width, tex_height, 1.0f / tex_width, 1.0f / tex_height);
    draw_info.o_resolution = Common::MakeVec(h, w, 1.0f / h, 1.0f / w);
    draw_info.screen_id_l = static_cast<s32>(screen_id_l);
    draw_info.screen_id_r = static_cast<s32>(screen_id_r);

    PresentDraw& draw = present_draws.emplace_back();
    draw.cursor = false;
    static_assert(sizeof(vertices) <= sizeof(draw.vertices));
    std::memcpy(draw.vertices.data(), vertices.data(), sizeof(vertices));
    draw.vertex_bytes = static_cast<u32>(sizeof(vertices));
    draw.vertex_count = static_cast<u32>(vertices.size());
    draw.info = draw_info;
    draw.screen_l = screen_l.display;
    draw.screen_r = screen_r.display;
    draw.opacity = second_layer_opacity;
}

void RendererMetal::DrawTopScreen(const Layout::FramebufferLayout& layout,
                                  const Common::Rectangle<u32>& top_screen) {
    if (!layout.top_screen_enabled) {
        return;
    }
    const u32 leftside = Settings::values.swap_eyes_3d.GetValue() ? 1 : 0;
    const u32 rightside = Settings::values.swap_eyes_3d.GetValue() ? 0 : 1;
    const float top_screen_left = static_cast<float>(top_screen.left);
    const float top_screen_top = static_cast<float>(top_screen.top);
    const float top_screen_width = static_cast<float>(top_screen.GetWidth());
    const float top_screen_height = static_cast<float>(top_screen.GetHeight());

    const auto orientation = layout.is_rotated ? Layout::DisplayOrientation::Landscape
                                               : Layout::DisplayOrientation::Portrait;
    switch (layout.render_3d_mode) {
    case Settings::StereoRenderOption::Off: {
        const u32 eye = static_cast<u32>(Settings::values.mono_render_option.GetValue());
        DrawSingleScreen(eye, eye, top_screen_left, top_screen_top, top_screen_width,
                         top_screen_height, orientation);
        break;
    }
    case Settings::StereoRenderOption::SideBySide: {
        DrawSingleScreen(leftside, leftside, top_screen_left / 2, top_screen_top,
                         top_screen_width / 2, top_screen_height, orientation);
        draw_info.layer = 1;
        DrawSingleScreen(rightside, rightside,
                         static_cast<float>((top_screen_left / 2) + (layout.width / 2)),
                         top_screen_top, top_screen_width / 2, top_screen_height, orientation);
        break;
    }
    case Settings::StereoRenderOption::SideBySideFull: {
        DrawSingleScreen(leftside, leftside, top_screen_left, top_screen_top,
                         top_screen_width, top_screen_height, orientation);
        draw_info.layer = 1;
        DrawSingleScreen(rightside, rightside, top_screen_left + layout.width / 2,
                         top_screen_top, top_screen_width, top_screen_height, orientation);
        break;
    }
    case Settings::StereoRenderOption::CardboardVR: {
        DrawSingleScreen(leftside, leftside, top_screen_left, top_screen_top,
                         top_screen_width, top_screen_height, orientation);
        draw_info.layer = 1;
        DrawSingleScreen(
            rightside, rightside,
            static_cast<float>(layout.cardboard.top_screen_right_eye + (layout.width / 2)),
            top_screen_top, top_screen_width, top_screen_height, orientation);
        break;
    }
    case Settings::StereoRenderOption::Anaglyph:
    case Settings::StereoRenderOption::Interlaced:
    case Settings::StereoRenderOption::ReverseInterlaced: {
        DrawSingleScreen(leftside, rightside, top_screen_left, top_screen_top,
                         top_screen_width, top_screen_height, orientation);
        break;
    }
    }
}

void RendererMetal::DrawBottomScreen(const Layout::FramebufferLayout& layout,
                                     const Common::Rectangle<u32>& bottom_screen) {
    if (!layout.bottom_screen_enabled) {
        return;
    }

    const float bottom_screen_left = static_cast<float>(bottom_screen.left);
    const float bottom_screen_top = static_cast<float>(bottom_screen.top);
    const float bottom_screen_width = static_cast<float>(bottom_screen.GetWidth());
    const float bottom_screen_height = static_cast<float>(bottom_screen.GetHeight());

    const auto orientation = layout.is_rotated ? Layout::DisplayOrientation::Landscape
                                               : Layout::DisplayOrientation::Portrait;

    switch (layout.render_3d_mode) {
    case Settings::StereoRenderOption::Off:
    case Settings::StereoRenderOption::Anaglyph:
    case Settings::StereoRenderOption::Interlaced:
    case Settings::StereoRenderOption::ReverseInterlaced: {
        // The bottom screen is identical for both eyes.
        DrawSingleScreen(2, 2, bottom_screen_left, bottom_screen_top,
                         bottom_screen_width, bottom_screen_height, orientation);
        break;
    }
    case Settings::StereoRenderOption::SideBySide: {
        DrawSingleScreen(2, 2, bottom_screen_left / 2, bottom_screen_top,
                         bottom_screen_width / 2, bottom_screen_height, orientation);
        draw_info.layer = 1;
        DrawSingleScreen(2, 2,
                         static_cast<float>((bottom_screen_left / 2) + (layout.width / 2)),
                         bottom_screen_top, bottom_screen_width / 2, bottom_screen_height,
                         orientation);
        break;
    }
    case Settings::StereoRenderOption::SideBySideFull: {
        DrawSingleScreen(2, 2, bottom_screen_left, bottom_screen_top,
                         bottom_screen_width, bottom_screen_height, orientation);
        draw_info.layer = 1;
        DrawSingleScreen(2, 2, bottom_screen_left + layout.width / 2, bottom_screen_top,
                         bottom_screen_width, bottom_screen_height, orientation);
        break;
    }
    case Settings::StereoRenderOption::CardboardVR: {
        DrawSingleScreen(2, 2, bottom_screen_left, bottom_screen_top,
                         bottom_screen_width, bottom_screen_height, orientation);
        draw_info.layer = 1;
        DrawSingleScreen(
            2, 2,
            static_cast<float>(layout.cardboard.bottom_screen_right_eye + (layout.width / 2)),
            bottom_screen_top, bottom_screen_width, bottom_screen_height, orientation);
        break;
    }
    }
}

void RendererMetal::DrawCursor(const Layout::FramebufferLayout& layout) {
    const auto cursor = render_window.GetCursorInfo();
    if (!cursor.visible || !layout.bottom_screen_enabled) {
        return;
    }

    const float buf_w = static_cast<float>(layout.width);
    const float buf_h = static_cast<float>(layout.height);

    // Convert from bottom-screen-local to layout-absolute, then to NDC (y down)
    const float abs_x = layout.bottom_screen.left + cursor.projected_x;
    const float abs_y = layout.bottom_screen.top + cursor.projected_y;
    const float cx = (abs_x / buf_w) * 2.0f - 1.0f;
    const float cy = (abs_y / buf_h) * 2.0f - 1.0f;
    const float ratio = static_cast<float>(layout.bottom_screen.GetHeight()) / 30.0f;
    const float rw = ratio / buf_w;
    const float rh = ratio / buf_h;

    // Bottom screen bounds in NDC
    const float bl = (layout.bottom_screen.left / buf_w) * 2.0f - 1.0f;
    const float bt = (layout.bottom_screen.top / buf_h) * 2.0f - 1.0f;
    const float br = (layout.bottom_screen.right / buf_w) * 2.0f - 1.0f;
    const float bb = (layout.bottom_screen.bottom / buf_h) * 2.0f - 1.0f;

    // Crosshair geometry clamped to bottom screen bounds
    const float vl = std::fmax(cx - rw / 5.0f, bl);
    const float vr = std::fmin(cx + rw / 5.0f, br);
    const float vt = std::fmax(cy - rh, bt);
    const float vb = std::fmin(cy + rh, bb);

    const float hl = std::fmax(cx - rw, bl);
    const float hr = std::fmin(cx + rw, br);
    const float ht = std::fmax(cy - rh / 5.0f, bt);
    const float hb = std::fmin(cy + rh / 5.0f, bb);

    // clang-format off
    const float vertices[] = {
        // Vertical bar
        vl, vt,  vr, vt,  vr, vb,
        vl, vt,  vr, vb,  vl, vb,
        // Horizontal bar
        hl, ht,  hr, ht,  hr, hb,
        hl, ht,  hr, hb,  hl, hb,
    };
    // clang-format on

    PresentDraw& draw = present_draws.emplace_back();
    draw.cursor = true;
    static_assert(sizeof(vertices) <= sizeof(draw.vertices));
    std::memcpy(draw.vertices.data(), vertices, sizeof(vertices));
    draw.vertex_bytes = static_cast<u32>(sizeof(vertices));
    draw.vertex_count = 12;
    draw.opacity = second_layer_opacity;
}

void RendererMetal::DrawScreens(MTL::Texture* target, const Layout::FramebufferLayout& layout) {
    current_pipeline = PipelineIndex(layout.render_3d_mode);
    draw_info.reverse_interlaced =
        layout.render_3d_mode == Settings::StereoRenderOption::ReverseInterlaced;

    RenderPass pass;
    pass.color = RenderAttachment{
        .texture = Retain(target),
        .level = 0,
        .slice = 0,
        .load = MTL::LoadActionClear,
        .store = MTL::StoreActionStore,
    };
    pass.clear_color =
        MTL::ClearColor::Make(Settings::values.bg_red.GetValue(), Settings::values.bg_green.GetValue(),
                              Settings::values.bg_blue.GetValue(), 1.0);

    draw_info.target_size = Common::MakeVec(static_cast<float>(layout.width),
                                            static_cast<float>(layout.height));
    draw_info.layer = 0;

    // The draws are collected here and encoded by one recorded closure.
    present_draws.clear();

    // Apply the initial default opacity value
    ApplySecondLayerOpacity(1.0f);

    const auto& top_screen = layout.top_screen;
    const auto& bottom_screen = layout.bottom_screen;
    if (!Settings::values.swap_screen.GetValue()) {
        DrawTopScreen(layout, top_screen);
        draw_info.layer = 0;
        if (layout.bottom_opacity < 1) {
            ApplySecondLayerOpacity(layout.bottom_opacity);
        }
        DrawBottomScreen(layout, bottom_screen);
    } else {
        DrawBottomScreen(layout, bottom_screen);
        draw_info.layer = 0;
        if (layout.top_opacity < 1) {
            ApplySecondLayerOpacity(layout.top_opacity);
        }
        DrawTopScreen(layout, top_screen);
    }

    if (layout.additional_screen_enabled) {
        const auto& additional_screen = layout.additional_screen;
        if (!layout.additional_screen_is_bottom) {
            DrawTopScreen(layout, additional_screen);
        } else {
            DrawBottomScreen(layout, additional_screen);
        }
    }

    DrawCursor(layout);

    const MTL::Viewport viewport{0.0, 0.0, static_cast<double>(target->width()),
                                 static_cast<double>(target->height()), 0.0, 1.0};
    scheduler.Record([pass = std::move(pass), viewport,
                      pipeline = present_pipelines[current_pipeline].get(),
                      cursor = cursor_pipeline.get(),
                      sampler = samplers[Settings::values.filter_mode.GetValue() ? 0 : 1].get(),
                      draws = std::move(present_draws)](CommandContext& ctx) {
        AutoreleasePool pool;
        MTL::RenderCommandEncoder* encoder = ctx.RenderEncoder(pass);
        encoder->setLabel(MakeNSString("Present"));
        encoder->setRenderPipelineState(pipeline);
        encoder->setCullMode(MTL::CullModeNone);
        encoder->setViewport(viewport);
        encoder->setFragmentSamplerState(sampler, 0);
        float opacity = -1.0f;
        bool cursor_bound = false;
        for (const PresentDraw& draw : draws) {
            if (draw.opacity != opacity) {
                opacity = draw.opacity;
                encoder->setBlendColor(0.f, 0.f, 0.f, opacity);
            }
            if (draw.cursor != cursor_bound) {
                cursor_bound = draw.cursor;
                encoder->setRenderPipelineState(cursor_bound ? cursor : pipeline);
            }
            if (draw.cursor) {
                encoder->setVertexBytes(draw.vertices.data(), draw.vertex_bytes, 0);
                encoder->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger{0},
                                        NS::UInteger{draw.vertex_count});
                continue;
            }
            encoder->setVertexBytes(draw.vertices.data(), draw.vertex_bytes, 0);
            encoder->setVertexBytes(&draw.info, sizeof(draw.info), 1);
            encoder->setFragmentBytes(&draw.info, sizeof(draw.info), 0);
            encoder->setFragmentTexture(draw.screen_l.get(), 0);
            encoder->setFragmentTexture(draw.screen_r.get(), 1);
            encoder->drawPrimitives(MTL::PrimitiveTypeTriangleStrip, NS::UInteger{0},
                                    NS::UInteger{draw.vertex_count});
        }
        ctx.EndEncoding();
    });
    present_draws = {};
}

void RendererMetal::RenderScreenshot() {
    if (!settings.screenshot_requested.exchange(false)) {
        return;
    }

    AutoreleasePool pool;
    const Layout::FramebufferLayout layout{settings.screenshot_framebuffer_layout};
    const u32 width = layout.width;
    const u32 height = layout.height;
    if (width == 0 || height == 0 || !settings.screenshot_bits) {
        LOG_ERROR(Render, "Invalid screenshot request ({}x{})", width, height);
        settings.screenshot_complete_callback(false);
        return;
    }

    MTL::Device* device = instance.GetDevice();
    MTL::TextureDescriptor* desc =
        MTL::TextureDescriptor::texture2DDescriptor(PresentWindow::FORMAT, width, height, false);
    desc->setUsage(MTL::TextureUsageRenderTarget);
    desc->setStorageMode(MTL::StorageModePrivate);
    const Ref<MTL::Texture> target = Adopt(device->newTexture(desc));
    const u32 bytes_per_row = width * 4;
    const u32 size = bytes_per_row * height;
    const Ref<MTL::Buffer> readback =
        Adopt(device->newBuffer(size, MTL::ResourceStorageModeShared));
    if (!target || !readback) {
        LOG_ERROR(Render, "Unable to allocate the {}x{} screenshot target", width, height);
        settings.screenshot_complete_callback(false);
        return;
    }

    DrawScreens(target.get(), layout);
    scheduler.Record([target, readback, width, height, bytes_per_row, size](CommandContext& ctx) {
        ctx.BlitEncoder()->copyFromTexture(target.get(), 0, 0, MTL::Origin::Make(0, 0, 0),
                                           MTL::Size::Make(width, height, 1), readback.get(), 0,
                                           bytes_per_row, size);
    });
    // Ensure the copy is fully completed (every recorded closure executed, the GPU done) before
    // saving the screenshot
    scheduler.Finish();

    // The target is BGRA8, which is what the screenshot consumer (QImage::Format_RGB32) expects.
    std::memcpy(settings.screenshot_bits, readback->contents(), size);
    settings.screenshot_complete_callback(false);
}

PresentWindow::Frame* RendererMetal::RenderToWindow(PresentWindow& window,
                                                    const Layout::FramebufferLayout& layout) {
    if (!window.HasSurface() || layout.width == 0 || layout.height == 0) {
        return nullptr;
    }
    PresentWindow::Frame* frame = window.GetRenderFrame(layout.width, layout.height);
    DrawScreens(frame->texture.get(), layout);
    return frame;
}

void RendererMetal::PresentFrame() {
    MICROPROFILE_SCOPE(Metal_RenderFrame);
    AutoreleasePool pool;

    PrepareRendertarget();
    RenderScreenshot();

    const bool separate_windows =
        Settings::values.layout_option.GetValue() == Settings::LayoutOption::SeparateWindows &&
        secondary_window;
    PresentWindow::Frame* main_frame =
        RenderToWindow(main_window, render_window.GetFramebufferLayout());
    PresentWindow::Frame* second_frame = nullptr;
    if (separate_windows) {
        if (!second_window) {
            second_window = std::make_unique<PresentWindow>(*secondary_window, instance);
        }
        second_frame = RenderToWindow(*second_window, secondary_window->GetFramebufferLayout());
        secondary_window->PollEvents();
    }

    // Submit the frame: uploads, fills and the rendering of the presentation frames (if any).
    scheduler.Flush();

    // Queue the presentation frames only now: their presentation command buffers are then
    // committed after the one that renders them (the hand-off to the present thread is recorded
    // after the commit), on the same queue, so Metal's hazard tracking orders the copy after the
    // rendering without the render thread waiting.
    if (main_frame) {
        main_window.Present(main_frame, scheduler);
    }
    if (second_frame) {
        second_window->Present(second_frame, scheduler);
    }
    rasterizer.TickFrame();
}

void RendererMetal::SwapBuffers() {
    system.perf_stats->StartSwap();
    PresentFrame();
    system.perf_stats->EndSwap();
    EndFrame();
}

void RendererMetal::LimitFramesAheadOfGpu() {
    if (previous_game_frame_tick != 0) {
        scheduler.Wait(previous_game_frame_tick);
    }
    previous_game_frame_tick = scheduler.CurrentTick() - 1;
}

u64 RendererMetal::PresentedFrameCount() const {
    return main_window.PresentedCount();
}

void RendererMetal::WaitPresentIdle() {
    main_window.WaitPresent();
}

bool RendererMetal::ReadLastPresentedFrame(std::vector<u8>& bgra, u32& width, u32& height) {
    bgra.clear();
    width = 0;
    height = 0;
    WaitPresentIdle();
    AutoreleasePool pool;
    const Ref<MTL::Texture> texture = main_window.LastPresentedTexture();
    if (!texture) {
        return false;
    }
    const u32 frame_width = static_cast<u32>(texture->width());
    const u32 frame_height = static_cast<u32>(texture->height());
    const u32 bytes_per_row = frame_width * 4;
    const u32 size = bytes_per_row * frame_height;
    const Ref<MTL::Buffer> readback =
        Adopt(instance.GetDevice()->newBuffer(size, MTL::ResourceStorageModeShared));
    if (!readback) {
        return false;
    }
    // Committed after the command buffer that rendered the frame (hazard tracking orders the
    // read after it). The texture is not rendered into again before the next PresentFrame().
    scheduler.Record([texture, readback, frame_width, frame_height, bytes_per_row,
                      size](CommandContext& ctx) {
        ctx.BlitEncoder()->copyFromTexture(texture.get(), 0, 0, MTL::Origin::Make(0, 0, 0),
                                           MTL::Size::Make(frame_width, frame_height, 1),
                                           readback.get(), 0, bytes_per_row, size);
    });
    scheduler.Finish();
    const u8* data = static_cast<const u8*>(readback->contents());
    bgra.assign(data, data + size);
    width = frame_width;
    height = frame_height;
    return true;
}

void RendererMetal::NotifySurfaceChanged(bool second) {
    if (second) {
        if (second_window) {
            second_window->NotifySurfaceChanged();
        }
    } else {
        main_window.NotifySurfaceChanged();
    }
}

} // namespace Metal
