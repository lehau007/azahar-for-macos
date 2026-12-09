// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <cstring>
#include "common/assert.h"
#include "common/logging/log.h"
#include "video_core/renderer_metal/mtl_blit_helper.h"
#include "video_core/renderer_metal/mtl_instance.h"
#include "video_core/renderer_metal/mtl_scheduler.h"

namespace Metal {

namespace {

/// Runtime-compiled helper shaders. Fast math is disabled when compiling so that the exact
/// integer <-> float conversions below are not reassociated.
constexpr std::string_view BLIT_SHADER_SOURCE = R"MSL(
#include <metal_stdlib>
using namespace metal;

struct Params {
    float4 dst_rect; // x0, y0, x1, y1 (destination pixels, may be flipped)
    float4 src_rect; // x0, y0, x1, y1 (source texels, may be flipped)
    float2 src_size;
    uint src_format;
    uint dst_format;
    float4 color;
    float depth;
    uint stencil;
    uint2 padding;
    uint4 dst_bits; // channel bit depths of packed destination formats
};

struct VertexOut {
    float4 position [[position]];
};

struct DepthOut {
    float depth [[depth(any)]];
};

struct DepthStencilOut {
    float depth [[depth(any)]];
    uint stencil [[stencil]];
};

vertex VertexOut vs_fullscreen(uint vid [[vertex_id]]) {
    const float2 uv = float2(float((vid << 1) & 2), float(vid & 2));
    VertexOut out;
    out.position = float4(uv * 2.0 - 1.0, 0.0, 1.0);
    return out;
}

// Maps a destination pixel center to source texel space.
static float2 SourceCoord(float2 position, constant Params& p) {
    const float2 t = (position - p.dst_rect.xy) / (p.dst_rect.zw - p.dst_rect.xy);
    return p.src_rect.xy + t * (p.src_rect.zw - p.src_rect.xy);
}

static uint2 NearestTexel(float2 position, constant Params& p) {
    const float2 coord = floor(SourceCoord(position, p));
    return uint2(clamp(coord, float2(0.0), p.src_size - 1.0));
}

// ---- PICA 24-bit depth <-> float32, exact in both directions ----------------------------
// u24 -> float returns the correctly rounded value of d / (2^24 - 1): for d with its highest
// set bit at position m, d / (2^24 - 1) = (d + d / (2^24 - 1)) * 2^-24 and the fraction always
// rounds up to one ulp (2^(m - 23)) of d.
static float U24ToDepth(uint d) {
    d &= 0xFFFFFFu;
    if (d == 0u) {
        return 0.0;
    }
    const int msb = 31 - int(clz(d));
    return ldexp(float(d) + ldexp(1.0, msb - 23), -24);
}

// float -> u24 rounds f * (2^24 - 1) = f * 2^24 - f to nearest without losing precision.
static uint DepthToU24(float f) {
    f = clamp(f, 0.0, 1.0);
    const float t = f * 16777216.0;
    const float ti = floor(t);
    const float tf = t - ti;
    const int value = int(ti) + int(rint(tf - f));
    return uint(clamp(value, 0, 0xFFFFFF));
}

// ---- PICA color encodings (raw little endian pixel values) ------------------------------
static uint Unorm(float v, float max_value) {
    return uint(rint(saturate(v) * max_value));
}

static uint EncodeColor(float4 c, uint format) {
    switch (format) {
    case 0: // RGBA8
        return (Unorm(c.r, 255.0) << 24) | (Unorm(c.g, 255.0) << 16) | (Unorm(c.b, 255.0) << 8) |
               Unorm(c.a, 255.0);
    case 1: // RGB8
        return (Unorm(c.r, 255.0) << 16) | (Unorm(c.g, 255.0) << 8) | Unorm(c.b, 255.0);
    case 2: // RGB5A1
        return (Unorm(c.r, 31.0) << 11) | (Unorm(c.g, 31.0) << 6) | (Unorm(c.b, 31.0) << 1) |
               Unorm(c.a, 1.0);
    case 3: // RGB565
        return (Unorm(c.r, 31.0) << 11) | (Unorm(c.g, 63.0) << 5) | Unorm(c.b, 31.0);
    case 4: // RGBA4
        return (Unorm(c.r, 15.0) << 12) | (Unorm(c.g, 15.0) << 8) | (Unorm(c.b, 15.0) << 4) |
               Unorm(c.a, 15.0);
    case 5: // IA8
        return (Unorm(c.r, 255.0) << 8) | Unorm(c.a, 255.0);
    case 6: // RG8
        return (Unorm(c.r, 255.0) << 8) | Unorm(c.g, 255.0);
    case 7: // I8
        return Unorm(c.r, 255.0);
    case 8: // A8
        return Unorm(c.a, 255.0);
    case 9: // IA4
        return (Unorm(c.r, 15.0) << 4) | Unorm(c.a, 15.0);
    default:
        return 0u;
    }
}

// Expansions match Common::Color::Convert{1,4,5,6}To8 so RGBA8-backed results equal the CPU
// codec; packed 16-bit targets round them back to the original bits.
static float Expand5(uint x) {
    return float((x << 3) | (x >> 2)) / 255.0;
}
static float Expand6(uint x) {
    return float((x << 2) | (x >> 4)) / 255.0;
}
static float Expand4(uint x) {
    return float(x * 17u) / 255.0;
}
static float Byte(uint x) {
    return float(x & 0xFFu) / 255.0;
}

static float4 DecodeColor(uint raw, uint format) {
    switch (format) {
    case 0:
        return float4(Byte(raw >> 24), Byte(raw >> 16), Byte(raw >> 8), Byte(raw));
    case 1:
        return float4(Byte(raw >> 16), Byte(raw >> 8), Byte(raw), 1.0);
    case 2:
        return float4(Expand5((raw >> 11) & 31u), Expand5((raw >> 6) & 31u),
                      Expand5((raw >> 1) & 31u), float(raw & 1u));
    case 3:
        return float4(Expand5((raw >> 11) & 31u), Expand6((raw >> 5) & 63u), Expand5(raw & 31u),
                      1.0);
    case 4:
        return float4(Expand4((raw >> 12) & 15u), Expand4((raw >> 8) & 15u),
                      Expand4((raw >> 4) & 15u), Expand4(raw & 15u));
    case 5: {
        const float i = Byte(raw >> 8);
        return float4(i, i, i, Byte(raw));
    }
    case 6:
        return float4(Byte(raw >> 8), Byte(raw), 0.0, 1.0);
    case 7: {
        const float i = Byte(raw);
        return float4(i, i, i, 1.0);
    }
    case 8:
        return float4(0.0, 0.0, 0.0, Byte(raw));
    case 9: {
        const float i = Expand4((raw >> 4) & 15u);
        return float4(i, i, i, Expand4(raw & 15u));
    }
    default:
        return float4(0.0);
    }
}

static uint EncodeDepth(float depth, uint format) {
    return format == 14u ? Unorm(depth, 65535.0) : DepthToU24(depth);
}

static float DecodeDepth(uint raw, uint format) {
    return format == 14u ? float(raw & 0xFFFFu) / 65535.0 : U24ToDepth(raw);
}

// ---- Blits -------------------------------------------------------------------------------
// Converts to a lower precision destination like the PICA encoder (Common::Color::Convert8ToN):
// take the 8-bit value and drop the low bits, instead of the round to nearest the hardware
// float -> unorm conversion would do. Expanded N-bit sources map back to their own bits, so
// same-format blits stay exact.
static float4 Quantize(float4 c, uint4 bits) {
    if (all(bits == uint4(8u))) {
        return c;
    }
    const uint4 v = uint4(rint(saturate(c) * 255.0));
    const uint4 q = v >> (uint4(8u) - bits);
    return float4(q) / float4((uint4(1u) << bits) - uint4(1u));
}

fragment float4 fs_blit_nearest(VertexOut in [[stage_in]], texture2d<float> src [[texture(0)]],
                                constant Params& p [[buffer(0)]]) {
    return Quantize(src.read(NearestTexel(in.position.xy, p)), p.dst_bits);
}

fragment float4 fs_blit_linear(VertexOut in [[stage_in]], texture2d<float> src [[texture(0)]],
                               sampler smp [[sampler(0)]], constant Params& p [[buffer(0)]]) {
    const float4 color = src.sample(smp, SourceCoord(in.position.xy, p) / p.src_size, level(0.0));
    return Quantize(color, p.dst_bits);
}

fragment DepthOut fs_blit_depth(VertexOut in [[stage_in]], depth2d<float> src [[texture(0)]],
                                constant Params& p [[buffer(0)]]) {
    DepthOut out;
    out.depth = src.read(NearestTexel(in.position.xy, p));
    return out;
}

fragment DepthStencilOut fs_blit_depth_stencil(VertexOut in [[stage_in]],
                                               depth2d<float> src [[texture(0)]],
                                               texture2d<uint> src_stencil [[texture(1)]],
                                               constant Params& p [[buffer(0)]]) {
    const uint2 texel = NearestTexel(in.position.xy, p);
    DepthStencilOut out;
    out.depth = src.read(texel);
    out.stencil = src_stencil.read(texel).r;
    return out;
}

// ---- Clears ------------------------------------------------------------------------------
fragment float4 fs_clear_color(VertexOut in [[stage_in]], constant Params& p [[buffer(0)]]) {
    return p.color;
}

fragment DepthOut fs_clear_depth(VertexOut in [[stage_in]], constant Params& p [[buffer(0)]]) {
    DepthOut out;
    out.depth = p.depth;
    return out;
}

fragment DepthStencilOut fs_clear_depth_stencil(VertexOut in [[stage_in]],
                                                constant Params& p [[buffer(0)]]) {
    DepthStencilOut out;
    out.depth = p.depth;
    out.stencil = p.stencil;
    return out;
}

// ---- Reinterpretation --------------------------------------------------------------------
fragment float4 fs_reinterpret_color_to_color(VertexOut in [[stage_in]],
                                              texture2d<float> src [[texture(0)]],
                                              constant Params& p [[buffer(0)]]) {
    const float4 color = src.read(NearestTexel(in.position.xy, p));
    return DecodeColor(EncodeColor(color, p.src_format), p.dst_format);
}

fragment float4 fs_reinterpret_depth_to_color(VertexOut in [[stage_in]],
                                              depth2d<float> src [[texture(0)]],
                                              constant Params& p [[buffer(0)]]) {
    const float depth = src.read(NearestTexel(in.position.xy, p));
    return DecodeColor(EncodeDepth(depth, p.src_format), p.dst_format);
}

fragment float4 fs_reinterpret_depth_stencil_to_color(VertexOut in [[stage_in]],
                                                      depth2d<float> src [[texture(0)]],
                                                      texture2d<uint> src_stencil [[texture(1)]],
                                                      constant Params& p [[buffer(0)]]) {
    const uint2 texel = NearestTexel(in.position.xy, p);
    const uint raw = DepthToU24(src.read(texel)) | (src_stencil.read(texel).r << 24);
    return DecodeColor(raw, p.dst_format);
}

fragment DepthOut fs_reinterpret_color_to_depth(VertexOut in [[stage_in]],
                                                texture2d<float> src [[texture(0)]],
                                                constant Params& p [[buffer(0)]]) {
    const float4 color = src.read(NearestTexel(in.position.xy, p));
    DepthOut out;
    out.depth = DecodeDepth(EncodeColor(color, p.src_format), p.dst_format);
    return out;
}

fragment DepthStencilOut fs_reinterpret_color_to_depth_stencil(VertexOut in [[stage_in]],
                                                               texture2d<float> src [[texture(0)]],
                                                               constant Params& p [[buffer(0)]]) {
    const uint raw = EncodeColor(src.read(NearestTexel(in.position.xy, p)), p.src_format);
    DepthStencilOut out;
    out.depth = U24ToDepth(raw);
    out.stencil = raw >> 24;
    return out;
}
)MSL";

constexpr std::array<const char*, 12> FRAGMENT_FUNCTION_NAMES = {
    "fs_blit_nearest",
    "fs_blit_linear",
    "fs_blit_depth",
    "fs_blit_depth_stencil",
    "fs_clear_color",
    "fs_clear_depth",
    "fs_clear_depth_stencil",
    "fs_reinterpret_color_to_color",
    "fs_reinterpret_depth_to_color",
    "fs_reinterpret_depth_stencil_to_color",
    "fs_reinterpret_color_to_depth",
    "fs_reinterpret_color_to_depth_stencil",
};

/// PICA formats the reinterpretation shaders can encode/decode.
bool IsReinterpretableColor(VideoCore::PixelFormat format) {
    return static_cast<u32>(format) <= static_cast<u32>(VideoCore::PixelFormat::IA4);
}

bool IsReinterpretableDepth(VideoCore::PixelFormat format) {
    return format == VideoCore::PixelFormat::D16 || format == VideoCore::PixelFormat::D24 ||
           format == VideoCore::PixelFormat::D24S8;
}

Common::Vec4f RectToVec(const Common::Rectangle<u32>& rect) {
    return {static_cast<float>(rect.left), static_cast<float>(rect.bottom),
            static_cast<float>(rect.right), static_cast<float>(rect.top)};
}

/// Channel bit depths (r, g, b, a) of packed 16-bit formats; 8 for everything else.
std::array<u32, 4> ChannelBits(MTL::PixelFormat format) {
    switch (format) {
    case MTL::PixelFormatB5G6R5Unorm:
        return {5, 6, 5, 8};
    case MTL::PixelFormatA1BGR5Unorm:
        return {5, 5, 5, 1};
    case MTL::PixelFormatABGR4Unorm:
        return {4, 4, 4, 4};
    default:
        return {8, 8, 8, 8};
    }
}

/// Returns a 2D view of a single level/slice of texture.
Ref<MTL::Texture> MakeView(MTL::Texture* texture, MTL::PixelFormat format, u32 level, u32 slice) {
    return Adopt(texture->newTextureView(format, MTL::TextureType2D, NS::Range::Make(level, 1),
                                         NS::Range::Make(slice, 1)));
}

} // Anonymous namespace

bool IsDepthFormat(MTL::PixelFormat format) {
    switch (format) {
    case MTL::PixelFormatDepth16Unorm:
    case MTL::PixelFormatDepth32Float:
    case MTL::PixelFormatDepth24Unorm_Stencil8:
    case MTL::PixelFormatDepth32Float_Stencil8:
        return true;
    default:
        return false;
    }
}

bool HasStencil(MTL::PixelFormat format) {
    return format == MTL::PixelFormatDepth32Float_Stencil8 ||
           format == MTL::PixelFormatDepth24Unorm_Stencil8 || format == MTL::PixelFormatStencil8;
}

struct BlitHelper::Params {
    Common::Vec4f dst_rect;
    Common::Vec4f src_rect;
    std::array<float, 2> src_size;
    u32 src_format;
    u32 dst_format;
    Common::Vec4f color;
    float depth;
    u32 stencil;
    std::array<u32, 2> padding;
    std::array<u32, 4> dst_bits{8, 8, 8, 8};
};
static_assert(sizeof(Common::Vec4f) == 16);

BlitHelper::BlitHelper(const Instance& instance_, Scheduler& scheduler_)
    : instance{instance_}, scheduler{scheduler_} {
    static_assert(sizeof(Params) == 96, "Params must match the MSL layout");
    AutoreleasePool pool;
    MTL::Device* device = instance.GetDevice();

    MTL::CompileOptions* options = MTL::CompileOptions::alloc()->init();
    options->setFastMathEnabled(false);
    NS::Error* error = nullptr;
    library = Adopt(device->newLibrary(MakeNSString(BLIT_SHADER_SOURCE), options, &error));
    options->release();
    if (!library) {
        LOG_CRITICAL(Render, "Failed to compile the Metal blit shaders: {}",
                     error ? error->localizedDescription()->utf8String() : "unknown error");
        UNREACHABLE();
    }

    vertex_function = Adopt(library->newFunction(MakeNSString("vs_fullscreen")));
    ASSERT(vertex_function);
    for (std::size_t i = 0; i < FRAGMENT_FUNCTION_NAMES.size(); ++i) {
        fragment_functions[i] =
            Adopt(library->newFunction(MakeNSString(FRAGMENT_FUNCTION_NAMES[i])));
        ASSERT_MSG(fragment_functions[i], "Missing blit function {}", FRAGMENT_FUNCTION_NAMES[i]);
    }

    // Depth always passes and is written; the stencil value exported by the shader replaces
    // the attachment value.
    {
        MTL::StencilDescriptor* stencil = MTL::StencilDescriptor::alloc()->init();
        stencil->setStencilCompareFunction(MTL::CompareFunctionAlways);
        stencil->setStencilFailureOperation(MTL::StencilOperationReplace);
        stencil->setDepthFailureOperation(MTL::StencilOperationReplace);
        stencil->setDepthStencilPassOperation(MTL::StencilOperationReplace);
        stencil->setReadMask(0xFF);
        stencil->setWriteMask(0xFF);

        MTL::DepthStencilDescriptor* desc = MTL::DepthStencilDescriptor::alloc()->init();
        desc->setDepthCompareFunction(MTL::CompareFunctionAlways);
        desc->setDepthWriteEnabled(true);
        desc->setFrontFaceStencil(stencil);
        desc->setBackFaceStencil(stencil);
        depth_stencil_write = Adopt(device->newDepthStencilState(desc));
        desc->release();
        stencil->release();

        MTL::DepthStencilDescriptor* depth_only = MTL::DepthStencilDescriptor::alloc()->init();
        depth_only->setDepthCompareFunction(MTL::CompareFunctionAlways);
        depth_only->setDepthWriteEnabled(true);
        depth_write = Adopt(device->newDepthStencilState(depth_only));
        depth_only->release();

        MTL::DepthStencilDescriptor* none = MTL::DepthStencilDescriptor::alloc()->init();
        none->setDepthCompareFunction(MTL::CompareFunctionAlways);
        none->setDepthWriteEnabled(false);
        depth_stencil_none = Adopt(device->newDepthStencilState(none));
        none->release();
    }

    {
        MTL::SamplerDescriptor* desc = MTL::SamplerDescriptor::alloc()->init();
        desc->setMinFilter(MTL::SamplerMinMagFilterLinear);
        desc->setMagFilter(MTL::SamplerMinMagFilterLinear);
        desc->setMipFilter(MTL::SamplerMipFilterNotMipmapped);
        desc->setSAddressMode(MTL::SamplerAddressModeClampToEdge);
        desc->setTAddressMode(MTL::SamplerAddressModeClampToEdge);
        linear_sampler = Adopt(device->newSamplerState(desc));
        desc->release();
    }
}

BlitHelper::~BlitHelper() = default;

MTL::RenderPipelineState* BlitHelper::GetPipeline(Program program, MTL::PixelFormat color,
                                                  MTL::PixelFormat depth,
                                                  MTL::PixelFormat stencil) {
    const u64 key = (static_cast<u64>(program) << 48) | (static_cast<u64>(color) << 32) |
                    (static_cast<u64>(depth) << 16) | static_cast<u64>(stencil);
    if (const auto it = pipelines.find(key); it != pipelines.end()) {
        return it->second.get();
    }

    AutoreleasePool pool;
    MTL::RenderPipelineDescriptor* desc = MTL::RenderPipelineDescriptor::alloc()->init();
    desc->setVertexFunction(vertex_function.get());
    desc->setFragmentFunction(fragment_functions[static_cast<std::size_t>(program)].get());
    desc->colorAttachments()->object(0)->setPixelFormat(color);
    desc->setDepthAttachmentPixelFormat(depth);
    desc->setStencilAttachmentPixelFormat(stencil);
    desc->setInputPrimitiveTopology(MTL::PrimitiveTopologyClassTriangle);

    NS::Error* error = nullptr;
    Ref<MTL::RenderPipelineState> pipeline =
        Adopt(instance.GetDevice()->newRenderPipelineState(desc, &error));
    desc->release();
    if (!pipeline) {
        LOG_CRITICAL(Render, "Failed to create blit pipeline {}: {}",
                     FRAGMENT_FUNCTION_NAMES[static_cast<std::size_t>(program)],
                     error ? error->localizedDescription()->utf8String() : "unknown error");
        UNREACHABLE();
    }
    MTL::RenderPipelineState* result = pipeline.get();
    pipelines.emplace(key, std::move(pipeline));
    return result;
}

void BlitHelper::Draw(Program program, const Region& dst, const Params& params,
                      std::span<MTL::Texture* const> textures, bool linear) {
    if (dst.rect.GetWidth() == 0 || dst.rect.GetHeight() == 0) {
        return;
    }
    MTL::Texture* target = dst.texture;
    const MTL::PixelFormat format = target->pixelFormat();
    const bool is_depth = IsDepthFormat(format);
    const bool has_stencil = HasStencil(format);

    // Recorded by value; the target and the source views are retained by the closure.
    struct Command {
        RenderPass pass;
        MTL::RenderPipelineState* pipeline;
        MTL::DepthStencilState* depth_stencil;
        MTL::SamplerState* sampler;
        MTL::Viewport viewport;
        MTL::ScissorRect scissor;
        std::array<Ref<MTL::Texture>, 2> textures;
        u32 num_textures;
        bool set_stencil_reference;
        Params params;
    };
    Command command{};
    const RenderAttachment attachment{
        .texture = Retain(target),
        .level = dst.level,
        .slice = dst.slice,
        .load = MTL::LoadActionLoad,
        .store = MTL::StoreActionStore,
    };
    if (is_depth) {
        command.pass.depth = attachment;
        if (has_stencil) {
            command.pass.stencil = attachment;
        }
    } else {
        command.pass.color = attachment;
    }

    command.pipeline = GetPipeline(program, is_depth ? MTL::PixelFormatInvalid : format,
                                   is_depth ? format : MTL::PixelFormatInvalid,
                                   has_stencil ? format : MTL::PixelFormatInvalid);
    command.depth_stencil = !is_depth     ? depth_stencil_none.get()
                            : has_stencil ? depth_stencil_write.get()
                                          : depth_write.get();
    command.sampler = linear ? linear_sampler.get() : nullptr;

    const Common::Rectangle<u32>& rect = dst.rect;
    const u32 x = std::min(rect.left, rect.right);
    const u32 y = std::min(rect.bottom, rect.top);
    const u32 width = rect.GetWidth();
    const u32 height = rect.GetHeight();
    command.viewport = MTL::Viewport{static_cast<double>(x),     static_cast<double>(y),
                                     static_cast<double>(width), static_cast<double>(height),
                                     0.0,                        1.0};
    command.scissor = MTL::ScissorRect{x, y, width, height};
    command.set_stencil_reference = is_depth && has_stencil;
    ASSERT(textures.size() <= command.textures.size());
    command.num_textures = static_cast<u32>(textures.size());
    for (std::size_t i = 0; i < textures.size(); ++i) {
        command.textures[i] = Retain(textures[i]);
    }
    command.params = params;

    scheduler.Record([command = std::move(command)](CommandContext& ctx) {
        MTL::RenderCommandEncoder* encoder = ctx.RenderEncoder(command.pass);
        encoder->setRenderPipelineState(command.pipeline);
        encoder->setDepthStencilState(command.depth_stencil);
        encoder->setCullMode(MTL::CullModeNone);
        encoder->setTriangleFillMode(MTL::TriangleFillModeFill);
        encoder->setViewport(command.viewport);
        encoder->setScissorRect(command.scissor);
        if (command.set_stencil_reference) {
            encoder->setStencilReferenceValue(command.params.stencil);
        }
        for (u32 i = 0; i < command.num_textures; ++i) {
            encoder->setFragmentTexture(command.textures[i].get(), i);
        }
        if (command.sampler) {
            encoder->setFragmentSamplerState(command.sampler, 0);
        }
        encoder->setFragmentBytes(&command.params, sizeof(command.params), 0);
        encoder->drawPrimitives(MTL::PrimitiveTypeTriangle, NS::UInteger{0}, NS::UInteger{3});
    });
}

void BlitHelper::BlitColor(const Region& src, const Region& dst, bool linear) {
    ASSERT(src.texture != dst.texture);
    AutoreleasePool pool;
    const Ref<MTL::Texture> view =
        MakeView(src.texture, src.texture->pixelFormat(), src.level, src.slice);
    const Params params{
        .dst_rect = RectToVec(dst.rect),
        .src_rect = RectToVec(src.rect),
        .src_size = {static_cast<float>(view->width()), static_cast<float>(view->height())},
        .dst_bits = ChannelBits(dst.texture->pixelFormat()),
    };
    const std::array<MTL::Texture*, 1> textures{view.get()};
    Draw(linear ? Program::BlitLinear : Program::BlitNearest, dst, params, textures, linear);
}

void BlitHelper::BlitDepthStencil(const Region& src, const Region& dst) {
    ASSERT(src.texture != dst.texture);
    AutoreleasePool pool;
    const MTL::PixelFormat format = src.texture->pixelFormat();
    const Ref<MTL::Texture> depth_view = MakeView(src.texture, format, src.level, src.slice);
    const Params params{
        .dst_rect = RectToVec(dst.rect),
        .src_rect = RectToVec(src.rect),
        .src_size = {static_cast<float>(depth_view->width()),
                     static_cast<float>(depth_view->height())},
    };
    if (HasStencil(format) && HasStencil(dst.texture->pixelFormat())) {
        const Ref<MTL::Texture> stencil_view =
            MakeView(src.texture, MTL::PixelFormatX32_Stencil8, src.level, src.slice);
        const std::array<MTL::Texture*, 2> textures{depth_view.get(), stencil_view.get()};
        Draw(Program::BlitDepthStencil, dst, params, textures, false);
    } else {
        const std::array<MTL::Texture*, 1> textures{depth_view.get()};
        Draw(Program::BlitDepth, dst, params, textures, false);
    }
}

void BlitHelper::ClearColor(const Region& dst, const Common::Vec4f& color) {
    const Params params{
        .dst_rect = RectToVec(dst.rect),
        .src_rect = RectToVec(dst.rect),
        .src_size = {1.f, 1.f},
        .color = color,
    };
    Draw(Program::ClearColor, dst, params, {}, false);
}

void BlitHelper::ClearDepthStencil(const Region& dst, float depth, u8 stencil) {
    const Params params{
        .dst_rect = RectToVec(dst.rect),
        .src_rect = RectToVec(dst.rect),
        .src_size = {1.f, 1.f},
        .depth = depth,
        .stencil = stencil,
    };
    const bool has_stencil = HasStencil(dst.texture->pixelFormat());
    Draw(has_stencil ? Program::ClearDepthStencil : Program::ClearDepth, dst, params, {}, false);
}

bool BlitHelper::Reinterpret(const Region& src, VideoCore::PixelFormat src_format,
                             const Region& dst, VideoCore::PixelFormat dst_format) {
    const bool src_color = IsReinterpretableColor(src_format);
    const bool dst_color = IsReinterpretableColor(dst_format);
    const bool src_depth = IsReinterpretableDepth(src_format);
    const bool dst_depth = IsReinterpretableDepth(dst_format);
    if (!(src_color || src_depth) || !(dst_color || dst_depth) || (src_depth && dst_depth) ||
        src.texture == dst.texture) {
        return false;
    }

    AutoreleasePool pool;
    const MTL::PixelFormat src_native = src.texture->pixelFormat();
    const Ref<MTL::Texture> view = MakeView(src.texture, src_native, src.level, src.slice);
    const Params params{
        .dst_rect = RectToVec(dst.rect),
        .src_rect = RectToVec(src.rect),
        .src_size = {static_cast<float>(view->width()), static_cast<float>(view->height())},
        .src_format = static_cast<u32>(src_format),
        .dst_format = static_cast<u32>(dst_format),
    };

    if (src_color && dst_color) {
        const std::array<MTL::Texture*, 1> textures{view.get()};
        Draw(Program::ReinterpretColorToColor, dst, params, textures, false);
    } else if (src_depth && src_format == VideoCore::PixelFormat::D24S8) {
        const Ref<MTL::Texture> stencil_view =
            MakeView(src.texture, MTL::PixelFormatX32_Stencil8, src.level, src.slice);
        const std::array<MTL::Texture*, 2> textures{view.get(), stencil_view.get()};
        Draw(Program::ReinterpretDepthStencilToColor, dst, params, textures, false);
    } else if (src_depth) {
        const std::array<MTL::Texture*, 1> textures{view.get()};
        Draw(Program::ReinterpretDepthToColor, dst, params, textures, false);
    } else {
        const std::array<MTL::Texture*, 1> textures{view.get()};
        Draw(dst_format == VideoCore::PixelFormat::D24S8 ? Program::ReinterpretColorToDepthStencil
                                                         : Program::ReinterpretColorToDepth,
             dst, params, textures, false);
    }
    return true;
}

} // namespace Metal
