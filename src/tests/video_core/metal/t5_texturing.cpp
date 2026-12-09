// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// T5 texturing + TEV (Agent E).
//
// Oracles:
// - RasterizerSoftware for nearest sampling (all formats, wrap modes, units 0-2, cube and
//   projective textures) and for the TEV combiners.
// - The software rasterizer does not filter (nearest, level 0 only). Linear filtering and
//   mipmapping are therefore checked against a CPU model (SampleNearest / SampleBilinear below)
//   that is itself validated against the software rasterizer for nearest sampling ([t0] case).
//
// Texture contents come from the seeded VRAM (random texels, valid for every format including
// ETC1), so every texel of a texture is distinct with high probability.

#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_range.hpp>
#include <fmt/format.h>

#include "tests/video_core/metal/harness.h"
#include "video_core/renderer_metal/mtl_common.h"

using namespace MetalTest;
using Pica::TexturingRegs;
using TextureFormat = TexturingRegs::TextureFormat;
using TexConfig = TexturingRegs::TextureConfig;
using TevStage = TexturingRegs::TevStageConfig;

namespace {

constexpr std::array<PAddr, 3> TEX_ADDR{0x18300000, 0x18340000, 0x18380000};

constexpr std::array<TextureFormat, 14> ALL_FORMATS{
    TextureFormat::RGBA8, TextureFormat::RGB8, TextureFormat::RGB5A1, TextureFormat::RGB565,
    TextureFormat::RGBA4, TextureFormat::IA8,  TextureFormat::RG8,    TextureFormat::I8,
    TextureFormat::A8,    TextureFormat::IA4,  TextureFormat::I4,     TextureFormat::A4,
    TextureFormat::ETC1,  TextureFormat::ETC1A4};

const char* Name(TextureFormat format) {
    static constexpr std::array names{"RGBA8", "RGB8", "RGB5A1", "RGB565", "RGBA4",
                                      "IA8",   "RG8",  "I8",     "A8",     "IA4",
                                      "I4",    "A4",   "ETC1",   "ETC1A4"};
    return names[static_cast<u32>(format)];
}

u32 TextureBytes(u32 width, u32 height, TextureFormat format) {
    switch (format) {
    case TextureFormat::ETC1:
        return width * height / 2; // 4 bits per texel
    case TextureFormat::ETC1A4:
        return width * height; // 8 bits per texel
    default:
        return width * height * TexturingRegs::NibblesPerPixel(format) / 2;
    }
}

struct TexUnit {
    PAddr addr;
    u32 width;
    u32 height;
    TextureFormat format = TextureFormat::RGBA8;
    TexConfig::WrapMode wrap_s = TexConfig::ClampToEdge;
    TexConfig::WrapMode wrap_t = TexConfig::ClampToEdge;
    TexConfig::TextureFilter mag = TexConfig::Nearest;
    TexConfig::TextureFilter min = TexConfig::Nearest;
    TexConfig::TextureFilter mip = TexConfig::Nearest;
    u32 max_level = 0;
    u32 border = 0;
    TexConfig::TextureType type = TexConfig::Texture2D;
};

void SetupUnit(Pica::RegsInternal& regs, u32 index, const TexUnit& unit) {
    auto& tex = regs.texturing;
    TexConfig* config = nullptr;
    switch (index) {
    case 0:
        tex.main_config.texture0_enable.Assign(1);
        tex.texture0_format.Assign(unit.format);
        config = &tex.texture0;
        break;
    case 1:
        tex.main_config.texture1_enable.Assign(1);
        tex.texture1_format.Assign(unit.format);
        config = &tex.texture1;
        break;
    default:
        tex.main_config.texture2_enable.Assign(1);
        tex.texture2_format.Assign(unit.format);
        config = &tex.texture2;
        break;
    }
    config->type.Assign(index == 0 ? unit.type : TexConfig::Texture2D);
    config->address.Assign(unit.addr / 8);
    config->width.Assign(unit.width);
    config->height.Assign(unit.height);
    config->wrap_s.Assign(unit.wrap_s);
    config->wrap_t.Assign(unit.wrap_t);
    config->mag_filter.Assign(unit.mag);
    config->min_filter.Assign(unit.min);
    config->mip_filter.Assign(unit.mip);
    config->lod.max_level.Assign(unit.max_level);
    config->lod.min_level.Assign(0);
    config->lod.bias.Assign(0);
    config->border_color.raw = unit.border;
}

/// TEV stage 0 outputs texture `unit` unmodified.
void ShowTexture(Pica::RegsInternal& regs, u32 unit) {
    const auto source = static_cast<TevStage::Source>(static_cast<u32>(TevStage::Source::Texture0) +
                                                      unit);
    regs.texturing.tev_stage0.color_source1.Assign(source);
    regs.texturing.tev_stage0.alpha_source1.Assign(source);
}

/// Pixel rectangle with texture coordinates (s0, t0) at (x0, y0) and (s1, t1) at (x1, y1),
/// applied to all three coordinate sets.
std::vector<Pica::OutputVertex> TexRect(const FramebufferSetup& fb, u32 x0, u32 y0, u32 x1,
                                        u32 y1, Common::Vec2f st0, Common::Vec2f st1,
                                        Common::Vec4f color = {1.f, 1.f, 1.f, 1.f}) {
    const auto nx = [&](u32 x) { return static_cast<float>(x) / fb.width * 2.f - 1.f; };
    const auto ny = [&](u32 y) { return static_cast<float>(y) / fb.height * 2.f - 1.f; };
    const auto a = MakeVertex(nx(x0), ny(y0), -0.5f, color, {st0.x, st0.y});
    const auto b = MakeVertex(nx(x1), ny(y0), -0.5f, color, {st1.x, st0.y});
    const auto c = MakeVertex(nx(x1), ny(y1), -0.5f, color, {st1.x, st1.y});
    const auto d = MakeVertex(nx(x0), ny(y1), -0.5f, color, {st0.x, st1.y});
    return {a, b, c, a, c, d};
}

// ---------------------------------------------------------------------------------------------
// CPU texture model (validated against the software rasterizer in "[t0]" below)
// ---------------------------------------------------------------------------------------------

/// Decoded texture level indexed so that texture coordinate t grows with framebuffer row y.
/// The PICA inverts t when addressing texels (t = 0 is the last texel row) and the default
/// viewport maps framebuffer row 0 to NDC y = +1; the two inversions cancel. This convention is
/// validated against the software rasterizer by the "[t0]" case below.
struct TexImage {
    Image image;
    Common::Vec4<u8> At(s32 s, s32 t) const {
        return image.At(static_cast<u32>(s), static_cast<u32>(t));
    }
};

TexImage DecodeTexture(std::span<const u8> data, u32 width, u32 height, TextureFormat format) {
    return {DecodeColorBuffer(data, width, height, static_cast<VideoCore::PixelFormat>(format))};
}

s32 ClampToEdge(s32 v, s32 size) {
    return std::clamp(v, 0, size - 1);
}

Common::Vec4<u8> SampleNearest(const TexImage& tex, float u, float v) {
    const s32 w = static_cast<s32>(tex.image.width);
    const s32 h = static_cast<s32>(tex.image.height);
    const s32 s = static_cast<s32>(std::floor(u * w));
    const s32 t = static_cast<s32>(std::floor(v * h));
    return tex.At(ClampToEdge(s, w), ClampToEdge(t, h));
}

/// Nearest sampling at PICA coordinates (s, t) with the wrap modes of the software rasterizer, but
/// flooring negative coordinates like a GPU. t selects the row h - 1 - wrap(floor(t * h)).
Common::Vec4<u8> SampleWrapped(const TexImage& tex, float s, float t, TexConfig::WrapMode mode,
                               u32 border) {
    const s32 w = static_cast<s32>(tex.image.width);
    const s32 h = static_cast<s32>(tex.image.height);
    const s32 si = static_cast<s32>(std::floor(s * w));
    const s32 ti = static_cast<s32>(std::floor(t * h));
    const auto outside = [mode](s32 v, s32 size) {
        if (mode == TexConfig::ClampToBorder) {
            return v < 0 || v >= size;
        }
        return mode == TexConfig::ClampToBorder2 && v >= size;
    };
    if (outside(si, w) || outside(ti, h)) {
        return {static_cast<u8>(border), static_cast<u8>(border >> 8),
                static_cast<u8>(border >> 16), static_cast<u8>(border >> 24)};
    }
    const auto repeat = [](s32 v, s32 size) { return ((v % size) + size) % size; };
    const auto apply = [&](s32 v, s32 size) {
        switch (mode) {
        case TexConfig::ClampToEdge:
            return ClampToEdge(v, size);
        case TexConfig::ClampToEdge2:
            return v < 0 ? repeat(v, size) : ClampToEdge(v, size);
        case TexConfig::MirroredRepeat: {
            const s32 c = repeat(v, 2 * size);
            return c >= size ? 2 * size - 1 - c : c;
        }
        default:
            return repeat(v, size);
        }
    };
    return tex.At(apply(si, w), h - 1 - apply(ti, h));
}

/// Standard GPU bilinear filtering (texel centers at +0.5), clamp to edge.
Common::Vec4<u8> SampleBilinear(const TexImage& tex, float u, float v) {
    const s32 w = static_cast<s32>(tex.image.width);
    const s32 h = static_cast<s32>(tex.image.height);
    const float x = u * w - 0.5f;
    const float y = v * h - 0.5f;
    const s32 x0 = static_cast<s32>(std::floor(x));
    const s32 y0 = static_cast<s32>(std::floor(y));
    const float fx = x - x0;
    const float fy = y - y0;
    Common::Vec4<u8> out{};
    for (u32 c = 0; c < 4; ++c) {
        const auto texel = [&](s32 s, s32 t) {
            return static_cast<float>(tex.At(ClampToEdge(s, w), ClampToEdge(t, h))[c]);
        };
        const float top = texel(x0, y0) * (1.f - fx) + texel(x0 + 1, y0) * fx;
        const float bottom = texel(x0, y0 + 1) * (1.f - fx) + texel(x0 + 1, y0 + 1) * fx;
        out[c] = static_cast<u8>(std::lround(top * (1.f - fy) + bottom * fy));
    }
    return out;
}

/// Expected color buffer for a full-viewport rect sampling `tex` with texcoords (0,0)-(1,1),
/// TEV stage 0 = texture, everything else default. Pixels outside [x0,x1)x[y0,y1) keep `base`.
Image ExpectedTexRect(const Image& base, u32 x0, u32 y0, u32 x1, u32 y1,
                      const std::function<Common::Vec4<u8>(float, float)>& sample) {
    Image out = base;
    for (u32 y = y0; y < y1; ++y) {
        for (u32 x = x0; x < x1; ++x) {
            const float u = (static_cast<float>(x - x0) + 0.5f) / static_cast<float>(x1 - x0);
            const float v = (static_cast<float>(y - y0) + 0.5f) / static_cast<float>(y1 - y0);
            const auto c = sample(u, v);
            std::memcpy(&out.rgba[(static_cast<std::size_t>(y) * out.width + x) * 4], c.AsArray(),
                        4);
        }
    }
    return out;
}

/// Runs `scenario` on the software backend and returns {initial color buffer, final color
/// buffer, texture bytes at `tex_addr`}.
struct SoftwareRun {
    Image before;
    Image after;
    std::vector<u8> texture;
};

SoftwareRun RunSoftware(const FramebufferSetup& fb, PAddr tex_addr, u32 tex_bytes,
                        const Scenario& scenario, u64 seed) {
    SoftwareRun run;
    ScopedSettings settings{Settings::GraphicsAPI::Software};
    EmuEnv env{seed};
    const auto initial = env.Phys(fb.color_addr, fb.ColorSize());
    run.before = DecodeColorBuffer(initial, fb.width, fb.height, VideoCore::PixelFormat::RGBA8);
    const auto texture = env.Phys(tex_addr, tex_bytes);
    run.texture.assign(texture.begin(), texture.end());
    SoftwareBackend backend{env};
    {
        RegWriter writer{env};
        SetupDefaultState(writer.Regs(), fb);
        writer.Commit();
    }
    scenario(env, backend);
    backend.Finish();
    run.after = DecodeColorBuffer(env.Phys(fb.color_addr, fb.ColorSize()), fb.width, fb.height,
                                  VideoCore::PixelFormat::RGBA8);
    return run;
}

/// Runs on Metal only and returns the final RGBA8 color buffer.
Image RunMetal(const FramebufferSetup& fb, const Scenario& scenario, u64 seed) {
    ScopedSettings settings{Settings::GraphicsAPI::Metal};
    Metal::AutoreleasePool pool;
    EmuEnv env{seed};
    MetalBackend backend{env};
    {
        RegWriter writer{env};
        SetupDefaultState(writer.Regs(), fb);
        writer.Commit();
    }
    scenario(env, backend);
    backend.Finish();
    return DecodeColorBuffer(env.Phys(fb.color_addr, fb.ColorSize()), fb.width, fb.height,
                             VideoCore::PixelFormat::RGBA8);
}

void CheckAgainstModel(std::string_view name, const Image& expected, const Image& actual,
                       const Tolerance& tolerance) {
    const auto result = CompareImages(expected, actual, tolerance.max_channel_delta);
    INFO(result.Describe());
    CHECK(result.Passed(tolerance));
    if (!result.Passed(tolerance) || OracleOnly()) {
        DumpImages(name, expected, actual);
    }
}

constexpr Tolerance EXACT{0, 0.};

} // Anonymous namespace

// ---------------------------------------------------------------------------------------------
// Harness self-test (software only)
// ---------------------------------------------------------------------------------------------

TEST_CASE("CPU texture model matches software nearest sampling", "[metal][t0]") {
    const FramebufferSetup fb{};
    for (const TextureFormat format : ALL_FORMATS) {
        INFO(Name(format));
        const TexUnit unit{TEX_ADDR[0], 16, 32, format};
        const auto scenario = [&](EmuEnv& env, Backend& backend) {
            DrawWithDefaultState(env, backend, fb,
                                 TexRect(fb, 4, 0, 52, 64, {0.f, 0.f}, {1.f, 1.f}),
                                 [&](Pica::RegsInternal& regs) {
                                     SetupUnit(regs, 0, unit);
                                     ShowTexture(regs, 0);
                                 });
        };
        const auto run = RunSoftware(fb, unit.addr, TextureBytes(16, 32, format), scenario, 41);
        const TexImage tex = DecodeTexture(run.texture, 16, 32, format);
        const Image expected = ExpectedTexRect(
            run.before, 4, 0, 52, 64, [&](float u, float v) { return SampleNearest(tex, u, v); });
        const auto result = CompareImages(expected, run.after, 0);
        INFO(result.Describe());
        CHECK(result.Passed(EXACT));
        if (!result.Passed(EXACT)) {
            DumpImages(fmt::format("{}_{}", CurrentTestName(), Name(format)), expected,
                       run.after);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Sampling against the software rasterizer
// ---------------------------------------------------------------------------------------------

TEST_CASE("Every texture format samples exactly", "[metal][t5][t5tex]") {
    REQUIRE_METAL_DEVICE();
    const TextureFormat format = GENERATE(from_range(ALL_FORMATS));
    const u32 size = GENERATE(32u, 64u);
    INFO(Name(format) << " " << size << "x" << size);
    const FramebufferSetup fb{};
    // 32: 1:1 texel per pixel. 64: texture minified 2:1 at level 0 (nearest, no mipmaps).
    const TexUnit unit{TEX_ADDR[0], size, size, format};
    // Quarter-texel offset: with 2:1 minification pixel centers would otherwise fall exactly on
    // texel edges, where nearest sampling is ambiguous.
    const float q = 0.25f / static_cast<float>(size);
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        DrawWithDefaultState(env, backend, fb,
                             TexRect(fb, 16, 16, 48, 48, {q, q}, {1.f + q, 1.f + q}),
                             [&](Pica::RegsInternal& regs) {
                                 SetupUnit(regs, 0, unit);
                                 ShowTexture(regs, 0);
                             });
        // Magnified 1:2 into the whole framebuffer corner.
        DrawWithDefaultState(env, backend, fb, TexRect(fb, 0, 0, 16, 64, {0.f, 0.f}, {0.25f, 1.f}),
                             [&](Pica::RegsInternal& regs) {
                                 SetupUnit(regs, 0, unit);
                                 ShowTexture(regs, 0);
                             });
    };
    CheckFramebufferScenario(fmt::format("{}_{}_{}", CurrentTestName(), Name(format), size), fb,
                             scenario, EXACT, nullptr, 42);
}

TEST_CASE("Wrap modes and border color", "[metal][t5][t5tex]") {
    REQUIRE_METAL_DEVICE();
    const auto wrap = GENERATE(TexConfig::ClampToEdge, TexConfig::ClampToBorder, TexConfig::Repeat,
                               TexConfig::MirroredRepeat, TexConfig::ClampToEdge2,
                               TexConfig::ClampToBorder2);
    INFO("wrap " << static_cast<u32>(wrap));
    const FramebufferSetup fb{};
    TexUnit unit{TEX_ADDR[0], 16, 16, TextureFormat::RGBA8, wrap, wrap};
    unit.border = 0xC0408020;
    // The software rasterizer converts texel coordinates with a truncating cast, so negative
    // coordinates round toward zero there while GPUs (and the other hardware backends) floor.
    // Non-negative range: against the software rasterizer. Negative range: against a floor model,
    // which the non-negative run validates against software.
    // Texel coordinates never land exactly on a texel edge at pixel centers.
    for (const float st0 : {0.f, -1.f}) {
        const float st1 = st0 + 3.f;
        INFO("s, t in [" << st0 << ", " << st1 << "]");
        const auto scenario = [&](EmuEnv& env, Backend& backend) {
            DrawWithDefaultState(env, backend, fb,
                                 TexRect(fb, 0, 0, 64, 64, {st0, st0}, {st1, st1}),
                                 [&](Pica::RegsInternal& regs) {
                                     SetupUnit(regs, 0, unit);
                                     ShowTexture(regs, 0);
                                 });
        };
        const auto oracle = RunSoftware(fb, unit.addr, TextureBytes(16, 16, unit.format), scenario,
                                        43);
        const TexImage tex = DecodeTexture(oracle.texture, 16, 16, unit.format);
        const Image expected =
            ExpectedTexRect(oracle.before, 0, 0, 64, 64, [&](float u, float v) {
                return SampleWrapped(tex, st0 + 3.f * u, st0 + 3.f * (1.f - v), wrap, unit.border);
            });
        const std::string name =
            fmt::format("{}_{}_{}", CurrentTestName(), static_cast<u32>(wrap), st0 < 0 ? 1 : 0);
        if (st0 >= 0.f) {
            CheckAgainstModel(name + "_model", expected, oracle.after, EXACT);
        }
        if (OracleOnly()) {
            DumpImages(name, expected, oracle.after);
            continue;
        }
        CheckAgainstModel(name, expected, RunMetal(fb, scenario, 43), EXACT);
    }
}

TEST_CASE("Texture units 1 and 2, including texture2_use_coord1", "[metal][t5][t5tex]") {
    REQUIRE_METAL_DEVICE();
    const bool use_coord1 = GENERATE(false, true);
    INFO("texture2_use_coord1 " << use_coord1);
    const FramebufferSetup fb{};
    // Widths 16 (1:1 over 16-pixel columns), heights magnified 1x/2x/4x: no pixel center lands
    // on a texel edge.
    const std::array<TexUnit, 3> units{{{TEX_ADDR[0], 16, 64, TextureFormat::RGBA8},
                                        {TEX_ADDR[1], 16, 32, TextureFormat::RGB565},
                                        {TEX_ADDR[2], 16, 16, TextureFormat::IA8}}};
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        for (u32 i = 0; i < 3; ++i) {
            auto vertices = TexRect(fb, i * 16, 0, i * 16 + 16, 64, {0.f, 0.f}, {1.f, 1.f});
            // Distinct coordinate sets: tc1 mirrored in s, tc2 mirrored in t.
            for (auto& v : vertices) {
                v.tc1.x = Pica::f24::FromFloat32(1.f - v.tc0.x.ToFloat32());
                v.tc2.y = Pica::f24::FromFloat32(1.f - v.tc0.y.ToFloat32());
            }
            DrawWithDefaultState(env, backend, fb, vertices, [&](Pica::RegsInternal& regs) {
                for (u32 u = 0; u < 3; ++u) {
                    SetupUnit(regs, u, units[u]);
                }
                regs.texturing.main_config.texture2_use_coord1.Assign(use_coord1);
                ShowTexture(regs, i);
            });
        }
    };
    CheckFramebufferScenario(fmt::format("{}_{}", CurrentTestName(), use_coord1), fb, scenario,
                             EXACT, nullptr, 44);
}

TEST_CASE("Projective texture coordinates", "[metal][t5][t5tex]") {
    REQUIRE_METAL_DEVICE();
    const FramebufferSetup fb{};
    TexUnit unit{TEX_ADDR[0], 32, 32, TextureFormat::RGBA8};
    unit.type = TexConfig::Projection2D;
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        auto vertices = TexRect(fb, 0, 0, 64, 64, {0.f, 0.f}, {2.f, 2.f});
        // q = tc0_w varies per vertex: 2 on the right, 1 on the left (and 2.5 at the top).
        for (auto& v : vertices) {
            const float q = (v.pos.x.ToFloat32() > 0.f ? 2.f : 1.f) +
                            (v.pos.y.ToFloat32() > 0.f ? 0.5f : 0.f);
            v.tc0.x = Pica::f24::FromFloat32(v.tc0.x.ToFloat32() * 0.5f * q);
            v.tc0.y = Pica::f24::FromFloat32(v.tc0.y.ToFloat32() * 0.5f * q);
            v.tc0_w = Pica::f24::FromFloat32(q);
        }
        DrawWithDefaultState(env, backend, fb, vertices, [&](Pica::RegsInternal& regs) {
            SetupUnit(regs, 0, unit);
            ShowTexture(regs, 0);
        });
    };
    // Perspective division per pixel: texel boundaries may round differently at a few pixels.
    CheckFramebufferScenario(CurrentTestName(), fb, scenario, {0, 0.02}, nullptr, 45);
}

TEST_CASE("Cube map faces", "[metal][t5][t5tex]") {
    REQUIRE_METAL_DEVICE();
    const FramebufferSetup fb{};
    // Six faces of 16x16 RGBA8 (1 KB each) at 0x18300000 + n * 0x1000.
    TexUnit unit{TEX_ADDR[0], 16, 16, TextureFormat::RGBA8};
    unit.type = TexConfig::TextureCube;
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        // Direction vectors (s, t, r) = (tc0.u, tc0.v, tc0_w), one tile per major axis.
        const std::array<Common::Vec3f, 6> axes{{{1.f, 0.f, 0.f},
                                                 {-1.f, 0.f, 0.f},
                                                 {0.f, 1.f, 0.f},
                                                 {0.f, -1.f, 0.f},
                                                 {0.f, 0.f, 1.f},
                                                 {0.f, 0.f, -1.f}}};
        for (u32 face = 0; face < 6; ++face) {
            const u32 x0 = (face % 3) * 21;
            const u32 y0 = (face / 3) * 32;
            auto vertices = TexRect(fb, x0, y0, x0 + 21, y0 + 32, {0.f, 0.f}, {1.f, 1.f});
            const auto& axis = axes[face];
            for (auto& v : vertices) {
                // Spread the direction over +-0.6 of the face around its major axis.
                const float a = v.tc0.x.ToFloat32() * 1.2f - 0.6f;
                const float b = v.tc0.y.ToFloat32() * 1.2f - 0.6f;
                Common::Vec3f dir = axis;
                if (axis.x != 0.f) {
                    dir = {axis.x, a, b};
                } else if (axis.y != 0.f) {
                    dir = {a, axis.y, b};
                } else {
                    dir = {a, b, axis.z};
                }
                v.tc0.x = Pica::f24::FromFloat32(dir.x);
                v.tc0.y = Pica::f24::FromFloat32(dir.y);
                v.tc0_w = Pica::f24::FromFloat32(dir.z);
            }
            DrawWithDefaultState(env, backend, fb, vertices, [&](Pica::RegsInternal& regs) {
                SetupUnit(regs, 0, unit);
                for (u32 i = 0; i < 5; ++i) {
                    regs.texturing.cube_address[i].Assign((TEX_ADDR[0] + (i + 1) * 0x1000) / 8);
                }
                ShowTexture(regs, 0);
            });
        }
    };
    // Cube coordinate selection divides by the major axis per pixel; allow a few boundary texels.
    CheckFramebufferScenario(CurrentTestName(), fb, scenario, {0, 0.02}, nullptr, 46);
}

// ---------------------------------------------------------------------------------------------
// Filtering and mipmaps against the CPU model
// ---------------------------------------------------------------------------------------------

TEST_CASE("Bilinear magnification", "[metal][t5][t5tex]") {
    REQUIRE_METAL_DEVICE();
    const TextureFormat format = GENERATE(TextureFormat::RGBA8, TextureFormat::RGB565,
                                          TextureFormat::IA8, TextureFormat::ETC1A4);
    INFO(Name(format));
    const FramebufferSetup fb{};
    TexUnit unit{TEX_ADDR[0], 16, 16, format};
    unit.mag = TexConfig::Linear;
    unit.min = TexConfig::Linear;
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        DrawWithDefaultState(env, backend, fb, TexRect(fb, 0, 0, 64, 64, {0.f, 0.f}, {1.f, 1.f}),
                             [&](Pica::RegsInternal& regs) {
                                 SetupUnit(regs, 0, unit);
                                 ShowTexture(regs, 0);
                             });
    };
    const auto oracle = RunSoftware(fb, unit.addr, TextureBytes(16, 16, format), scenario, 47);
    const TexImage tex = DecodeTexture(oracle.texture, 16, 16, format);
    const Image expected = ExpectedTexRect(
        oracle.before, 0, 0, 64, 64, [&](float u, float v) { return SampleBilinear(tex, u, v); });
    if (OracleOnly()) {
        DumpImages(fmt::format("{}_{}", CurrentTestName(), Name(format)), expected, expected);
        return;
    }
    // GPUs filter with limited weight precision (8 fractional bits on Apple GPUs).
    CheckAgainstModel(fmt::format("{}_{}", CurrentTestName(), Name(format)), expected,
                      RunMetal(fb, scenario, 47), {2, 0.});
}

TEST_CASE("Mipmap level selection", "[metal][t5][t5tex]") {
    REQUIRE_METAL_DEVICE();
    const u32 target = GENERATE(64u, 32u, 16u, 8u);
    INFO("64x64 texture drawn at " << target << "x" << target);
    const FramebufferSetup fb{};
    TexUnit unit{TEX_ADDR[0], 64, 64, TextureFormat::RGBA8};
    unit.max_level = 3; // 64, 32, 16, 8 (tiled levels stop at 8x8)
    unit.mip = TexConfig::Nearest;
    u32 mip_bytes = 0;
    for (u32 size = 64; size >= 8; size /= 2) {
        mip_bytes += TextureBytes(size, size, unit.format);
    }
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        DrawWithDefaultState(env, backend, fb,
                             TexRect(fb, 0, 0, target, target, {0.f, 0.f}, {1.f, 1.f}),
                             [&](Pica::RegsInternal& regs) {
                                 SetupUnit(regs, 0, unit);
                                 ShowTexture(regs, 0);
                             });
    };
    const auto oracle = RunSoftware(fb, unit.addr, mip_bytes, scenario, 48);
    // Exact power-of-two minification: LOD = log2(64 / target), an integer.
    u32 level_size = 64;
    u32 offset = 0;
    while (level_size > target) {
        offset += TextureBytes(level_size, level_size, unit.format);
        level_size /= 2;
    }
    const TexImage level =
        DecodeTexture(std::span<const u8>{oracle.texture}.subspan(offset), level_size, level_size,
                      unit.format);
    // TexRect rows [0, target) are NDC y from -1 up: the last `target` rows of the decoded image.
    const Image expected =
        ExpectedTexRect(oracle.before, 0, fb.height - target, target, fb.height,
                        [&](float u, float v) { return SampleNearest(level, u, v); });
    if (OracleOnly()) {
        DumpImages(fmt::format("{}_{}", CurrentTestName(), target), expected, expected);
        return;
    }
    CheckAgainstModel(fmt::format("{}_{}", CurrentTestName(), target), expected,
                      RunMetal(fb, scenario, 48), EXACT);
}

// ---------------------------------------------------------------------------------------------
// TEV combiners
// ---------------------------------------------------------------------------------------------

namespace {

struct TevSetup {
    std::array<TevStage, 6> stages{};
    u32 update_mask_rgb = 0;
    u32 update_mask_a = 0;
    u32 buffer_color = 0;
};

TevSetup RandomTev(std::mt19937& rng) {
    using Source = TevStage::Source;
    using CM = TevStage::ColorModifier;
    const std::array sources{Source::PrimaryColor, Source::Texture0, Source::Texture1,
                             Source::PreviousBuffer, Source::Constant, Source::Previous};
    const std::array color_mods{CM::SourceColor,         CM::OneMinusSourceColor,
                                CM::SourceAlpha,         CM::OneMinusSourceAlpha,
                                CM::SourceRed,           CM::OneMinusSourceRed,
                                CM::SourceGreen,         CM::OneMinusSourceGreen,
                                CM::SourceBlue,          CM::OneMinusSourceBlue};
    const auto pick = [&](auto& list) { return list[rng() % list.size()]; };
    TevSetup setup;
    for (u32 i = 0; i < 6; ++i) {
        TevStage& stage = setup.stages[i];
        stage.sources_raw = 0;
        stage.modifiers_raw = 0;
        stage.ops_raw = 0;
        stage.scales_raw = 0;
        const auto source = [&] {
            Source s = pick(sources);
            // Stage 0 has no meaningful "previous" input.
            return (i == 0 && s == Source::Previous) ? Source::Constant : s;
        };
        stage.color_source1.Assign(source());
        stage.color_source2.Assign(source());
        stage.color_source3.Assign(source());
        stage.alpha_source1.Assign(source());
        stage.alpha_source2.Assign(source());
        stage.alpha_source3.Assign(source());
        stage.color_modifier1.Assign(pick(color_mods));
        stage.color_modifier2.Assign(pick(color_mods));
        stage.color_modifier3.Assign(pick(color_mods));
        stage.alpha_modifier1.Assign(static_cast<TevStage::AlphaModifier>(rng() % 8));
        stage.alpha_modifier2.Assign(static_cast<TevStage::AlphaModifier>(rng() % 8));
        stage.alpha_modifier3.Assign(static_cast<TevStage::AlphaModifier>(rng() % 8));
        stage.color_op.Assign(static_cast<TevStage::Operation>(rng() % 10));
        // Dot3_RGBA is only meaningful as a color op; alpha ops 0..7 excluding Dot3.
        u32 alpha_op = rng() % 10;
        if (alpha_op == 6 || alpha_op == 7) {
            alpha_op = 0;
        }
        stage.alpha_op.Assign(static_cast<TevStage::Operation>(alpha_op));
        stage.const_color = static_cast<u32>(rng());
        stage.color_scale.Assign(rng() % 3);
        stage.alpha_scale.Assign(rng() % 3);
    }
    setup.update_mask_rgb = rng() % 16;
    setup.update_mask_a = rng() % 16;
    setup.buffer_color = static_cast<u32>(rng());
    return setup;
}

void ApplyTev(Pica::RegsInternal& regs, const TevSetup& setup) {
    auto& tex = regs.texturing;
    const std::array<TevStage*, 6> stages{&tex.tev_stage0, &tex.tev_stage1, &tex.tev_stage2,
                                          &tex.tev_stage3, &tex.tev_stage4, &tex.tev_stage5};
    for (u32 i = 0; i < 6; ++i) {
        *stages[i] = setup.stages[i];
    }
    tex.tev_combiner_buffer_input.update_mask_rgb.Assign(setup.update_mask_rgb);
    tex.tev_combiner_buffer_input.update_mask_a.Assign(setup.update_mask_a);
    tex.tev_combiner_buffer_color.raw = setup.buffer_color;
}

} // Anonymous namespace

TEST_CASE("Random TEV configurations", "[metal][t5][t5tex]") {
    REQUIRE_METAL_DEVICE();
    const u32 batch = GENERATE(range(0u, 8u));
    INFO("batch " << batch);
    const FramebufferSetup fb{};
    // 64 configurations per batch, one 8x8 tile each. Inputs per tile: a flat primary color,
    // texture 0 (RGBA8) and texture 1 (RGB565) mapped 1:1 so every pixel sees different texels.
    std::mt19937 rng{0x7E5 + batch};
    std::vector<TevSetup> setups;
    std::vector<Common::Vec4f> colors;
    for (u32 i = 0; i < 64; ++i) {
        setups.push_back(RandomTev(rng));
        colors.push_back({(rng() % 256) / 255.f, (rng() % 256) / 255.f, (rng() % 256) / 255.f,
                          (rng() % 256) / 255.f});
    }
    const TexUnit tex0{TEX_ADDR[0], 64, 64, TextureFormat::RGBA8};
    const TexUnit tex1{TEX_ADDR[1], 64, 64, TextureFormat::RGB565};
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        for (u32 i = 0; i < 64; ++i) {
            const u32 x = (i % 8) * 8;
            const u32 y = (i / 8) * 8;
            const auto vertices =
                TexRect(fb, x, y, x + 8, y + 8, {x / 64.f, y / 64.f},
                        {(x + 8) / 64.f, (y + 8) / 64.f}, colors[i]);
            DrawWithDefaultState(env, backend, fb, vertices, [&](Pica::RegsInternal& regs) {
                SetupUnit(regs, 0, tex0);
                SetupUnit(regs, 1, tex1);
                ApplyTev(regs, setups[i]);
            });
        }
    };
    // The combiners work on 8-bit integers (the Metal shaders do as well): exact match.
    CheckFramebufferScenario(fmt::format("{}_{}", CurrentTestName(), batch), fb, scenario, EXACT,
                             nullptr, 49 + batch);
}

TEST_CASE("TEV operations one by one", "[metal][t5][t5tex]") {
    REQUIRE_METAL_DEVICE();
    const auto op = static_cast<TevStage::Operation>(GENERATE(range(0u, 10u)));
    const u32 scale = GENERATE(0u, 1u, 2u);
    INFO("op " << static_cast<u32>(op) << " scale " << scale);
    const FramebufferSetup fb{};
    const TexUnit tex0{TEX_ADDR[0], 64, 64, TextureFormat::RGBA8};
    const TexUnit tex1{TEX_ADDR[1], 64, 64, TextureFormat::RGBA8};
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        DrawWithDefaultState(
            // Primary color components are exact 8-bit values (x.5 rounds either way in the
            // software rasterizer, and the stage scales amplify it).
            env, backend, fb,
            TexRect(fb, 0, 0, 64, 64, {0.f, 0.f}, {1.f, 1.f},
                    {77 / 255.f, 153 / 255.f, 230 / 255.f, 128 / 255.f}),
            [&](Pica::RegsInternal& regs) {
                SetupUnit(regs, 0, tex0);
                SetupUnit(regs, 1, tex1);
                using Source = TevStage::Source;
                auto& stage = regs.texturing.tev_stage0;
                stage.color_source1.Assign(Source::Texture0);
                stage.color_source2.Assign(Source::Texture1);
                stage.color_source3.Assign(Source::PrimaryColor);
                stage.alpha_source1.Assign(Source::Texture0);
                stage.alpha_source2.Assign(Source::Texture1);
                stage.alpha_source3.Assign(Source::PrimaryColor);
                stage.modifiers_raw = 0;
                stage.color_op.Assign(op);
                stage.alpha_op.Assign(op == TevStage::Operation::Dot3_RGB ||
                                              op == TevStage::Operation::Dot3_RGBA
                                          ? TevStage::Operation::Modulate
                                          : op);
                stage.color_scale.Assign(scale);
                stage.alpha_scale.Assign(scale);
            });
    };
    CheckFramebufferScenario(
        fmt::format("{}_{}_{}", CurrentTestName(), static_cast<u32>(op), scale), fb, scenario,
        EXACT, nullptr, 60);
}
