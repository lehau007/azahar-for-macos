// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// T5 fragment lighting, fog, procedural textures and shadows (Agent F), against
// RasterizerSoftware. Gas rendering is not covered (the software rasterizer does not implement
// it either).
//
// Tolerances start where float GPU math vs the software rasterizer's float/fixed mix is
// expected to land; the reviewer may adjust them with measured data (see PLAN.md).

#include <array>
#include <cmath>
#include <cstring>
#include <functional>
#include <random>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_range.hpp>
#include <fmt/format.h>

#include "tests/video_core/metal/harness.h"

using namespace MetalTest;
using Pica::LightingRegs;
using Pica::TexturingRegs;
using TevStage = TexturingRegs::TevStageConfig;

namespace {

// ---------------------------------------------------------------------------------------------
// Encoders for PICA register formats
// ---------------------------------------------------------------------------------------------

u32 ToF16(float value) {
    return std::bit_cast<u16>(static_cast<_Float16>(value));
}

/// float20: 1 sign, 7 exponent (bias 63), 12 mantissa bits.
u32 ToF20(float value) {
    if (value == 0.f) {
        return 0;
    }
    const u32 bits = std::bit_cast<u32>(value);
    const u32 sign = bits >> 31;
    const s32 exponent = static_cast<s32>((bits >> 23) & 0xFF) - 127 + 63;
    if (exponent <= 0) {
        return sign << 19;
    }
    return (sign << 19) | (static_cast<u32>(std::min(exponent, 0x7F)) << 12) |
           ((bits & 0x7FFFFF) >> 11);
}

u32 LightColor(u32 r, u32 g, u32 b) {
    return (r << 20) | (g << 10) | b;
}

void SetColor(LightingRegs::LightColor& color, u32 raw) {
    static_assert(sizeof(color) == sizeof(raw));
    std::memcpy(&color, &raw, sizeof(raw));
}

/// Lighting LUT: 256 entries of f(i / 255), value 0.0.12 + |difference| 0.0.11 with sign bit.
std::vector<u32> LightingLut(const std::function<float(float)>& f) {
    std::vector<u32> entries(256);
    for (u32 i = 0; i < 256; ++i) {
        const float v = std::clamp(f(i / 255.f), 0.f, 1.f);
        const float next = std::clamp(f(std::min(i + 1, 255u) / 255.f), 0.f, 1.f);
        const u32 value = static_cast<u32>(std::lround(v * 4095.f));
        const float diff = next - v;
        const u32 magnitude = std::min<u32>(static_cast<u32>(std::lround(std::abs(diff) * 2047.f)),
                                            2047);
        entries[i] = value | (magnitude << 12) | ((diff < 0.f ? 1u : 0u) << 23);
    }
    return entries;
}

/// Fog LUT: 128 entries, value 0.0.11 in bits 13-23, signed difference 1.1.11 in bits 0-12.
std::vector<u32> FogLut(const std::function<float(float)>& f) {
    std::vector<u32> entries(128);
    for (u32 i = 0; i < 128; ++i) {
        const float v = std::clamp(f(i / 128.f), 0.f, 1.f);
        const float next = std::clamp(f((i + 1) / 128.f), 0.f, 1.f);
        const u32 value = static_cast<u32>(std::lround(v * 2047.f));
        const s32 diff = static_cast<s32>(std::lround((next - v) * 2047.f));
        entries[i] = (value << 13) | (static_cast<u32>(diff) & 0x1FFF);
    }
    return entries;
}

/// ProcTex value LUT: 128 entries, value 0.0.12 + signed difference 0.0.12 (bits 12-23).
std::vector<u32> ProcTexValueLut(const std::function<float(float)>& f) {
    std::vector<u32> entries(128);
    for (u32 i = 0; i < 128; ++i) {
        const float v = std::clamp(f(i / 127.f), 0.f, 1.f);
        const float next = std::clamp(f(std::min(i + 1, 127u) / 127.f), 0.f, 1.f);
        const u32 value = static_cast<u32>(std::lround(v * 4095.f));
        const s32 diff = std::clamp(static_cast<s32>(std::lround((next - v) * 4095.f)), -2048, 2047);
        entries[i] = value | ((static_cast<u32>(diff) & 0xFFF) << 12);
    }
    return entries;
}

/// Disables every lighting LUT; callers re-enable what they test.
void BasicLighting(Pica::RegsInternal& regs, u32 num_lights) {
    auto& l = regs.lighting;
    l.disable.Assign(0);
    regs.texturing.fragment_lighting_enable.Assign(1);
    l.max_light_index.Assign(num_lights - 1);
    l.config0.config.Assign(LightingRegs::LightingConfig::Config7);
    l.config0.enable_shadow.Assign(0);
    l.config0.enable_primary_alpha.Assign(0);
    l.config0.enable_secondary_alpha.Assign(0);
    l.config0.clamp_highlights.Assign(0);
    l.config0.bump_mode.Assign(LightingRegs::LightingBumpMode::None);
    l.config1.raw = 0;
    l.config1.disable_lut_d0.Assign(1);
    l.config1.disable_lut_d1.Assign(1);
    l.config1.disable_lut_fr.Assign(1);
    l.config1.disable_lut_rr.Assign(1);
    l.config1.disable_lut_rg.Assign(1);
    l.config1.disable_lut_rb.Assign(1);
    l.config1.disable_spot_atten.Assign(0xFF);
    l.config1.disable_dist_atten.Assign(0xFF);
    l.config1.disable_shadow.Assign(0xFF);
    SetColor(l.global_ambient, LightColor(20, 20, 30));
    l.light_enable.slot_0.Assign(0);
    l.light_enable.slot_1.Assign(1);
    l.light_enable.slot_2.Assign(2);
    l.light_enable.slot_3.Assign(3);
    l.light_enable.slot_4.Assign(4);
    l.light_enable.slot_5.Assign(5);
    l.light_enable.slot_6.Assign(6);
    l.light_enable.slot_7.Assign(7);
}

void SetLight(Pica::RegsInternal& regs, u32 index, Common::Vec3f position, bool directional,
              u32 diffuse, u32 ambient, u32 specular0, u32 specular1) {
    auto& light = regs.lighting.light[index];
    light.x.Assign(ToF16(position.x));
    light.y.Assign(ToF16(position.y));
    light.z.Assign(ToF16(position.z));
    light.config.directional.Assign(directional);
    light.config.two_sided_diffuse.Assign(0);
    light.config.geometric_factor_0.Assign(0);
    light.config.geometric_factor_1.Assign(0);
    SetColor(light.diffuse, diffuse);
    SetColor(light.ambient, ambient);
    SetColor(light.specular_0, specular0);
    SetColor(light.specular_1, specular1);
    light.spot_x.Assign(0);
    light.spot_y.Assign(0);
    light.spot_z.Assign(-2047);
    light.dist_atten_bias.Assign(ToF20(0.f));
    light.dist_atten_scale.Assign(ToF20(0.f));
}

/// TEV stage 0: primary fragment color + secondary fragment color (lighting output only).
void ShowLighting(Pica::RegsInternal& regs) {
    using Source = TevStage::Source;
    auto& stage = regs.texturing.tev_stage0;
    stage.color_source1.Assign(Source::PrimaryFragmentColor);
    stage.color_source2.Assign(Source::SecondaryFragmentColor);
    stage.alpha_source1.Assign(Source::PrimaryFragmentColor);
    stage.alpha_source2.Assign(Source::SecondaryFragmentColor);
    stage.color_op.Assign(TevStage::Operation::Add);
    stage.alpha_op.Assign(TevStage::Operation::Add);
}

/// Normalized quaternion rotating +Z to `normal`.
Common::Vec4f QuatFromNormal(Common::Vec3f n) {
    const float len = std::sqrt(n.x * n.x + n.y * n.y + n.z * n.z);
    n = n / len;
    // Rotation axis = z x n, angle = acos(n.z).
    Common::Vec3f axis{-n.y, n.x, 0.f};
    const float axis_len = std::sqrt(axis.x * axis.x + axis.y * axis.y);
    if (axis_len < 1e-6f) {
        return n.z > 0.f ? Common::Vec4f{0.f, 0.f, 0.f, 1.f} : Common::Vec4f{1.f, 0.f, 0.f, 0.f};
    }
    axis = axis / axis_len;
    const float half = std::acos(std::clamp(n.z, -1.f, 1.f)) / 2.f;
    const float s = std::sin(half);
    return {axis.x * s, axis.y * s, axis.z * s, std::cos(half)};
}

/// A full-viewport grid of quads whose normals bend across the screen (a dome), with view
/// vectors pointing from the surface towards the eye at (0, 0, 2).
std::vector<Pica::OutputVertex> Dome(u32 cells = 8) {
    std::vector<Pica::OutputVertex> out;
    const float step = 2.f / static_cast<float>(cells);
    const auto vertex = [](float x, float y) {
        auto v = MakeVertex(x, y, -0.5f, {1.f, 1.f, 1.f, 1.f}, {x * 0.5f + 0.5f, y * 0.5f + 0.5f});
        const auto q = QuatFromNormal({x * 0.8f, y * 0.8f, 1.f});
        v.quat = {Pica::f24::FromFloat32(q.x), Pica::f24::FromFloat32(q.y),
                  Pica::f24::FromFloat32(q.z), Pica::f24::FromFloat32(q.w)};
        v.view = {Pica::f24::FromFloat32(-x), Pica::f24::FromFloat32(-y),
                  Pica::f24::FromFloat32(2.f)};
        return v;
    };
    for (u32 j = 0; j < cells; ++j) {
        for (u32 i = 0; i < cells; ++i) {
            const float x0 = -1.f + step * i;
            const float y0 = -1.f + step * j;
            const auto a = vertex(x0, y0);
            const auto b = vertex(x0 + step, y0);
            const auto c = vertex(x0 + step, y0 + step);
            const auto d = vertex(x0, y0 + step);
            out.insert(out.end(), {a, b, c, a, c, d});
        }
    }
    return out;
}

/// Uploads the 24 lighting LUTs with distinct smooth curves.
void UploadAllLightingLuts(RegWriter& writer) {
    for (u32 table = 0; table < LightingRegs::NumLightingSampler; ++table) {
        const float k = 1.f + static_cast<float>(table % 7);
        writer.UploadLightingLut(table, LightingLut([k, table](float x) {
                                     return 0.5f + 0.5f * std::sin(k * 3.f * x + table);
                                 }));
    }
}

constexpr Tolerance LIGHTING{3, 0.02};

} // Anonymous namespace

// ---------------------------------------------------------------------------------------------
// Lighting
// ---------------------------------------------------------------------------------------------

TEST_CASE("Lighting: diffuse, ambient and specular without LUTs", "[metal][t5][t5light]") {
    REQUIRE_METAL_DEVICE();
    const u32 lights = GENERATE(1u, 3u, 8u);
    const bool directional = GENERATE(false, true);
    INFO(lights << " lights, directional " << directional);
    const FramebufferSetup fb{};
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        DrawWithDefaultState(env, backend, fb, Dome(), [&](Pica::RegsInternal& regs) {
            BasicLighting(regs, lights);
            for (u32 i = 0; i < lights; ++i) {
                const float a = static_cast<float>(i) * 0.8f;
                // Keep the sum of all lights below saturation.
                const auto k = [lights](u32 v) { return v / lights; };
                SetLight(regs, i, {std::cos(a), std::sin(a), 1.5f}, directional,
                         LightColor(k(160 - i * 10), k(90 + i * 15), k(60 + i * 20)),
                         LightColor(k(10), k(5), k(i * 3)), LightColor(k(70), k(70), k(90)),
                         LightColor(k(30), k(60), k(20)));
            }
            ShowLighting(regs);
        });
    };
    CheckFramebufferScenario(fmt::format("{}_{}_{}", CurrentTestName(), lights, directional), fb,
                             scenario, LIGHTING, nullptr, 70);
}

TEST_CASE("Lighting: random LUT configurations", "[metal][t5][t5light]") {
    REQUIRE_METAL_DEVICE();
    const u32 seed = GENERATE(range(0u, 12u));
    INFO("seed " << seed);
    const FramebufferSetup fb{};
    std::mt19937 rng{0x11C + seed};
    const std::array configs{LightingRegs::LightingConfig::Config0, LightingRegs::LightingConfig::Config1,
                             LightingRegs::LightingConfig::Config2, LightingRegs::LightingConfig::Config3,
                             LightingRegs::LightingConfig::Config4, LightingRegs::LightingConfig::Config5,
                             LightingRegs::LightingConfig::Config6, LightingRegs::LightingConfig::Config7};
    // 1x, 2x, 0.25x, 0.5x (4x/8x saturate almost everything with these LUTs).
    const std::array scales{0u, 1u, 6u, 7u};
    const auto config = configs[rng() % configs.size()];
    const u32 lights = 1 + rng() % 4;
    const u32 inputs = static_cast<u32>(rng());
    const u32 abs_bits = static_cast<u32>(rng());
    std::array<u32, 7> lut_scales{};
    for (auto& s : lut_scales) {
        s = scales[rng() % scales.size()];
    }
    const bool spot = rng() % 2;
    const bool dist = rng() % 2;
    const bool clamp_highlights = rng() % 2;
    const bool primary_alpha = rng() % 2;
    const bool secondary_alpha = rng() % 2;
    const u32 geometric = rng() % 4;

    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        RegWriter writer{env};
        UploadAllLightingLuts(writer);
        DrawWithDefaultState(env, backend, fb, Dome(), [&](Pica::RegsInternal& regs) {
            BasicLighting(regs, lights);
            auto& l = regs.lighting;
            l.config0.config.Assign(config);
            l.config0.clamp_highlights.Assign(clamp_highlights);
            l.config0.enable_primary_alpha.Assign(primary_alpha);
            l.config0.enable_secondary_alpha.Assign(secondary_alpha);
            l.config1.disable_lut_d0.Assign(0);
            l.config1.disable_lut_d1.Assign(0);
            l.config1.disable_lut_fr.Assign(0);
            l.config1.disable_lut_rr.Assign(0);
            l.config1.disable_lut_rg.Assign(0);
            l.config1.disable_lut_rb.Assign(0);
            l.config1.disable_spot_atten.Assign(spot ? 0 : 0xFF);
            l.config1.disable_dist_atten.Assign(dist ? 0 : 0xFF);
            // Six LUT inputs (NH..CP), 3 bits each.
            l.lut_input.d0.Assign(static_cast<LightingRegs::LightingLutInput>((inputs >> 0) % 6));
            l.lut_input.d1.Assign(static_cast<LightingRegs::LightingLutInput>((inputs >> 3) % 6));
            l.lut_input.sp.Assign(static_cast<LightingRegs::LightingLutInput>((inputs >> 6) % 6));
            l.lut_input.fr.Assign(static_cast<LightingRegs::LightingLutInput>((inputs >> 9) % 6));
            l.lut_input.rb.Assign(static_cast<LightingRegs::LightingLutInput>((inputs >> 12) % 6));
            l.lut_input.rg.Assign(static_cast<LightingRegs::LightingLutInput>((inputs >> 15) % 6));
            l.lut_input.rr.Assign(static_cast<LightingRegs::LightingLutInput>((inputs >> 18) % 6));
            l.abs_lut_input.disable_d0.Assign((abs_bits >> 0) & 1);
            l.abs_lut_input.disable_d1.Assign((abs_bits >> 1) & 1);
            l.abs_lut_input.disable_sp.Assign((abs_bits >> 2) & 1);
            l.abs_lut_input.disable_fr.Assign((abs_bits >> 3) & 1);
            l.abs_lut_input.disable_rb.Assign((abs_bits >> 4) & 1);
            l.abs_lut_input.disable_rg.Assign((abs_bits >> 5) & 1);
            l.abs_lut_input.disable_rr.Assign((abs_bits >> 6) & 1);
            using Scale = LightingRegs::LightingScale;
            l.lut_scale.d0.Assign(static_cast<Scale>(lut_scales[0]));
            l.lut_scale.d1.Assign(static_cast<Scale>(lut_scales[1]));
            l.lut_scale.sp.Assign(static_cast<Scale>(lut_scales[2]));
            l.lut_scale.fr.Assign(static_cast<Scale>(lut_scales[3]));
            l.lut_scale.rb.Assign(static_cast<Scale>(lut_scales[4]));
            l.lut_scale.rg.Assign(static_cast<Scale>(lut_scales[5]));
            l.lut_scale.rr.Assign(static_cast<Scale>(lut_scales[6]));
            for (u32 i = 0; i < lights; ++i) {
                const float a = static_cast<float>(i) * 1.3f + seed;
                const auto k = [lights](u32 v) { return v / lights; };
                SetLight(regs, i, {std::cos(a) * 0.7f, std::sin(a) * 0.7f, 1.2f}, false,
                         LightColor(k(110), k(90), k(70)), LightColor(k(15), k(10), k(5)),
                         LightColor(k(90), k(80), k(40)), LightColor(k(30), k(60), k(100)));
                auto& light = l.light[i];
                light.config.geometric_factor_0.Assign(geometric & 1);
                light.config.geometric_factor_1.Assign(geometric >> 1);
                light.config.two_sided_diffuse.Assign(i % 2);
                // Spotlight pointing at the screen center, s1.11 fixed point.
                light.spot_x.Assign(static_cast<s32>(-std::cos(a) * 0.5f * 2047));
                light.spot_y.Assign(static_cast<s32>(-std::sin(a) * 0.5f * 2047));
                light.spot_z.Assign(static_cast<s32>(-0.7f * 2047));
                light.dist_atten_scale.Assign(ToF20(0.4f));
                light.dist_atten_bias.Assign(ToF20(0.1f));
            }
            ShowLighting(regs);
        });
    };
    CheckFramebufferScenario(fmt::format("{}_{}", CurrentTestName(), seed), fb, scenario,
                             LIGHTING, nullptr, 71);
}

TEST_CASE("Lighting: bump and tangent mapping", "[metal][t5][t5light]") {
    REQUIRE_METAL_DEVICE();
    const auto mode = GENERATE(LightingRegs::LightingBumpMode::NormalMap,
                               LightingRegs::LightingBumpMode::TangentMap);
    const bool renorm = GENERATE(true, false);
    INFO("bump mode " << static_cast<u32>(mode) << " renormalize " << renorm);
    const FramebufferSetup fb{};
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        RegWriter writer{env};
        UploadAllLightingLuts(writer);
        DrawWithDefaultState(env, backend, fb, Dome(), [&](Pica::RegsInternal& regs) {
            BasicLighting(regs, 2);
            auto& l = regs.lighting;
            l.config0.bump_mode.Assign(mode);
            l.config0.bump_selector.Assign(0);
            l.config0.disable_bump_renorm.Assign(!renorm);
            l.config1.disable_lut_d0.Assign(0);
            l.lut_input.d0.Assign(LightingRegs::LightingLutInput::NH);
            SetLight(regs, 0, {0.5f, 0.5f, 1.f}, false, LightColor(110, 110, 110),
                     LightColor(10, 10, 10), LightColor(60, 40, 20), 0);
            SetLight(regs, 1, {-0.5f, -0.2f, 1.f}, true, LightColor(30, 60, 110), 0,
                     LightColor(20, 20, 20), 0);
            // Texture 0 = the normal map (seeded random RGBA8, 1:1).
            SetupTexture0(regs, 0x18300000, 64, 64, TexturingRegs::TextureFormat::RGBA8);
            ShowLighting(regs);
        });
    };
    CheckFramebufferScenario(fmt::format("{}_{}_{}", CurrentTestName(), static_cast<u32>(mode),
                                         renorm),
                             fb, scenario, LIGHTING, nullptr, 72);
}

TEST_CASE("Lighting: shadow attenuation from a texture", "[metal][t5][t5light]") {
    REQUIRE_METAL_DEVICE();
    const u32 variant = GENERATE(range(0u, 4u));
    INFO("variant " << variant);
    const FramebufferSetup fb{};
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        DrawWithDefaultState(env, backend, fb, Dome(), [&](Pica::RegsInternal& regs) {
            BasicLighting(regs, 2);
            auto& l = regs.lighting;
            l.config0.enable_shadow.Assign(1);
            l.config0.shadow_selector.Assign(0);
            l.config0.shadow_primary.Assign(variant & 1);
            l.config0.shadow_secondary.Assign(1);
            l.config0.shadow_invert.Assign(variant >> 1);
            l.config0.shadow_alpha.Assign(variant == 3);
            l.config1.disable_shadow.Assign(0x02); // light 1 ignores shadows
            SetLight(regs, 0, {0.3f, 0.4f, 1.f}, false, LightColor(130, 100, 80),
                     LightColor(10, 10, 10), LightColor(50, 50, 50), 0);
            SetLight(regs, 1, {-0.6f, 0.1f, 1.f}, true, LightColor(40, 80, 160), 0, 0, 0);
            SetupTexture0(regs, 0x18300000, 64, 64, TexturingRegs::TextureFormat::RGBA8);
            ShowLighting(regs);
        });
    };
    CheckFramebufferScenario(fmt::format("{}_{}", CurrentTestName(), variant), fb, scenario,
                             LIGHTING, nullptr, 73);
}

// ---------------------------------------------------------------------------------------------
// Fog
// ---------------------------------------------------------------------------------------------

TEST_CASE("Fog with a LUT", "[metal][t5][t5fog]") {
    REQUIRE_METAL_DEVICE();
    const bool flip = GENERATE(false, true);
    const auto zbuffer = GENERATE(Pica::RasterizerRegs::DepthBuffering::ZBuffering,
                                  Pica::RasterizerRegs::DepthBuffering::WBuffering);
    INFO("flip " << flip << " depth mode " << static_cast<u32>(zbuffer));
    const FramebufferSetup fb{};
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        RegWriter writer{env};
        writer.UploadFogLut(FogLut([](float x) { return 1.f - x * x; }));
        std::vector<Pica::OutputVertex> quad{
            MakeVertex(-1.f, -1.f, -0.05f, {1.f, 0.f, 0.f, 1.f}, {0.f, 0.f}, 0.5f),
            MakeVertex(1.f, -1.f, -0.95f, {0.f, 1.f, 0.f, 1.f}, {0.f, 0.f}, 1.f),
            MakeVertex(1.f, 1.f, -0.6f, {0.f, 0.f, 1.f, 1.f}, {0.f, 0.f}, 0.8f),
            MakeVertex(-1.f, -1.f, -0.05f, {1.f, 0.f, 0.f, 1.f}, {0.f, 0.f}, 0.5f),
            MakeVertex(1.f, 1.f, -0.6f, {0.f, 0.f, 1.f, 1.f}, {0.f, 0.f}, 0.8f),
            MakeVertex(-1.f, 1.f, -0.3f, {1.f, 1.f, 1.f, 1.f}, {0.f, 0.f}, 0.6f),
        };
        DrawWithDefaultState(env, backend, fb, quad, [&](Pica::RegsInternal& regs) {
            regs.texturing.fog_mode.Assign(TexturingRegs::FogMode::Fog);
            regs.texturing.fog_flip.Assign(flip);
            regs.texturing.fog_color.r.Assign(0x80);
            regs.texturing.fog_color.g.Assign(0x90);
            regs.texturing.fog_color.b.Assign(0xA0);
            regs.rasterizer.depthmap_enable.Assign(zbuffer);
        });
    };
    CheckFramebufferScenario(fmt::format("{}_{}_{}", CurrentTestName(), flip,
                                         static_cast<u32>(zbuffer)),
                             fb, scenario, {2, 0.}, nullptr, 74);
}

// ---------------------------------------------------------------------------------------------
// Procedural textures
// ---------------------------------------------------------------------------------------------

TEST_CASE("Procedural texture configurations", "[metal][t5][t5proctex]") {
    REQUIRE_METAL_DEVICE();
    const u32 seed = GENERATE(range(0u, 16u));
    INFO("seed " << seed);
    const FramebufferSetup fb{};
    std::mt19937 rng{0x9C7E + seed};
    using Clamp = TexturingRegs::ProcTexClamp;
    using Combiner = TexturingRegs::ProcTexCombiner;
    using Filter = TexturingRegs::ProcTexFilter;
    const auto u_clamp = static_cast<Clamp>(rng() % 5);
    const auto v_clamp = static_cast<Clamp>(rng() % 5);
    const auto color_combiner = static_cast<Combiner>(rng() % 10);
    const auto alpha_combiner = static_cast<Combiner>(rng() % 10);
    const bool separate_alpha = rng() % 2;
    const bool noise = rng() % 2;
    const auto u_shift = static_cast<TexturingRegs::ProcTexShift>(rng() % 3);
    const auto v_shift = static_cast<TexturingRegs::ProcTexShift>(rng() % 3);
    // Mipmapped filters need LOD from derivatives, which the software rasterizer does not
    // compute; only the base filters are compared here.
    const auto filter = rng() % 2 ? Filter::Linear : Filter::Nearest;
    const u32 width = 32 + rng() % 96;
    const u32 offset = rng() % (256 - width);
    const u32 coordinates = rng() % 3;

    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        RegWriter writer{env};
        writer.UploadProcTexLut(0, ProcTexValueLut([](float x) { return x * x; }));
        writer.UploadProcTexLut(2, ProcTexValueLut([](float x) { return std::sqrt(x); }));
        writer.UploadProcTexLut(3, ProcTexValueLut([](float x) { return 1.f - x; }));
        std::vector<u32> colors(256);
        std::vector<u32> diffs(256);
        for (u32 i = 0; i < 256; ++i) {
            const u32 r = (i * 3) & 0xFF;
            const u32 g = 255 - i;
            const u32 b = (i * i / 255) & 0xFF;
            const u32 a = 128 + i / 2;
            colors[i] = r | (g << 8) | (b << 16) | (a << 24);
        }
        for (u32 i = 0; i < 256; ++i) {
            const u32 next = colors[std::min(i + 1, 255u)];
            u32 diff = 0;
            for (u32 c = 0; c < 4; ++c) {
                const s32 d = (static_cast<s32>((next >> (c * 8)) & 0xFF) -
                               static_cast<s32>((colors[i] >> (c * 8)) & 0xFF)) /
                              2;
                diff |= (static_cast<u32>(d) & 0xFF) << (c * 8);
            }
            diffs[i] = diff;
        }
        writer.UploadProcTexLut(4, colors);
        writer.UploadProcTexLut(5, diffs);

        std::vector<Pica::OutputVertex> quad = FullScreenQuad({1.f, 1.f, 1.f, 1.f});
        for (auto& v : quad) {
            // Coordinates in [-1.5, 2.5] to exercise clamping and repetition.
            const float s = v.tc0.x.ToFloat32() * 4.f - 1.5f;
            const float t = v.tc0.y.ToFloat32() * 4.f - 1.5f;
            v.tc0 = {Pica::f24::FromFloat32(s), Pica::f24::FromFloat32(t)};
            v.tc1 = {Pica::f24::FromFloat32(t), Pica::f24::FromFloat32(s)};
            v.tc2 = {Pica::f24::FromFloat32(s * 0.5f), Pica::f24::FromFloat32(t * 0.5f)};
        }
        DrawWithDefaultState(env, backend, fb, quad, [&](Pica::RegsInternal& regs) {
            auto& tex = regs.texturing;
            tex.main_config.texture3_enable.Assign(1);
            tex.main_config.texture3_coordinates.Assign(coordinates);
            tex.proctex.u_clamp.Assign(u_clamp);
            tex.proctex.v_clamp.Assign(v_clamp);
            tex.proctex.color_combiner.Assign(color_combiner);
            tex.proctex.alpha_combiner.Assign(alpha_combiner);
            tex.proctex.separate_alpha.Assign(separate_alpha);
            tex.proctex.noise_enable.Assign(noise);
            tex.proctex.u_shift.Assign(u_shift);
            tex.proctex.v_shift.Assign(v_shift);
            tex.proctex_noise_u.amplitude.Assign(0x0800); // 0.5 in fixed1.3.12
            tex.proctex_noise_u.phase.Assign(ToF16(0.3f));
            tex.proctex_noise_v.amplitude.Assign(0x0400);
            tex.proctex_noise_v.phase.Assign(ToF16(0.7f));
            tex.proctex_noise_frequency.u.Assign(ToF16(1.5f));
            tex.proctex_noise_frequency.v.Assign(ToF16(2.5f));
            tex.proctex_lut.filter.Assign(filter);
            tex.proctex_lut.lod_min.Assign(0);
            tex.proctex_lut.lod_max.Assign(0);
            tex.proctex_lut.width.Assign(width);
            tex.proctex_lut_offset.level0.Assign(offset);
            using Source = TevStage::Source;
            tex.tev_stage0.color_source1.Assign(Source::Texture3);
            tex.tev_stage0.alpha_source1.Assign(Source::Texture3);
        });
    };
    CheckFramebufferScenario(fmt::format("{}_{}", CurrentTestName(), seed), fb, scenario,
                             {3, 0.02}, nullptr, 75);
}

// ---------------------------------------------------------------------------------------------
// Shadows
// ---------------------------------------------------------------------------------------------

TEST_CASE("Shadow map rendering", "[metal][t5][t5shadow]") {
    REQUIRE_METAL_DEVICE();
    const u32 variant = GENERATE(range(0u, 3u));
    INFO("variant " << variant);
    // The shadow map is an RGBA8 color buffer holding D24 depth + 8-bit penumbra intensity.
    const FramebufferSetup fb{};
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        // Clear the shadow map to depth 1.0 / intensity 0xFF (bytes 0-2: big-endian depth,
        // byte 3: penumbra intensity), as games do with a 32-bit memory fill.
        auto memory = env.Phys(fb.color_addr, fb.ColorSize());
        std::fill(memory.begin(), memory.end(), u8{0xFF});
        backend.Rasterizer().InvalidateRegion(fb.color_addr, fb.ColorSize());
        const std::array<std::vector<Pica::OutputVertex>, 3> casters{{
            {MakeVertex(-0.9f, -0.9f, -0.2f, {0.f, 0.f, 0.f, 1.f}),
             MakeVertex(0.7f, -0.6f, -0.5f, {0.f, 0.f, 0.f, 1.f}),
             MakeVertex(-0.2f, 0.8f, -0.8f, {0.f, 0.f, 0.f, 1.f})},
            {MakeVertex(-0.5f, -0.2f, -0.6f, {0.f, 0.5f, 0.f, 1.f}),
             MakeVertex(0.9f, 0.1f, -0.3f, {0.f, 0.2f, 0.f, 1.f}),
             MakeVertex(0.3f, 0.95f, -0.4f, {0.f, 1.f, 0.f, 1.f})},
            {MakeVertex(-1.f, 0.3f, -0.1f, {0.f, 1.f, 0.f, 1.f}),
             MakeVertex(0.2f, -1.f, -0.9f, {0.f, 0.3f, 0.f, 1.f}),
             MakeVertex(1.f, 1.f, -0.5f, {0.f, 0.7f, 0.f, 1.f})},
        }};
        for (u32 i = 0; i <= variant; ++i) {
            DrawWithDefaultState(env, backend, fb, casters[i], [&](Pica::RegsInternal& regs) {
                regs.framebuffer.output_merger.fragment_operation_mode.Assign(
                    Pica::FramebufferRegs::FragmentOperationMode::Shadow);
                regs.framebuffer.shadow.constant.Assign(ToF16(1.f));
                regs.framebuffer.shadow.linear.Assign(ToF16(0.5f));
            });
        }
    };
    // Compared as (24-bit depth, intensity) per pixel, not per byte: a few LSB of depth carry
    // between the bytes. The depth tolerance covers the software rasterizer's fill-rule bias (see
    // DepthTolerance in t5_raster_core.cpp); edge coverage may differ on a few pixels.
    const std::array<Region, 1> regions{{{fb.color_addr, fb.ColorSize()}}};
    const auto result = RunBoth(scenario, regions, 76);
    const auto& expected = result.software[0];
    const auto& actual = result.metal[0];
    REQUIRE(expected.size() == actual.size());
    const auto depth_of = [](const std::vector<u8>& bytes, std::size_t i) {
        return static_cast<s32>((bytes[i] << 16) | (bytes[i + 1] << 8) | bytes[i + 2]);
    };
    u32 mismatched = 0;
    u32 written = 0;
    s32 worst_depth = 0;
    for (std::size_t i = 0; i + 3 < expected.size(); i += 4) {
        const s32 depth_delta = std::abs(depth_of(expected, i) - depth_of(actual, i));
        const s32 intensity_delta = std::abs(expected[i + 3] - actual[i + 3]);
        written += depth_of(expected, i) != 0xFFFFFF || expected[i + 3] != 0xFF;
        if (depth_delta > 48 || intensity_delta > 4) {
            ++mismatched;
        } else {
            worst_depth = std::max(worst_depth, depth_delta);
        }
    }
    const u32 pixels = fb.width * fb.height;
    INFO(mismatched << " of " << pixels << " pixels differ, worst depth delta of the others "
                    << worst_depth);
    CHECK(written > pixels / 20); // the casters must actually have been drawn
    const bool matches = mismatched <= pixels / 50;
    CHECK(matches);
    if (!matches || OracleOnly()) {
        const auto format = ToPixelFormat(fb.color_format);
        DumpImages(fmt::format("{}_{}", CurrentTestName(), variant),
                   DecodeColorBuffer(expected, fb.width, fb.height, format),
                   DecodeColorBuffer(actual, fb.width, fb.height, format));
    }
}

TEST_CASE("Shadow texture sampling", "[metal][t5][t5shadow]") {
    REQUIRE_METAL_DEVICE();
    const bool orthographic = GENERATE(true, false);
    INFO("orthographic " << orthographic);
    const FramebufferSetup fb{};
    constexpr PAddr SHADOW_ADDR = 0x18300000;
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        // A shadow map (bytes 0-2: big-endian depth, byte 3: penumbra intensity, left seeded)
        // with depth growing through memory order.
        auto memory = env.Phys(SHADOW_ADDR, 64 * 64 * 4);
        for (std::size_t i = 0; i < memory.size(); i += 4) {
            const u32 depth = static_cast<u32>((i / 4) * 0xFFFFFF / (64 * 64));
            memory[i + 0] = static_cast<u8>(depth >> 16);
            memory[i + 1] = static_cast<u8>(depth >> 8);
            memory[i + 2] = static_cast<u8>(depth);
        }
        backend.Rasterizer().InvalidateRegion(SHADOW_ADDR, 64 * 64 * 4);
        auto quad = FullScreenQuad({1.f, 1.f, 1.f, 1.f});
        for (auto& v : quad) {
            // tc0_w carries the receiver depth (and the projective divisor when perspective).
            const float w = 0.3f + 0.5f * v.tc0.x.ToFloat32();
            v.tc0_w = Pica::f24::FromFloat32(w);
            if (!orthographic) {
                // The vertex position carries w as well, so that tc0 / tc0_w is linear in screen
                // space and samples texel centres: between them the shader's 2x2 PCF (which the
                // software rasterizer does not do) would differ from a nearest lookup.
                v.tc0.x = Pica::f24::FromFloat32(v.tc0.x.ToFloat32() * w);
                v.tc0.y = Pica::f24::FromFloat32(v.tc0.y.ToFloat32() * w);
                for (u32 c = 0; c < 4; ++c) {
                    v.pos[c] = Pica::f24::FromFloat32(v.pos[c].ToFloat32() * w);
                }
            }
        }
        DrawWithDefaultState(env, backend, fb, quad, [&](Pica::RegsInternal& regs) {
            SetupTexture0(regs, SHADOW_ADDR, 64, 64, TexturingRegs::TextureFormat::RGBA8);
            regs.texturing.texture0.type.Assign(TexturingRegs::TextureConfig::Shadow2D);
            regs.texturing.shadow.orthographic.Assign(orthographic);
            regs.texturing.shadow.bias.Assign(0x100);
        });
    };
    CheckFramebufferScenario(fmt::format("{}_{}", CurrentTestName(), orthographic), fb, scenario,
                             {0, 0.02}, nullptr, 77);
}
