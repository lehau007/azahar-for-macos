// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// T5 core: rasterization and per-fragment operations through the software vertex path
// (RasterizerInterface::AddTriangle + DrawTriangles), compared against RasterizerSoftware.
// Agent D.
//
// Tolerances:
// - Flat-colored, pixel-aligned rectangles must match exactly (coverage is unambiguous and no
//   interpolation is involved).
// - Interpolated colors: 2 per 8-bit channel, or one quantization step for 16-bit formats.
// - Primitive edges that do not lie on pixel boundaries: a small fraction of edge pixels may
//   differ (fill-rule / fixed-point differences).
// The VRAM seed gives the color, depth and stencil buffers random initial contents, so every
// test also checks that the Metal backend loads the existing framebuffer before drawing.

#include <array>
#include <cstdlib>
#include <optional>
#include <string>
#include <random>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <catch2/generators/catch_generators_range.hpp>
#include <fmt/format.h>

#include "tests/video_core/metal/harness.h"

using namespace MetalTest;
using Pica::FramebufferRegs;
using Pica::RasterizerRegs;
using ColorFormat = FramebufferRegs::ColorFormat;
using DepthFormat = FramebufferRegs::DepthFormat;
using CompareFunc = FramebufferRegs::CompareFunc;
using StencilAction = FramebufferRegs::StencilAction;
using BlendFactor = FramebufferRegs::BlendFactor;
using BlendEquation = FramebufferRegs::BlendEquation;
using LogicOp = FramebufferRegs::LogicOp;

namespace {

constexpr Tolerance EXACT{0, 0.};
constexpr Tolerance INTERPOLATED{2, 0.};
/// Non-pixel-aligned edges: up to 1.5% of the pixels may differ (one 64-pixel edge row on a
/// 64x64 target is 1.6%, a typical triangle edge touches far fewer than half its pixels).
constexpr Tolerance EDGES{2, 0.015};
/// 0.5 itself must not be used for flat colors compared exactly: 0.5 * 255 = 127.5 and the software
/// rasterizer rounds it up or down depending on float noise in its interpolation.
constexpr float HALF = 128.f / 255.f;

struct Pass {
    std::vector<Pica::OutputVertex> vertices;
    StateTweak tweak;
};

/// Draws the passes in order, each starting from SetupDefaultState.
Scenario Passes(const FramebufferSetup& fb, std::vector<Pass> passes) {
    return [fb, passes = std::move(passes)](EmuEnv& env, Backend& backend) {
        for (const auto& pass : passes) {
            DrawWithDefaultState(env, backend, fb, pass.vertices, pass.tweak);
        }
    };
}

/// Quad over the whole viewport with per-corner colors and depths (z in [-1, 0]).
/// Corner order: (-1,-1), (1,-1), (1,1), (-1,1).
std::vector<Pica::OutputVertex> GradientQuad(const std::array<Common::Vec4f, 4>& colors,
                                             const std::array<float, 4>& z = {-0.5f, -0.5f,
                                                                              -0.5f, -0.5f}) {
    const auto a = MakeVertex(-1.f, -1.f, z[0], colors[0], {0.f, 0.f});
    const auto b = MakeVertex(1.f, -1.f, z[1], colors[1], {1.f, 0.f});
    const auto c = MakeVertex(1.f, 1.f, z[2], colors[2], {1.f, 1.f});
    const auto d = MakeVertex(-1.f, 1.f, z[3], colors[3], {0.f, 1.f});
    return {a, b, c, a, c, d};
}

constexpr Common::Vec4f WHITE{1.f, 1.f, 1.f, 1.f};

const std::array<Common::Vec4f, 4> RAINBOW{{
    {1.f, 0.f, 0.f, 1.f},
    {0.f, 1.f, 0.f, 0.f},
    {0.f, 0.f, 1.f, 1.f},
    {1.f, 1.f, 1.f, 0.5f},
}};

Tolerance ColorTolerance(ColorFormat format, double fraction = 0.) {
    switch (format) {
    case ColorFormat::RGB565:
    case ColorFormat::RGB5A1:
        return {9, fraction};
    case ColorFormat::RGBA4:
        return {17, fraction};
    default:
        return {2, fraction};
    }
}

/// Depth tolerance in LSBs of the depth format. The software rasterizer interpolates depth with
/// barycentric weights that include its fill-rule bias (-1), which moves a sloped D24 value by up
/// to about 31 LSB (measured; 3e-6 of the range) from the exact value a GPU computes.
Tolerance DepthTolerance(DepthFormat format) {
    return format == DepthFormat::D16 ? Tolerance{1, 0.} : Tolerance{48, 0.};
}

const char* Name(ColorFormat format) {
    switch (format) {
    case ColorFormat::RGBA8:
        return "RGBA8";
    case ColorFormat::RGB8:
        return "RGB8";
    case ColorFormat::RGB5A1:
        return "RGB5A1";
    case ColorFormat::RGB565:
        return "RGB565";
    case ColorFormat::RGBA4:
        return "RGBA4";
    }
    return "?";
}

const char* Name(DepthFormat format) {
    switch (format) {
    case DepthFormat::D16:
        return "D16";
    case DepthFormat::D24:
        return "D24";
    case DepthFormat::D24S8:
        return "D24S8";
    }
    return "?";
}

void EnableDepth(Pica::RegsInternal& regs, CompareFunc func, bool write) {
    auto& om = regs.framebuffer.output_merger;
    om.depth_test_enable.Assign(1);
    om.depth_test_func.Assign(func);
    om.depth_write_enable.Assign(write ? 1 : 0);
}

} // Anonymous namespace

// ---------------------------------------------------------------------------------------------
// Basic coverage and formats
// ---------------------------------------------------------------------------------------------

TEST_CASE("Flat rectangle matches exactly", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    const FramebufferSetup fb{};
    CheckFramebufferScenario(CurrentTestName(), fb,
                             Passes(fb, {{PixelRect(fb, 8, 4, 40, 60, {1.f, HALF, 0.f, 1.f})}}),
                             EXACT);
}

TEST_CASE("Interpolated colors in every color format", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    const ColorFormat format = GENERATE(ColorFormat::RGBA8, ColorFormat::RGB8, ColorFormat::RGB5A1,
                                        ColorFormat::RGB565, ColorFormat::RGBA4);
    INFO(Name(format));
    FramebufferSetup fb{};
    fb.color_format = format;
    // RGB5A1: where the interpolated alpha is exactly 0.5 the 1-bit alpha depends on the software
    // rasterizer's rounding noise (a line of pixels, 0.8% here).
    const double fraction = format == ColorFormat::RGB5A1 ? 0.01 : 0.;
    CheckFramebufferScenario(fmt::format("{}_{}", CurrentTestName(), Name(format)), fb,
                             Passes(fb, {{GradientQuad(RAINBOW)}}),
                             ColorTolerance(format, fraction));
}

TEST_CASE("Non-square and screen sized framebuffers", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    const auto [width, height] = GENERATE(std::pair{240u, 400u}, std::pair{240u, 320u},
                                          std::pair{128u, 32u});
    INFO(width << "x" << height);
    FramebufferSetup fb{};
    fb.width = width;
    fb.height = height;
    const std::vector<Pica::OutputVertex> triangle{
        MakeVertex(-0.9f, -0.95f, -0.5f, {1.f, 0.f, 0.f, 1.f}),
        MakeVertex(0.8f, -0.3f, -0.5f, {0.f, 1.f, 0.f, 1.f}),
        MakeVertex(-0.2f, 0.9f, -0.5f, {0.f, 0.f, 1.f, 1.f}),
    };
    CheckFramebufferScenario(fmt::format("{}_{}x{}", CurrentTestName(), width, height), fb,
                             Passes(fb, {{triangle}}), EDGES);
}

TEST_CASE("Arbitrary triangles", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    const FramebufferSetup fb{};
    const std::vector<Pica::OutputVertex> triangles{
        // thin sliver
        MakeVertex(-1.f, -0.9f, -0.1f, {1.f, 1.f, 0.f, 1.f}),
        MakeVertex(1.f, -0.85f, -0.1f, {1.f, 1.f, 0.f, 1.f}),
        MakeVertex(-1.f, -0.8f, -0.1f, {1.f, 1.f, 0.f, 1.f}),
        // partly outside the viewport (no clipping planes: guard band)
        MakeVertex(0.5f, 0.2f, -0.3f, {0.f, 1.f, 1.f, 1.f}),
        MakeVertex(1.6f, 0.4f, -0.3f, {1.f, 0.f, 1.f, 1.f}),
        MakeVertex(0.7f, 1.5f, -0.3f, {1.f, 1.f, 1.f, 1.f}),
        // perspective-correct interpolation (w != 1)
        MakeVertex(-0.9f, 0.f, -0.5f, {1.f, 0.f, 0.f, 1.f}, {0.f, 0.f}, 1.f),
        MakeVertex(0.2f, 0.1f, -0.5f, {0.f, 1.f, 0.f, 1.f}, {0.f, 0.f}, 4.f),
        MakeVertex(-0.5f, 0.9f, -0.5f, {0.f, 0.f, 1.f, 1.f}, {0.f, 0.f}, 0.5f),
    };
    CheckFramebufferScenario(CurrentTestName(), fb, Passes(fb, {{triangles}}), EDGES);
}

// ---------------------------------------------------------------------------------------------
// Viewport, scissor, culling, clipping
// ---------------------------------------------------------------------------------------------

TEST_CASE("Viewport offset and size", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    const FramebufferSetup fb{};
    const auto tweak = [](Pica::RegsInternal& regs) {
        auto& r = regs.rasterizer;
        r.viewport_corner.x.Assign(8);
        r.viewport_corner.y.Assign(16);
        r.viewport_size_x.Assign(ToF24(32.f / 2.f));
        r.viewport_size_y.Assign(ToF24(24.f / 2.f));
        r.viewport_size_x_inv.Assign(std::bit_cast<u32>(2.f / 32.f) >> 1);
        r.viewport_size_y_inv.Assign(std::bit_cast<u32>(2.f / 24.f) >> 1);
    };
    CheckFramebufferScenario(CurrentTestName(), fb,
                             Passes(fb, {{FullScreenQuad({0.f, 1.f, 0.f, 1.f}), tweak}}), EXACT);
}

TEST_CASE("Scissor include and exclude", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    const auto mode = GENERATE(RasterizerRegs::ScissorMode::Include,
                               RasterizerRegs::ScissorMode::Exclude);
    INFO("mode " << static_cast<u32>(mode));
    const FramebufferSetup fb{};
    const auto tweak = [mode](Pica::RegsInternal& regs) {
        auto& scissor = regs.rasterizer.scissor_test;
        scissor.mode.Assign(mode);
        scissor.x1.Assign(10);
        scissor.y1.Assign(5);
        scissor.x2.Assign(49);
        scissor.y2.Assign(30);
    };
    CheckFramebufferScenario(fmt::format("{}_{}", CurrentTestName(), static_cast<u32>(mode)), fb,
                             Passes(fb, {{FullScreenQuad({1.f, 0.f, 1.f, 1.f}), tweak}}), EXACT);
}

TEST_CASE("Face culling", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    const auto cull = GENERATE(RasterizerRegs::CullMode::KeepAll,
                               RasterizerRegs::CullMode::KeepClockWise,
                               RasterizerRegs::CullMode::KeepCounterClockWise);
    INFO("cull " << static_cast<u32>(cull));
    const FramebufferSetup fb{};
    // Left rect counter-clockwise, right rect clockwise.
    auto vertices = PixelRect(fb, 0, 0, 32, 64, {1.f, 0.f, 0.f, 1.f});
    auto right = PixelRect(fb, 32, 0, 64, 64, {0.f, 0.f, 1.f, 1.f});
    for (std::size_t i = 0; i < right.size(); i += 3) {
        std::swap(right[i + 1], right[i + 2]);
    }
    vertices.insert(vertices.end(), right.begin(), right.end());
    const auto tweak = [cull](Pica::RegsInternal& regs) { regs.rasterizer.cull_mode.Assign(cull); };
    CheckFramebufferScenario(fmt::format("{}_{}", CurrentTestName(), static_cast<u32>(cull)), fb,
                             Passes(fb, {{vertices, tweak}}), EXACT);
}

TEST_CASE("User clip plane", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    const FramebufferSetup fb{};
    const auto tweak = [](Pica::RegsInternal& regs) {
        auto& r = regs.rasterizer;
        r.clip_enable.Assign(1);
        // Keep x + 0.5 * y + 0.25 >= 0 (a diagonal cut through the screen).
        r.clip_coef[0].Assign(ToF24(1.f));
        r.clip_coef[1].Assign(ToF24(0.5f));
        r.clip_coef[2].Assign(ToF24(0.f));
        r.clip_coef[3].Assign(ToF24(0.25f));
    };
    CheckFramebufferScenario(CurrentTestName(), fb,
                             Passes(fb, {{GradientQuad(RAINBOW), tweak}}), EDGES);
}

// ---------------------------------------------------------------------------------------------
// Depth
// ---------------------------------------------------------------------------------------------

TEST_CASE("Depth test functions in every depth format", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    const DepthFormat format = GENERATE(DepthFormat::D16, DepthFormat::D24, DepthFormat::D24S8);
    const CompareFunc func =
        GENERATE(CompareFunc::Never, CompareFunc::Always, CompareFunc::Equal, CompareFunc::NotEqual,
                 CompareFunc::LessThan, CompareFunc::LessThanOrEqual, CompareFunc::GreaterThan,
                 CompareFunc::GreaterThanOrEqual);
    INFO(Name(format) << " func " << static_cast<u32>(func));
    FramebufferSetup fb{};
    fb.depth_format = format;

    // Pass 1: flat depth 0.5 everywhere. Pass 2: a depth ramp from 0.1 to 0.9 across x, tested
    // against it. Pixels along the intersection line may resolve differently.
    const auto first = [](Pica::RegsInternal& regs) {
        EnableDepth(regs, CompareFunc::Always, true);
    };
    const auto second = [func](Pica::RegsInternal& regs) { EnableDepth(regs, func, true); };
    const auto ramp = GradientQuad(RAINBOW, {-0.1f, -0.9f, -0.9f, -0.1f});
    const Tolerance depth_tolerance = DepthTolerance(format);
    CheckFramebufferScenario(
        fmt::format("{}_{}_{}", CurrentTestName(), Name(format), static_cast<u32>(func)), fb,
        Passes(fb, {{FullScreenQuad({0.f, 0.f, 0.f, 1.f}, -0.5f), first}, {ramp, second}}),
        {2, 0.04}, &depth_tolerance);
}

TEST_CASE("Depth equal on identical geometry", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    const DepthFormat format = GENERATE(DepthFormat::D16, DepthFormat::D24, DepthFormat::D24S8);
    INFO(Name(format));
    FramebufferSetup fb{};
    fb.depth_format = format;
    // Decals: the same tilted geometry drawn twice must pass an Equal test on every pixel.
    const std::array<float, 4> z{-0.2f, -0.7f, -0.6f, -0.3f};
    const Tolerance depth_tolerance = DepthTolerance(format);
    CheckFramebufferScenario(
        fmt::format("{}_{}", CurrentTestName(), Name(format)), fb,
        Passes(fb, {{GradientQuad(RAINBOW, z),
                     [](Pica::RegsInternal& regs) { EnableDepth(regs, CompareFunc::Always, true); }},
                    {GradientQuad({{WHITE, WHITE, WHITE, WHITE}}, z),
                     [](Pica::RegsInternal& regs) {
                         EnableDepth(regs, CompareFunc::Equal, false);
                     }}}),
        EXACT, &depth_tolerance);
}

TEST_CASE("Depth write disabled leaves the depth buffer untouched", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    const FramebufferSetup fb{};
    const Tolerance depth_tolerance = EXACT;
    CheckFramebufferScenario(CurrentTestName(), fb,
                             Passes(fb, {{GradientQuad(RAINBOW, {-0.1f, -0.9f, -0.9f, -0.1f}),
                                          [](Pica::RegsInternal& regs) {
                                              EnableDepth(regs, CompareFunc::Always, false);
                                          }}}),
                             INTERPOLATED, &depth_tolerance);
}

TEST_CASE("W-buffering", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    const DepthFormat format = GENERATE(DepthFormat::D16, DepthFormat::D24S8);
    INFO(Name(format));
    FramebufferSetup fb{};
    fb.depth_format = format;
    const std::vector<Pica::OutputVertex> triangles{
        MakeVertex(-1.f, -1.f, -0.5f, {1.f, 0.f, 0.f, 1.f}, {0.f, 0.f}, 0.25f),
        MakeVertex(1.f, -1.f, -0.5f, {0.f, 1.f, 0.f, 1.f}, {0.f, 0.f}, 0.9f),
        MakeVertex(1.f, 1.f, -0.5f, {0.f, 0.f, 1.f, 1.f}, {0.f, 0.f}, 0.5f),
        MakeVertex(-1.f, -1.f, -0.5f, {1.f, 0.f, 0.f, 1.f}, {0.f, 0.f}, 0.25f),
        MakeVertex(1.f, 1.f, -0.5f, {0.f, 0.f, 1.f, 1.f}, {0.f, 0.f}, 0.5f),
        MakeVertex(-1.f, 1.f, -0.5f, {1.f, 1.f, 1.f, 1.f}, {0.f, 0.f}, 0.75f),
    };
    const auto tweak = [](Pica::RegsInternal& regs) {
        regs.rasterizer.depthmap_enable.Assign(RasterizerRegs::DepthBuffering::WBuffering);
        // W-buffer: depth = z * range + w * near = 0.5 * w + 0.1 * w here (z = -0.5 * w).
        regs.rasterizer.viewport_depth_range.Assign(ToF24(-1.f));
        regs.rasterizer.viewport_depth_near_plane.Assign(ToF24(0.1f));
        EnableDepth(regs, CompareFunc::Always, true);
    };
    const Tolerance depth_tolerance = DepthTolerance(format);
    CheckFramebufferScenario(fmt::format("{}_{}", CurrentTestName(), Name(format)), fb,
                             Passes(fb, {{triangles, tweak}}), EDGES, &depth_tolerance);
}

TEST_CASE("Depth range and near plane", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    const FramebufferSetup fb{};
    const auto tweak = [](Pica::RegsInternal& regs) {
        regs.rasterizer.viewport_depth_range.Assign(ToF24(-0.5f));
        regs.rasterizer.viewport_depth_near_plane.Assign(ToF24(0.25f));
        EnableDepth(regs, CompareFunc::Always, true);
    };
    const Tolerance depth_tolerance = DepthTolerance(DepthFormat::D24S8);
    CheckFramebufferScenario(
        CurrentTestName(), fb,
        Passes(fb, {{GradientQuad(RAINBOW, {-0.f, -1.f, -0.5f, -0.25f}), tweak}}), INTERPOLATED,
        &depth_tolerance);
}

// ---------------------------------------------------------------------------------------------
// Vertically flipped framebuffer
// ---------------------------------------------------------------------------------------------

TEST_CASE("Vertically flipped framebuffer", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    // With flip = 0 the hardware backends mirror the image, the scissor box and keep the same
    // triangles when culling. The software rasterizer ignores the bit, so it renders the mirrored
    // scene explicitly: negated y, mirrored scissor box and the opposite cull direction.
    using CullMode = RasterizerRegs::CullMode;
    const CullMode cull =
        GENERATE(CullMode::KeepAll, CullMode::KeepClockWise, CullMode::KeepCounterClockWise);
    const bool scissor = GENERATE(false, true);
    INFO("cull " << static_cast<u32>(cull) << " scissor " << scissor);
    const FramebufferSetup fb{};
    auto vertices = PixelRect(fb, 4, 6, 28, 18, {1.f, 0.f, 0.f, 1.f});
    auto reversed = PixelRect(fb, 36, 30, 60, 56, {0.f, 1.f, 0.f, 1.f});
    for (std::size_t i = 0; i + 2 < reversed.size(); i += 3) {
        std::swap(reversed[i + 1], reversed[i + 2]);
    }
    vertices.insert(vertices.end(), reversed.begin(), reversed.end());

    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        const bool hardware = backend.IsMetal();
        auto drawn = vertices;
        if (!hardware) {
            for (auto& v : drawn) {
                v.pos.y = Pica::f24::FromFloat32(-v.pos.y.ToFloat32());
            }
        }
        DrawWithDefaultState(env, backend, fb, drawn, [&](Pica::RegsInternal& regs) {
            regs.framebuffer.framebuffer.flip.Assign(hardware ? 0 : 1);
            CullMode mode = cull;
            if (!hardware && cull != CullMode::KeepAll) {
                mode = cull == CullMode::KeepClockWise ? CullMode::KeepCounterClockWise
                                                       : CullMode::KeepClockWise;
            }
            regs.rasterizer.cull_mode.Assign(mode);
            if (scissor) {
                constexpr u32 y1 = 8;
                constexpr u32 y2 = 39;
                regs.rasterizer.scissor_test.mode.Assign(RasterizerRegs::ScissorMode::Include);
                regs.rasterizer.scissor_test.x1.Assign(10);
                regs.rasterizer.scissor_test.x2.Assign(50);
                regs.rasterizer.scissor_test.y1.Assign(hardware ? y1 : fb.height - 1 - y2);
                regs.rasterizer.scissor_test.y2.Assign(hardware ? y2 : fb.height - 1 - y1);
            }
        });
    };
    CheckFramebufferScenario(
        fmt::format("{}_{}_{}", CurrentTestName(), static_cast<u32>(cull), scissor), fb, scenario,
        EXACT);
}

// ---------------------------------------------------------------------------------------------
// Stencil
// ---------------------------------------------------------------------------------------------

TEST_CASE("Stencil actions", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    const StencilAction action =
        GENERATE(StencilAction::Keep, StencilAction::Zero, StencilAction::Replace,
                 StencilAction::Increment, StencilAction::Decrement, StencilAction::Invert,
                 StencilAction::IncrementWrap, StencilAction::DecrementWrap);
    INFO("action " << static_cast<u32>(action));
    const FramebufferSetup fb{};
    // The seeded depth/stencil buffer has random stencil values (including 0 and 255), so
    // saturation and wrapping are exercised. Left half: depth pass, right half: depth fail.
    const auto tweak = [action](Pica::RegsInternal& regs) {
        auto& st = regs.framebuffer.output_merger.stencil_test;
        st.enable.Assign(1);
        st.func.Assign(CompareFunc::Always);
        st.reference_value.Assign(0x5A);
        st.input_mask.Assign(0xFF);
        st.write_mask.Assign(0xFF);
        st.action_stencil_fail.Assign(StencilAction::Keep);
        st.action_depth_fail.Assign(action);
        st.action_depth_pass.Assign(action);
        EnableDepth(regs, CompareFunc::Always, false);
    };
    const auto tweak_fail = [tweak](Pica::RegsInternal& regs) {
        tweak(regs);
        EnableDepth(regs, CompareFunc::Never, false);
    };
    const Tolerance depth_tolerance = EXACT;
    CheckFramebufferScenario(
        fmt::format("{}_{}", CurrentTestName(), static_cast<u32>(action)), fb,
        Passes(fb, {{PixelRect(fb, 0, 0, 32, 64, {1.f, 0.f, 0.f, 1.f}), tweak},
                    {PixelRect(fb, 32, 0, 64, 64, {0.f, 1.f, 0.f, 1.f}), tweak_fail}}),
        EXACT, &depth_tolerance);
}

TEST_CASE("Stencil test functions with masks", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    const CompareFunc func =
        GENERATE(CompareFunc::Never, CompareFunc::Always, CompareFunc::Equal, CompareFunc::NotEqual,
                 CompareFunc::LessThan, CompareFunc::LessThanOrEqual, CompareFunc::GreaterThan,
                 CompareFunc::GreaterThanOrEqual);
    INFO("func " << static_cast<u32>(func));
    const FramebufferSetup fb{};
    const auto tweak = [func](Pica::RegsInternal& regs) {
        auto& st = regs.framebuffer.output_merger.stencil_test;
        st.enable.Assign(1);
        st.func.Assign(func);
        st.reference_value.Assign(0x80);
        st.input_mask.Assign(0xF0);
        st.write_mask.Assign(0x3C);
        st.action_stencil_fail.Assign(StencilAction::Invert);
        st.action_depth_fail.Assign(StencilAction::Keep);
        st.action_depth_pass.Assign(StencilAction::IncrementWrap);
        EnableDepth(regs, CompareFunc::Always, true);
    };
    const Tolerance depth_tolerance = DepthTolerance(DepthFormat::D24S8);
    CheckFramebufferScenario(fmt::format("{}_{}", CurrentTestName(), static_cast<u32>(func)), fb,
                             Passes(fb, {{FullScreenQuad({0.f, 0.f, 1.f, 1.f}, -0.25f), tweak}}),
                             EXACT, &depth_tolerance);
}

TEST_CASE("Stencil masking then drawing through the mask", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    const FramebufferSetup fb{};
    const auto write_mask = [](Pica::RegsInternal& regs) {
        auto& st = regs.framebuffer.output_merger.stencil_test;
        st.enable.Assign(1);
        st.func.Assign(CompareFunc::Always);
        st.reference_value.Assign(1);
        st.input_mask.Assign(0xFF);
        st.write_mask.Assign(0xFF);
        st.action_depth_pass.Assign(StencilAction::Replace);
        st.action_depth_fail.Assign(StencilAction::Replace);
        st.action_stencil_fail.Assign(StencilAction::Replace);
        auto& om = regs.framebuffer.output_merger;
        om.red_enable.Assign(0);
        om.green_enable.Assign(0);
        om.blue_enable.Assign(0);
        om.alpha_enable.Assign(0);
    };
    const auto clear_all = [](Pica::RegsInternal& regs) {
        auto& st = regs.framebuffer.output_merger.stencil_test;
        st.enable.Assign(1);
        st.func.Assign(CompareFunc::Always);
        st.write_mask.Assign(0xFF);
        st.action_depth_pass.Assign(StencilAction::Zero);
        st.action_depth_fail.Assign(StencilAction::Zero);
        st.action_stencil_fail.Assign(StencilAction::Zero);
        auto& om = regs.framebuffer.output_merger;
        om.red_enable.Assign(0);
        om.green_enable.Assign(0);
        om.blue_enable.Assign(0);
        om.alpha_enable.Assign(0);
    };
    const auto test = [](Pica::RegsInternal& regs) {
        auto& st = regs.framebuffer.output_merger.stencil_test;
        st.enable.Assign(1);
        st.func.Assign(CompareFunc::Equal);
        st.reference_value.Assign(1);
        st.input_mask.Assign(0xFF);
        st.write_mask.Assign(0x00);
    };
    const std::vector<Pica::OutputVertex> mask{
        MakeVertex(-0.8f, -0.8f, -0.5f, {1.f, 1.f, 1.f, 1.f}),
        MakeVertex(0.9f, -0.2f, -0.5f, {1.f, 1.f, 1.f, 1.f}),
        MakeVertex(-0.1f, 0.85f, -0.5f, {1.f, 1.f, 1.f, 1.f}),
    };
    const Tolerance depth_tolerance{0, 0.015};
    CheckFramebufferScenario(CurrentTestName(), fb,
                             Passes(fb, {{FullScreenQuad({0.f, 0.f, 0.f, 0.f}), clear_all},
                                         {mask, write_mask},
                                         {GradientQuad(RAINBOW), test}}),
                             EDGES, &depth_tolerance);
}

// ---------------------------------------------------------------------------------------------
// Alpha test, blending, logic ops, write masks
// ---------------------------------------------------------------------------------------------

TEST_CASE("Alpha test", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    const CompareFunc func =
        GENERATE(CompareFunc::Never, CompareFunc::Always, CompareFunc::Equal, CompareFunc::NotEqual,
                 CompareFunc::LessThan, CompareFunc::LessThanOrEqual, CompareFunc::GreaterThan,
                 CompareFunc::GreaterThanOrEqual);
    INFO("func " << static_cast<u32>(func));
    const FramebufferSetup fb{};
    const auto tweak = [func](Pica::RegsInternal& regs) {
        auto& at = regs.framebuffer.output_merger.alpha_test;
        at.enable.Assign(1);
        at.func.Assign(func);
        at.ref.Assign(0x80);
    };
    // Flat alpha bands (exact) plus one gradient (alpha boundary may move by a pixel).
    std::vector<Pica::OutputVertex> vertices;
    const std::array<float, 4> alphas{0.25f, 128.f / 255.f, 0.75f, 1.f};
    for (u32 i = 0; i < 4; ++i) {
        const auto band = PixelRect(fb, 0, i * 8, 64, i * 8 + 8, {1.f, HALF, 0.f, alphas[i]});
        vertices.insert(vertices.end(), band.begin(), band.end());
    }
    // Upper half: alpha ramps from 0 to 1 across x.
    auto upper = PixelRect(fb, 0, 32, 64, 64, {0.f, 1.f, 0.f, 0.f});
    for (auto& v : upper) {
        const float x = v.pos.x.ToFloat32();
        v.color.w = Pica::f24::FromFloat32((x + 1.f) * 0.5f);
    }
    vertices.insert(vertices.end(), upper.begin(), upper.end());
    CheckFramebufferScenario(fmt::format("{}_{}", CurrentTestName(), static_cast<u32>(func)), fb,
                             Passes(fb, {{vertices, tweak}}), {2, 0.02});
}

TEST_CASE("Blend equations and factors", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    struct BlendCase {
        BlendEquation eq_rgb, eq_a;
        BlendFactor src_rgb, dst_rgb, src_a, dst_a;
    };
    const BlendCase blend = GENERATE(
        BlendCase{BlendEquation::Add, BlendEquation::Add, BlendFactor::SourceAlpha,
                  BlendFactor::OneMinusSourceAlpha, BlendFactor::One, BlendFactor::Zero},
        BlendCase{BlendEquation::Add, BlendEquation::Add, BlendFactor::One, BlendFactor::One,
                  BlendFactor::One, BlendFactor::One},
        BlendCase{BlendEquation::Subtract, BlendEquation::Add, BlendFactor::DestColor,
                  BlendFactor::SourceColor, BlendFactor::DestAlpha, BlendFactor::Zero},
        BlendCase{BlendEquation::ReverseSubtract, BlendEquation::Subtract, BlendFactor::One,
                  BlendFactor::OneMinusDestColor, BlendFactor::OneMinusDestAlpha,
                  BlendFactor::SourceAlpha},
        BlendCase{BlendEquation::Min, BlendEquation::Max, BlendFactor::One, BlendFactor::One,
                  BlendFactor::One, BlendFactor::One},
        BlendCase{BlendEquation::Max, BlendEquation::Min, BlendFactor::SourceAlpha,
                  BlendFactor::Zero, BlendFactor::Zero, BlendFactor::DestAlpha},
        BlendCase{BlendEquation::Add, BlendEquation::Add, BlendFactor::ConstantColor,
                  BlendFactor::OneMinusConstantColor, BlendFactor::ConstantAlpha,
                  BlendFactor::OneMinusConstantAlpha},
        BlendCase{BlendEquation::Add, BlendEquation::Add, BlendFactor::SourceAlphaSaturate,
                  BlendFactor::OneMinusSourceColor, BlendFactor::SourceAlphaSaturate,
                  BlendFactor::OneMinusDestAlpha});
    const ColorFormat format = GENERATE(ColorFormat::RGBA8, ColorFormat::RGB565);
    const std::string name =
        fmt::format("{}_{}{}_{}{}{}{}_{}", CurrentTestName(), static_cast<u32>(blend.eq_rgb),
                    static_cast<u32>(blend.eq_a), static_cast<u32>(blend.src_rgb),
                    static_cast<u32>(blend.dst_rgb), static_cast<u32>(blend.src_a),
                    static_cast<u32>(blend.dst_a), Name(format));
    INFO(name);
    FramebufferSetup fb{};
    fb.color_format = format;
    const auto tweak = [blend](Pica::RegsInternal& regs) {
        auto& om = regs.framebuffer.output_merger;
        om.alphablend_enable.Assign(1);
        om.alpha_blending.blend_equation_rgb.Assign(blend.eq_rgb);
        om.alpha_blending.blend_equation_a.Assign(blend.eq_a);
        om.alpha_blending.factor_source_rgb.Assign(blend.src_rgb);
        om.alpha_blending.factor_dest_rgb.Assign(blend.dst_rgb);
        om.alpha_blending.factor_source_a.Assign(blend.src_a);
        om.alpha_blending.factor_dest_a.Assign(blend.dst_a);
        om.blend_const.r.Assign(0x40);
        om.blend_const.g.Assign(0x80);
        om.blend_const.b.Assign(0xC0);
        om.blend_const.a.Assign(0x60);
    };
    // Destination: random seeded VRAM.
    CheckFramebufferScenario(name, fb, Passes(fb, {{GradientQuad(RAINBOW), tweak}}),
                             ColorTolerance(format));
}

TEST_CASE("Blending of flat colors is exact", "[metal][t5][t5core][t5blend]") {
    REQUIRE_METAL_DEVICE();
    // The PICA output merger blends 8-bit integers: (src * sf op dst * df) / 255, truncated and
    // clamped, then truncated to the color format. With a flat source color and no interpolation
    // the result is fully determined, so it must match the software rasterizer exactly.
    // 64 random blend configurations per batch, one 8x8 tile each, over random destination bits.
    const ColorFormat format = GENERATE(ColorFormat::RGBA8, ColorFormat::RGB8, ColorFormat::RGB565,
                                        ColorFormat::RGB5A1, ColorFormat::RGBA4);
    const u32 batch = GENERATE(range(0u, 4u));
    INFO(Name(format) << " batch " << batch);
    FramebufferSetup fb{};
    fb.color_format = format;
    std::mt19937 rng{0xB1E0 + batch * 16 + static_cast<u32>(format)};
    struct Tile {
        u32 eq_rgb, eq_a, src_rgb, dst_rgb, src_a, dst_a, blend_const;
        Common::Vec4f color;
    };
    std::vector<Tile> tiles;
    for (u32 i = 0; i < 64; ++i) {
        tiles.push_back({
            .eq_rgb = static_cast<u32>(rng() % 5),
            .eq_a = static_cast<u32>(rng() % 5),
            .src_rgb = static_cast<u32>(rng() % 15),
            .dst_rgb = static_cast<u32>(rng() % 15),
            .src_a = static_cast<u32>(rng() % 15),
            .dst_a = static_cast<u32>(rng() % 15),
            .blend_const = static_cast<u32>(rng()),
            .color = {(rng() % 256) / 255.f, (rng() % 256) / 255.f, (rng() % 256) / 255.f,
                      (rng() % 256) / 255.f},
        });
    }
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        for (u32 i = 0; i < 64; ++i) {
            const Tile& t = tiles[i];
            const u32 x = (i % 8) * 8;
            const u32 y = (i / 8) * 8;
            DrawWithDefaultState(
                env, backend, fb, PixelRect(fb, x, y, x + 8, y + 8, t.color),
                [&t](Pica::RegsInternal& regs) {
                    auto& om = regs.framebuffer.output_merger;
                    om.alphablend_enable.Assign(1);
                    om.alpha_blending.blend_equation_rgb.Assign(
                        static_cast<BlendEquation>(t.eq_rgb));
                    om.alpha_blending.blend_equation_a.Assign(static_cast<BlendEquation>(t.eq_a));
                    om.alpha_blending.factor_source_rgb.Assign(static_cast<BlendFactor>(t.src_rgb));
                    om.alpha_blending.factor_dest_rgb.Assign(static_cast<BlendFactor>(t.dst_rgb));
                    om.alpha_blending.factor_source_a.Assign(static_cast<BlendFactor>(t.src_a));
                    om.alpha_blending.factor_dest_a.Assign(static_cast<BlendFactor>(t.dst_a));
                    om.blend_const.raw = t.blend_const;
                });
        }
    };
    CheckFramebufferScenario(fmt::format("{}_{}_{}", CurrentTestName(), Name(format), batch), fb,
                             scenario, EXACT);
}

namespace {

/// Makes the Metal texture runtime use its fallback for GPUs without packed 16-bit formats
/// (RGBA8 storage for RGB565 / RGB5A1 / RGBA4, as on Intel and AMD Macs) for the backends
/// created during its lifetime. Read once per TextureRuntime.
class ScopedNoPacked16 {
public:
    explicit ScopedNoPacked16(bool enable) {
        if (const char* previous = std::getenv(VARIABLE)) {
            saved = previous;
        }
        if (enable) {
            setenv(VARIABLE, "1", 1);
        } else {
            unsetenv(VARIABLE);
        }
    }
    ~ScopedNoPacked16() {
        if (saved) {
            setenv(VARIABLE, saved->c_str(), 1);
        } else {
            unsetenv(VARIABLE);
        }
    }
    ScopedNoPacked16(const ScopedNoPacked16&) = delete;
    ScopedNoPacked16& operator=(const ScopedNoPacked16&) = delete;

private:
    static constexpr const char* VARIABLE = "AZAHAR_MTL_TEST_NO_PACKED16";
    std::optional<std::string> saved;
};

} // Anonymous namespace

TEST_CASE("Blending reads the destination alpha of 16-bit formats", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    // The first pass writes a translucent color without blending: RGB565 has no alpha bits, so
    // the PICA reads the destination alpha back as 255 in the second pass. Without packed 16-bit
    // formats the Metal texture is RGBA8 and keeps the written alpha, which must be ignored.
    const ColorFormat format = GENERATE(ColorFormat::RGB565, ColorFormat::RGB5A1,
                                        ColorFormat::RGBA4);
    const bool fallback = GENERATE(false, true);
    const std::string name = fmt::format("{}_{}_{}", CurrentTestName(), Name(format),
                                         fallback ? "rgba8_fallback" : "native");
    INFO(name);
    const ScopedNoPacked16 no_packed16{fallback};
    FramebufferSetup fb{};
    fb.color_format = format;
    const auto first = [](Pica::RegsInternal&) {};
    const auto second = [](Pica::RegsInternal& regs) {
        auto& om = regs.framebuffer.output_merger;
        om.alphablend_enable.Assign(1);
        om.alpha_blending.blend_equation_rgb.Assign(BlendEquation::Add);
        om.alpha_blending.blend_equation_a.Assign(BlendEquation::Add);
        om.alpha_blending.factor_source_rgb.Assign(BlendFactor::DestAlpha);
        om.alpha_blending.factor_dest_rgb.Assign(BlendFactor::OneMinusDestAlpha);
        om.alpha_blending.factor_source_a.Assign(BlendFactor::One);
        om.alpha_blending.factor_dest_a.Assign(BlendFactor::Zero);
    };
    const Common::Vec4f translucent{40.f / 255.f, 200.f / 255.f, 120.f / 255.f, 64.f / 255.f};
    const Common::Vec4f opaque{230.f / 255.f, 20.f / 255.f, 160.f / 255.f, 1.f};
    CheckFramebufferScenario(name, fb,
                             Passes(fb, {{FullScreenQuad(translucent), first},
                                         {FullScreenQuad(opaque), second}}),
                             EXACT);
}

TEST_CASE("Logic ops", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    const LogicOp op = GENERATE(
        LogicOp::Clear, LogicOp::And, LogicOp::AndReverse, LogicOp::Copy, LogicOp::Set,
        LogicOp::CopyInverted, LogicOp::NoOp, LogicOp::Invert, LogicOp::Nand, LogicOp::Or,
        LogicOp::Nor, LogicOp::Xor, LogicOp::Equiv, LogicOp::AndInverted, LogicOp::OrReverse,
        LogicOp::OrInverted);
    const ColorFormat format = GENERATE(ColorFormat::RGBA8, ColorFormat::RGB565);
    INFO("op " << static_cast<u32>(op) << " " << Name(format));
    FramebufferSetup fb{};
    fb.color_format = format;
    const auto tweak = [op](Pica::RegsInternal& regs) {
        regs.framebuffer.output_merger.alphablend_enable.Assign(0);
        regs.framebuffer.output_merger.logic_op.Assign(op);
    };
    // Flat source colors over random destination bits: bitwise results must be exact.
    std::vector<Pica::OutputVertex> vertices = PixelRect(fb, 0, 0, 32, 64, {0.8f, 0.2f, 0.6f, 0.4f});
    const auto right = PixelRect(fb, 32, 0, 64, 64, {0.0f, 1.0f, 0.333f, 1.0f});
    vertices.insert(vertices.end(), right.begin(), right.end());
    CheckFramebufferScenario(
        fmt::format("{}_{}_{}", CurrentTestName(), static_cast<u32>(op), Name(format)), fb,
        Passes(fb, {{vertices, tweak}}), EXACT);
}

TEST_CASE("Color write masks", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    const u32 mask = GENERATE(0x0u, 0x1u, 0x2u, 0x4u, 0x8u, 0x5u, 0xAu, 0x7u, 0xEu);
    const ColorFormat format = GENERATE(ColorFormat::RGBA8, ColorFormat::RGBA4);
    INFO("mask " << mask << " " << Name(format));
    FramebufferSetup fb{};
    fb.color_format = format;
    const auto tweak = [mask](Pica::RegsInternal& regs) {
        auto& om = regs.framebuffer.output_merger;
        om.red_enable.Assign(mask & 1);
        om.green_enable.Assign((mask >> 1) & 1);
        om.blue_enable.Assign((mask >> 2) & 1);
        om.alpha_enable.Assign((mask >> 3) & 1);
    };
    CheckFramebufferScenario(fmt::format("{}_{}_{}", CurrentTestName(), mask, Name(format)), fb,
                             Passes(fb, {{PixelRect(fb, 4, 4, 60, 60, {0.25f, HALF, 0.75f, 1.f}),
                                          tweak}}),
                             EXACT);
}

TEST_CASE("Framebuffer write permission registers", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    const u32 color_allow = GENERATE(0x0u, 0xFu);
    const u32 depth_allow = GENERATE(0x0u, 0x1u, 0x2u, 0x3u);
    INFO("color " << color_allow << " depth/stencil " << depth_allow);
    const FramebufferSetup fb{};
    const auto tweak = [=](Pica::RegsInternal& regs) {
        regs.framebuffer.framebuffer.allow_color_write.Assign(color_allow);
        regs.framebuffer.framebuffer.allow_depth_stencil_write.Assign(depth_allow);
        EnableDepth(regs, CompareFunc::Always, true);
        auto& st = regs.framebuffer.output_merger.stencil_test;
        st.enable.Assign(1);
        st.func.Assign(CompareFunc::Always);
        st.reference_value.Assign(0x33);
        st.write_mask.Assign(0xFF);
        st.action_depth_pass.Assign(StencilAction::Replace);
    };
    const Tolerance depth_tolerance = DepthTolerance(DepthFormat::D24S8);
    CheckFramebufferScenario(
        fmt::format("{}_{}_{}", CurrentTestName(), color_allow, depth_allow), fb,
        Passes(fb, {{PixelRect(fb, 0, 0, 64, 40, {1.f, 1.f, 0.f, 1.f}, -0.75f), tweak}}), EXACT,
        &depth_tolerance);
}

// ---------------------------------------------------------------------------------------------
// Several draws, state changes and resolution scaling
// ---------------------------------------------------------------------------------------------

TEST_CASE("Many draws with state changes in one frame", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    const FramebufferSetup fb{};
    std::vector<Pass> passes;
    passes.push_back({FullScreenQuad({0.1f, 0.1f, 0.1f, 1.f}, -0.9f),
                      [](Pica::RegsInternal& regs) {
                          EnableDepth(regs, CompareFunc::Always, true);
                      }});
    for (u32 i = 0; i < 24; ++i) {
        const u32 x = (i * 7) % 48;
        const u32 y = (i * 13) % 48;
        const float z = -0.05f - 0.035f * static_cast<float>(i % 20);
        const Common::Vec4f color{(i % 3) / 2.f, (i % 5) / 4.f, (i % 7) / 6.f, 0.5f};
        passes.push_back({PixelRect(fb, x, y, x + 16, y + 16, color, z),
                          [i](Pica::RegsInternal& regs) {
                              EnableDepth(regs, i % 2 ? CompareFunc::LessThan
                                                      : CompareFunc::GreaterThan,
                                          i % 3 != 0);
                              auto& om = regs.framebuffer.output_merger;
                              if (i % 4 == 1) {
                                  om.alphablend_enable.Assign(1);
                                  om.alpha_blending.factor_source_rgb.Assign(
                                      BlendFactor::SourceAlpha);
                                  om.alpha_blending.factor_dest_rgb.Assign(
                                      BlendFactor::OneMinusSourceAlpha);
                              } else if (i % 4 == 3) {
                                  om.logic_op.Assign(LogicOp::Xor);
                              }
                              if (i % 5 == 2) {
                                  regs.rasterizer.scissor_test.mode.Assign(
                                      RasterizerRegs::ScissorMode::Include);
                                  regs.rasterizer.scissor_test.x1.Assign(8);
                                  regs.rasterizer.scissor_test.y1.Assign(8);
                                  regs.rasterizer.scissor_test.x2.Assign(55);
                                  regs.rasterizer.scissor_test.y2.Assign(55);
                              }
                          }});
    }
    const Tolerance depth_tolerance = DepthTolerance(DepthFormat::D24S8);
    CheckFramebufferScenario(CurrentTestName(), fb, Passes(fb, std::move(passes)), {2, 0.},
                             &depth_tolerance);
}

TEST_CASE("Switching render targets between draws", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    FramebufferSetup a{};
    FramebufferSetup b{};
    b.color_addr = 0x18200000;
    b.depth_addr = 0x18280000;
    b.color_format = ColorFormat::RGB565;
    b.depth_format = DepthFormat::D16;
    const std::array<Region, 4> regions{{{a.color_addr, a.ColorSize()},
                                         {a.depth_addr, a.DepthSize()},
                                         {b.color_addr, b.ColorSize()},
                                         {b.depth_addr, b.DepthSize()}}};
    const auto depth_on = [](Pica::RegsInternal& regs) {
        EnableDepth(regs, CompareFunc::LessThanOrEqual, true);
    };
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        DrawWithDefaultState(env, backend, a, PixelRect(a, 0, 0, 40, 40, {1.f, 0.f, 0.f, 1.f}),
                             depth_on);
        DrawWithDefaultState(env, backend, b, PixelRect(b, 8, 8, 64, 64, {0.f, 1.f, 0.f, 1.f}),
                             depth_on);
        DrawWithDefaultState(env, backend, a,
                             PixelRect(a, 20, 20, 64, 64, {0.f, 0.f, 1.f, 1.f}, -0.25f), depth_on);
        DrawWithDefaultState(env, backend, b,
                             PixelRect(b, 0, 0, 30, 30, {1.f, 1.f, 1.f, 1.f}, -0.75f), depth_on);
    };
    const auto result = RunBoth(scenario, regions, 9);
    CHECK_BYTES_EQUAL(result.software, result.metal);
    if (result.software != result.metal) {
        DumpImages(CurrentTestName() + "_a",
                   DecodeColorBuffer(result.software[0], a.width, a.height,
                                     ToPixelFormat(a.color_format)),
                   DecodeColorBuffer(result.metal[0], a.width, a.height,
                                     ToPixelFormat(a.color_format)));
        DumpImages(CurrentTestName() + "_b",
                   DecodeColorBuffer(result.software[2], b.width, b.height,
                                     ToPixelFormat(b.color_format)),
                   DecodeColorBuffer(result.metal[2], b.width, b.height,
                                     ToPixelFormat(b.color_format)));
    }
}

TEST_CASE("Upscaled rendering downsamples to the same result", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    const u32 factor = GENERATE(2u, 3u);
    INFO("factor " << factor);
    const FramebufferSetup fb{};
    const std::array<Region, 2> regions{{{fb.color_addr, fb.ColorSize()},
                                         {fb.depth_addr, fb.DepthSize()}}};
    // Pixel-aligned flat rectangles with flat depth: every host sample inside a PICA pixel has
    // the same value, so downsampling (nearest) must reproduce the 1x result exactly.
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        const auto depth_on = [](Pica::RegsInternal& regs) {
            EnableDepth(regs, CompareFunc::LessThan, true);
        };
        DrawWithDefaultState(env, backend, fb,
                             PixelRect(fb, 0, 0, 64, 64, {0.2f, 0.2f, 0.2f, 1.f}, -0.99f),
                             [](Pica::RegsInternal& regs) {
                                 EnableDepth(regs, CompareFunc::Always, true);
                             });
        DrawWithDefaultState(env, backend, fb,
                             PixelRect(fb, 5, 7, 45, 33, {1.f, 0.f, 0.f, 1.f}, -0.5f), depth_on);
        DrawWithDefaultState(env, backend, fb,
                             PixelRect(fb, 20, 1, 63, 50, {0.f, 0.f, 1.f, 1.f}, -0.25f), depth_on);
    };
    const auto result = RunBoth(scenario, regions, 11, factor);
    const Image expected =
        DecodeColorBuffer(result.software[0], fb.width, fb.height, VideoCore::PixelFormat::RGBA8);
    const Image actual =
        DecodeColorBuffer(result.metal[0], fb.width, fb.height, VideoCore::PixelFormat::RGBA8);
    const auto color = CompareImages(expected, actual, 0);
    INFO("color: " << color.Describe());
    CHECK(color.Passed(EXACT));
    if (!color.Passed(EXACT)) {
        DumpImages(fmt::format("{}_{}", CurrentTestName(), factor), expected, actual);
    }
    const auto depth = CompareDepthBuffers(result.software[1], result.metal[1], fb.width,
                                           fb.height, VideoCore::PixelFormat::D24S8,
                                           DepthTolerance(DepthFormat::D24S8).max_channel_delta);
    INFO("depth: " << depth.Describe());
    CHECK(depth.Passed(DepthTolerance(DepthFormat::D24S8)));
}

TEST_CASE("Rendering after a CPU write to the framebuffer", "[metal][t5][t5core]") {
    REQUIRE_METAL_DEVICE();
    const FramebufferSetup fb{};
    const std::array<Region, 1> regions{{{fb.color_addr, fb.ColorSize()}}};
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        DrawWithDefaultState(env, backend, fb, PixelRect(fb, 0, 0, 64, 64, {1.f, 0.f, 0.f, 1.f}));
        // The CPU (game code) writes into the middle of the framebuffer between draws.
        backend.Rasterizer().FlushRegion(fb.color_addr, fb.ColorSize());
        auto memory = env.Phys(fb.color_addr, fb.ColorSize());
        const u32 offset = fb.ColorSize() / 4;
        for (u32 i = 0; i < fb.ColorSize() / 2; ++i) {
            memory[offset + i] = static_cast<u8>(i * 31 + 7);
        }
        backend.Rasterizer().InvalidateRegion(fb.color_addr + offset, fb.ColorSize() / 2);
        DrawWithDefaultState(env, backend, fb,
                             PixelRect(fb, 16, 16, 48, 48, {0.f, 1.f, 0.f, 1.f}));
    };
    const auto result = RunBoth(scenario, regions, 12);
    CHECK_BYTES_EQUAL(result.software, result.metal);
    if (result.software != result.metal) {
        DumpImages(CurrentTestName(),
                   DecodeColorBuffer(result.software[0], fb.width, fb.height,
                                     VideoCore::PixelFormat::RGBA8),
                   DecodeColorBuffer(result.metal[0], fb.width, fb.height,
                                     VideoCore::PixelFormat::RGBA8));
    }
}
