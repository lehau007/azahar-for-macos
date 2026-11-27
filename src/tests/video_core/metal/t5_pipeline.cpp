// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// T5 pipeline: full PICA draws (vertex arrays in FCRAM -> vertex shader -> primitive assembly)
// through PicaCore::DrawArrays. The software backend runs the shader interpreter; the Metal
// backend must accept the draw in AccelerateDrawBatch (hardware vertex shader). Agent D.

#include <cmath>
#include <numbers>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <fmt/format.h>

#include "tests/video_core/metal/harness.h"
#include "video_core/renderer_metal/mtl_rasterizer.h"

using namespace MetalTest;
using Pica::FramebufferRegs;
using Topology = Pica::PipelineRegs::TriangleTopology;

namespace {

constexpr Tolerance EDGES{2, 0.015};

struct PipelineDraw {
    VertexShaderBinary shader;
    VertexArrayDraw draw;
    std::vector<Common::Vec4f> uniforms; ///< c0... (MatrixVertexShader: rows of the matrix)
    StateTweak tweak;
};

/// Draws through PicaCore. On Metal, every draw must have been accelerated.
Scenario PipelineScenario(const FramebufferSetup& fb, std::vector<PipelineDraw> draws) {
    return [fb, draws = std::move(draws)](EmuEnv& env, Backend& backend) {
        u64 accelerated_before = 0;
        if (backend.IsMetal()) {
            accelerated_before =
                static_cast<MetalBackend&>(backend).MetalRasterizer().GetAcceleratedDrawCount();
        }
        for (const auto& d : draws) {
            RegWriter writer{env};
            SetupDefaultState(writer.Regs(), fb);
            if (d.tweak) {
                d.tweak(writer.Regs());
            }
            writer.Commit();
            if (!d.uniforms.empty()) {
                writer.UploadVertexUniforms(0, d.uniforms);
            }
            const auto outputs = DefaultOutputMaps(d.draw.num_attributes);
            DrawVertexArrays(env, writer, d.shader, d.draw, outputs);
        }
        if (backend.IsMetal()) {
            const u64 accelerated =
                static_cast<MetalBackend&>(backend).MetalRasterizer().GetAcceleratedDrawCount() -
                accelerated_before;
            INFO("draws accelerated by the hardware vertex shader path");
            CHECK(accelerated == draws.size());
        }
    };
}

VertexArrayDraw Grid(u32 cells, float z = -0.5f) {
    // cells x cells quads as a triangle list, colored by position.
    VertexArrayDraw draw;
    const float step = 2.f / static_cast<float>(cells);
    for (u32 j = 0; j < cells; ++j) {
        for (u32 i = 0; i < cells; ++i) {
            const float x0 = -1.f + step * i;
            const float y0 = -1.f + step * j;
            const float x1 = x0 + step;
            const float y1 = y0 + step;
            const Common::Vec4f color{static_cast<float>(i) / cells, static_cast<float>(j) / cells,
                                      static_cast<float>((i + j) % 2), 1.f};
            for (const auto [x, y] : {std::pair{x0, y0}, {x1, y0}, {x1, y1}, {x0, y0}, {x1, y1},
                                      {x0, y1}}) {
                PushVertex(draw, {x, y, z, 1.f}, color);
            }
        }
    }
    return draw;
}

std::array<Common::Vec4f, 4> Multiply(const std::array<Common::Vec4f, 4>& a,
                                      const std::array<Common::Vec4f, 4>& b) {
    std::array<Common::Vec4f, 4> out{};
    for (int r = 0; r < 4; ++r) {
        for (int c = 0; c < 4; ++c) {
            float sum = 0.f;
            for (int k = 0; k < 4; ++k) {
                sum += a[r][k] * b[k][c];
            }
            out[r][c] = sum;
        }
    }
    return out;
}

/// Perspective projection mapping view-space z in [-near, -far] to clip z/w in [0, -1]
/// (PICA convention used by the default state: depth = -z/w).
std::array<Common::Vec4f, 4> Perspective(float near, float far, float fov_y) {
    // w_clip = -z, z_clip = A * z + B with z_clip / w_clip = 0 at z = -near and -1 at z = -far.
    const float f = 1.f / std::tan(fov_y / 2.f);
    const float A = far / (far - near);
    const float B = near * far / (far - near);
    return {{
        {f, 0.f, 0.f, 0.f},
        {0.f, f, 0.f, 0.f},
        {0.f, 0.f, A, B},
        {0.f, 0.f, -1.f, 0.f},
    }};
}

std::array<Common::Vec4f, 4> RotateTranslate(float angle, float tz) {
    const float c = std::cos(angle);
    const float s = std::sin(angle);
    return {{
        {c, 0.f, s, 0.f},
        {0.f, 1.f, 0.f, 0.f},
        {-s, 0.f, c, tz},
        {0.f, 0.f, 0.f, 1.f},
    }};
}

std::vector<Common::Vec4f> ToUniforms(const std::array<Common::Vec4f, 4>& m) {
    return {m.begin(), m.end()};
}

void EnableDepth(Pica::RegsInternal& regs) {
    auto& om = regs.framebuffer.output_merger;
    om.depth_test_enable.Assign(1);
    om.depth_test_func.Assign(FramebufferRegs::CompareFunc::LessThan);
    om.depth_write_enable.Assign(1);
}

/// Full-screen dark quad at depth 1.0 with depth test Always: clears color and depth.
PipelineDraw ClearDepthDraw() {
    VertexArrayDraw draw;
    for (const auto [x, y] : {std::pair{-1.f, -1.f}, {1.f, -1.f}, {1.f, 1.f}, {-1.f, -1.f},
                              {1.f, 1.f}, {-1.f, 1.f}}) {
        PushVertex(draw, {x, y, -1.f, 1.f}, {0.1f, 0.1f, 0.15f, 1.f});
    }
    return {PassthroughVertexShader(2), std::move(draw), {}, [](Pica::RegsInternal& regs) {
                auto& om = regs.framebuffer.output_merger;
                om.depth_test_enable.Assign(1);
                om.depth_test_func.Assign(FramebufferRegs::CompareFunc::Always);
                om.depth_write_enable.Assign(1);
            }};
}

} // Anonymous namespace

TEST_CASE("Passthrough shader, triangle list", "[metal][t5][t5pipe]") {
    REQUIRE_METAL_DEVICE();
    const FramebufferSetup fb{};
    CheckFramebufferScenario(CurrentTestName(), fb,
                             PipelineScenario(fb, {{PassthroughVertexShader(2), Grid(4)}}), EDGES);
}

TEST_CASE("Triangle strip and fan", "[metal][t5][t5pipe]") {
    REQUIRE_METAL_DEVICE();
    const Topology topology = GENERATE(Topology::Strip, Topology::Fan);
    INFO("topology " << static_cast<u32>(topology));
    const FramebufferSetup fb{};
    VertexArrayDraw draw;
    draw.topology = topology;
    if (topology == Topology::Strip) {
        // A zig-zag band across the screen (alternating winding).
        for (u32 i = 0; i <= 8; ++i) {
            const float x = -0.9f + 0.225f * i;
            PushVertex(draw, {x, -0.4f + 0.05f * i, -0.5f, 1.f}, {1.f, i / 8.f, 0.f, 1.f});
            PushVertex(draw, {x, 0.5f, -0.5f, 1.f}, {0.f, 0.f, 1.f - i / 8.f, 1.f});
        }
    } else {
        // A disc: center + 13 rim vertices (12 segments, last repeats the first).
        PushVertex(draw, {0.f, 0.f, -0.5f, 1.f}, {1.f, 1.f, 1.f, 1.f});
        for (u32 i = 0; i <= 12; ++i) {
            const float angle = 2.f * std::numbers::pi_v<float> * i / 12.f;
            PushVertex(draw, {0.8f * std::cos(angle), 0.8f * std::sin(angle), -0.5f, 1.f},
                       {std::cos(angle) * 0.5f + 0.5f, std::sin(angle) * 0.5f + 0.5f, 0.f, 1.f});
        }
    }
    CheckFramebufferScenario(fmt::format("{}_{}", CurrentTestName(), static_cast<u32>(topology)),
                             fb, PipelineScenario(fb, {{PassthroughVertexShader(2), draw}}),
                             EDGES);
}

TEST_CASE("Indexed draws with short and byte indices", "[metal][t5][t5pipe]") {
    REQUIRE_METAL_DEVICE();
    const bool short_indices = GENERATE(true, false);
    const Topology topology = GENERATE(Topology::List, Topology::Strip, Topology::Fan);
    INFO((short_indices ? "u16" : "u8") << " topology " << static_cast<u32>(topology));
    const FramebufferSetup fb{};
    VertexArrayDraw draw;
    draw.short_indices = short_indices;
    draw.topology = topology;
    // 5x5 vertex lattice with jittered positions; indices reference it out of order.
    for (u32 j = 0; j < 5; ++j) {
        for (u32 i = 0; i < 5; ++i) {
            const float jitter = ((i * 7 + j * 3) % 5) * 0.02f;
            PushVertex(draw, {-0.9f + 0.45f * i + jitter, -0.9f + 0.45f * j - jitter, -0.5f, 1.f},
                       {i / 4.f, j / 4.f, ((i + j) % 3) / 2.f, 1.f});
        }
    }
    const auto at = [](u32 i, u32 j) { return static_cast<u16>(j * 5 + i); };
    if (topology == Topology::List) {
        for (u32 j = 0; j < 4; ++j) {
            for (u32 i = 0; i < 4; ++i) {
                draw.indices.insert(draw.indices.end(), {at(i, j), at(i + 1, j), at(i + 1, j + 1),
                                                         at(i, j), at(i + 1, j + 1), at(i, j + 1)});
            }
        }
    } else if (topology == Topology::Strip) {
        for (u32 i = 0; i < 5; ++i) {
            draw.indices.insert(draw.indices.end(), {at(i, 1), at(i, 3)});
        }
    } else {
        draw.indices = {at(2, 2), at(0, 0), at(2, 0), at(4, 0), at(4, 2),
                        at(4, 4), at(2, 4), at(0, 4), at(0, 2), at(0, 0)};
    }
    CheckFramebufferScenario(fmt::format("{}_{}_{}", CurrentTestName(), short_indices ? 16 : 8,
                                         static_cast<u32>(topology)),
                             fb, PipelineScenario(fb, {{PassthroughVertexShader(2), draw}}),
                             EDGES);
}

TEST_CASE("Non-indexed draw with a vertex offset", "[metal][t5][t5pipe]") {
    REQUIRE_METAL_DEVICE();
    const FramebufferSetup fb{};
    VertexArrayDraw draw = Grid(4);
    // Skip the first row of cells (4 cells * 6 vertices) and the last cell.
    draw.vertex_offset = 24;
    draw.num_vertices = static_cast<u32>(draw.vertices.size() / 8) - 24 - 6;
    CheckFramebufferScenario(CurrentTestName(), fb,
                             PipelineScenario(fb, {{PassthroughVertexShader(2), draw}}), EDGES);
}

TEST_CASE("Matrix vertex shader with uniforms and perspective", "[metal][t5][t5pipe]") {
    REQUIRE_METAL_DEVICE();
    const float angle = GENERATE(0.f, 0.6f, -1.1f);
    INFO("angle " << angle);
    const FramebufferSetup fb{};
    // A cube-ish set of quads at different depths, rotated and projected.
    VertexArrayDraw draw;
    draw.num_attributes = 2;
    const auto quad = [&](float z, Common::Vec4f color, float size) {
        for (const auto [x, y] : {std::pair{-size, -size}, {size, -size}, {size, size},
                                  {-size, -size}, {size, size}, {-size, size}}) {
            PushVertex(draw, {x, y, z, 1.f}, color);
        }
    };
    quad(0.5f, {1.f, 0.f, 0.f, 1.f}, 1.f);
    quad(0.f, {0.f, 1.f, 0.f, 1.f}, 0.7f);
    quad(-0.5f, {0.f, 0.f, 1.f, 1.f}, 0.4f);
    const auto matrix =
        Multiply(Perspective(0.5f, 10.f, 1.2f), RotateTranslate(angle, -3.f));
    // D24: see DepthTolerance in t5_raster_core.cpp (software rasterizer fill-rule bias).
    const Tolerance depth_tolerance{48, 0.015};
    CheckFramebufferScenario(
        fmt::format("{}_{}", CurrentTestName(), static_cast<int>(angle * 10)), fb,
        PipelineScenario(fb, {ClearDepthDraw(),
                              {MatrixVertexShader(), draw, ToUniforms(matrix),
                               [](Pica::RegsInternal& regs) { EnableDepth(regs); }}}),
        EDGES, &depth_tolerance);
}

TEST_CASE("Uniform changes between draws", "[metal][t5][t5pipe]") {
    REQUIRE_METAL_DEVICE();
    const FramebufferSetup fb{};
    std::vector<PipelineDraw> draws;
    for (u32 i = 0; i < 6; ++i) {
        VertexArrayDraw draw;
        for (const auto [x, y] : {std::pair{-0.3f, -0.3f}, {0.3f, -0.3f}, {0.f, 0.4f}}) {
            PushVertex(draw, {x, y, -0.5f, 1.f}, {i / 5.f, 1.f - i / 5.f, 0.5f, 1.f});
        }
        // Translate each triangle to a different place.
        const float tx = -0.6f + 0.25f * i;
        const float ty = (i % 2 ? 0.4f : -0.4f);
        const std::array<Common::Vec4f, 4> m{{
            {1.f, 0.f, 0.f, tx},
            {0.f, 1.f, 0.f, ty},
            {0.f, 0.f, 1.f, 0.f},
            {0.f, 0.f, 0.f, 1.f},
        }};
        draws.push_back({MatrixVertexShader(), draw, ToUniforms(m), {}});
    }
    CheckFramebufferScenario(CurrentTestName(), fb, PipelineScenario(fb, std::move(draws)),
                             EDGES);
}

TEST_CASE("Shader program changes between draws", "[metal][t5][t5pipe]") {
    REQUIRE_METAL_DEVICE();
    const FramebufferSetup fb{};
    std::vector<PipelineDraw> draws;
    VertexArrayDraw left = Grid(2);
    for (std::size_t i = 0; i < left.vertices.size(); i += 8) {
        left.vertices[i] = left.vertices[i] * 0.5f - 0.5f;
    }
    draws.push_back({PassthroughVertexShader(2), left, {}, {}});
    VertexArrayDraw right = Grid(3);
    const std::array<Common::Vec4f, 4> m{{
        {0.5f, 0.f, 0.f, 0.5f},
        {0.f, 1.f, 0.f, 0.f},
        {0.f, 0.f, 1.f, 0.f},
        {0.f, 0.f, 0.f, 1.f},
    }};
    draws.push_back({MatrixVertexShader(), right, ToUniforms(m), {}});
    draws.push_back({PassthroughVertexShader(2), Grid(1, -0.2f), {}, [](Pica::RegsInternal& regs) {
                         auto& om = regs.framebuffer.output_merger;
                         om.alphablend_enable.Assign(1);
                         om.alpha_blending.factor_source_rgb.Assign(
                             FramebufferRegs::BlendFactor::ConstantAlpha);
                         om.alpha_blending.factor_dest_rgb.Assign(
                             FramebufferRegs::BlendFactor::OneMinusConstantAlpha);
                         om.blend_const.a.Assign(0x40);
                     }});
    CheckFramebufferScenario(CurrentTestName(), fb, PipelineScenario(fb, std::move(draws)),
                             EDGES);
}

TEST_CASE("Large vertex streams", "[metal][t5][t5pipe]") {
    REQUIRE_METAL_DEVICE();
    const FramebufferSetup fb{};
    // 40 draws of a 24x24 grid (3456 vertices, 110 KB each): ~4.4 MB of vertex data in one
    // frame, which must wrap or grow the vertex stream buffer correctly.
    std::vector<PipelineDraw> draws;
    for (u32 i = 0; i < 40; ++i) {
        VertexArrayDraw draw = Grid(24, -0.9f + 0.02f * i);
        for (std::size_t v = 0; v < draw.vertices.size(); v += 8) {
            draw.vertices[v + 4] = std::fmod(draw.vertices[v + 4] + 0.025f * i, 1.f);
        }
        draws.push_back({PassthroughVertexShader(2), std::move(draw), {},
                         [](Pica::RegsInternal& regs) {
                             auto& om = regs.framebuffer.output_merger;
                             om.depth_test_enable.Assign(1);
                             om.depth_test_func.Assign(
                                 FramebufferRegs::CompareFunc::GreaterThanOrEqual);
                             om.depth_write_enable.Assign(1);
                         }});
    }
    CheckFramebufferScenario(CurrentTestName(), fb, PipelineScenario(fb, std::move(draws)),
                             EDGES);
}
