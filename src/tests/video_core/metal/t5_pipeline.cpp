// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// T5 pipeline: full PICA draws (vertex arrays in FCRAM -> vertex shader -> primitive assembly)
// through PicaCore::DrawArrays. The software backend runs the shader interpreter; the Metal
// backend must accept the draw in AccelerateDrawBatch (hardware vertex shader). Agent D.

#include <cmath>
#include <cstring>
#include <numbers>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <fmt/format.h>
#include <nihstro/shader_bytecode.h>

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

/// Draws through PicaCore. On Metal, every draw must have been accelerated unless
/// `require_accelerated` is false (programs the hardware vertex shader path does not support).
Scenario PipelineScenario(const FramebufferSetup& fb, std::vector<PipelineDraw> draws,
                          bool require_accelerated = true) {
    return [fb, draws = std::move(draws), require_accelerated](EmuEnv& env, Backend& backend) {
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
        if (backend.IsMetal() && require_accelerated) {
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

// ---------------------------------------------------------------------------------------------
// Vertex shader instruction set: small PICA programs covering arithmetic, special functions,
// comparisons, flow control and relative addressing, compared with the software interpreter.
// Every quad of the grid has one input color, so its output color is constant and only the
// precision of the vertex shader arithmetic can differ.
// ---------------------------------------------------------------------------------------------

namespace {

using nihstro::DestRegister;
using nihstro::Instruction;
using nihstro::OpCode;
using nihstro::SourceRegister;
using nihstro::SwizzlePattern;

/// Minimal PICA vertex shader assembler with raw access to every instruction format.
class VsAsm {
public:
    using Op = OpCode::Id;

    /// Current instruction address.
    [[nodiscard]] u32 Here() const {
        return static_cast<u32>(program.size());
    }

    /// Common format (arithmetic): dest.mask = op(src1.swz1, src2.swz2). src1 may be a float
    /// uniform (7 bits), src2 only an input or temporary (5 bits; checked). `addr` selects relative
    /// addressing of src1 (1: a0.x, 2: a0.y, 3: aL).
    u32 Arith(Op op, DestRegister dest, const char* mask, SourceRegister src1, const char* swz1,
              SourceRegister src2 = SourceRegister::MakeTemporary(0), const char* swz2 = "xyzw",
              bool neg1 = false, bool neg2 = false, u32 addr = 0) {
        REQUIRE(src2.GetRegisterType() != nihstro::RegisterType::FloatUniform);
        SwizzlePattern pattern{};
        pattern.hex = 0;
        SetMask(pattern, mask);
        SetSwizzle(pattern, 1, swz1);
        SetSwizzle(pattern, 2, swz2);
        pattern.negate_src1.Assign(neg1);
        pattern.negate_src2.Assign(neg2);
        Instruction instr{};
        instr.hex = 0;
        instr.opcode.Assign(op);
        instr.common.dest.Assign(dest);
        instr.common.src1.Assign(src1);
        instr.common.src2.Assign(src2);
        instr.common.address_register_index.Assign(addr);
        instr.common.operand_desc_id.Assign(Pattern(pattern));
        return Emit(instr);
    }

    /// MAD: dest.mask = src1 * src2 + src3; src2 may be a float uniform.
    u32 Mad(DestRegister dest, const char* mask, SourceRegister src1, const char* swz1,
            SourceRegister src2, const char* swz2, SourceRegister src3, const char* swz3) {
        REQUIRE(src1.GetRegisterType() != nihstro::RegisterType::FloatUniform);
        REQUIRE(src3.GetRegisterType() != nihstro::RegisterType::FloatUniform);
        SwizzlePattern pattern{};
        pattern.hex = 0;
        SetMask(pattern, mask);
        SetSwizzle(pattern, 1, swz1);
        SetSwizzle(pattern, 2, swz2);
        SetSwizzle(pattern, 3, swz3);
        const u32 id = Pattern(pattern);
        REQUIRE(id < 32);
        Instruction instr{};
        instr.hex = 0;
        instr.opcode.Assign(Op::MAD);
        instr.mad.dest.Assign(dest);
        instr.mad.src1.Assign(src1);
        instr.mad.src2.Assign(src2);
        instr.mad.src3.Assign(src3);
        instr.mad.operand_desc_id.Assign(id);
        return Emit(instr);
    }

    using CompareOp = Instruction::Common::CompareOpType::Op;

    /// CMP: cond.x = src1.x <op_x> src2.x, cond.y = src1.y <op_y> src2.y.
    u32 Cmp(SourceRegister src1, const char* swz1, CompareOp op_x, CompareOp op_y,
            SourceRegister src2, const char* swz2) {
        REQUIRE(src2.GetRegisterType() != nihstro::RegisterType::FloatUniform);
        SwizzlePattern pattern{};
        pattern.hex = 0;
        SetSwizzle(pattern, 1, swz1);
        SetSwizzle(pattern, 2, swz2);
        Instruction instr{};
        instr.hex = 0;
        instr.opcode.Assign(Op::CMP);
        instr.common.src1.Assign(src1);
        instr.common.src2.Assign(src2);
        instr.common.compare_op.x.Assign(op_x);
        instr.common.compare_op.y.Assign(op_y);
        instr.common.operand_desc_id.Assign(Pattern(pattern));
        return Emit(instr);
    }

    using FlowOp = Instruction::FlowControlType::Op;

    /// Flow control with a condition on the cond flags (IFC, CALLC, JMPC, BREAKC).
    u32 FlowCond(Op op, u32 dest_offset, u32 num_instructions, FlowOp cond_op, bool refx,
                 bool refy) {
        Instruction instr{};
        instr.hex = 0;
        instr.opcode.Assign(op);
        instr.flow_control.dest_offset.Assign(dest_offset);
        instr.flow_control.num_instructions.Assign(num_instructions);
        instr.flow_control.op.Assign(cond_op);
        instr.flow_control.refx.Assign(refx);
        instr.flow_control.refy.Assign(refy);
        return Emit(instr);
    }

    /// Flow control on a bool uniform (IFU, CALLU, JMPU) or int uniform (LOOP), or CALL.
    u32 FlowUniform(Op op, u32 dest_offset, u32 num_instructions, u32 uniform_id) {
        Instruction instr{};
        instr.hex = 0;
        instr.opcode.Assign(op);
        instr.flow_control.dest_offset.Assign(dest_offset);
        instr.flow_control.num_instructions.Assign(num_instructions);
        if (op == Op::LOOP) {
            instr.flow_control.int_uniform_id.Assign(uniform_id);
        } else {
            instr.flow_control.bool_uniform_id.Assign(uniform_id);
        }
        return Emit(instr);
    }

    u32 Simple(Op op) {
        Instruction instr{};
        instr.hex = 0;
        instr.opcode.Assign(op);
        return Emit(instr);
    }

    /// Rewrites the destination fields of a flow control instruction emitted earlier.
    void PatchFlow(u32 address, u32 dest_offset, u32 num_instructions) {
        Instruction instr{};
        instr.hex = program[address];
        instr.flow_control.dest_offset.Assign(dest_offset);
        instr.flow_control.num_instructions.Assign(num_instructions);
        program[address] = instr.hex;
    }

    [[nodiscard]] VertexShaderBinary Build() const {
        return {program, swizzles};
    }

private:
    u32 Emit(const Instruction& instr) {
        program.push_back(instr.hex);
        return Here() - 1;
    }

    u32 Pattern(const SwizzlePattern& pattern) {
        for (u32 i = 0; i < swizzles.size(); ++i) {
            if (swizzles[i] == pattern.hex) {
                return i;
            }
        }
        swizzles.push_back(pattern.hex);
        REQUIRE(swizzles.size() <= 128);
        return static_cast<u32>(swizzles.size() - 1);
    }

    static void SetMask(SwizzlePattern& pattern, const char* mask) {
        for (const char* c = mask; *c; ++c) {
            pattern.SetDestComponentEnabled(static_cast<u32>(Component(*c)), true);
        }
    }

    static void SetSwizzle(SwizzlePattern& pattern, int src, const char* swizzle) {
        for (int i = 0; i < 4; ++i) {
            const char c = swizzle[std::min<std::size_t>(i, std::strlen(swizzle) - 1)];
            const auto selector = static_cast<SwizzlePattern::Selector>(Component(c));
            if (src == 1) {
                pattern.SetSelectorSrc1(i, selector);
            } else if (src == 2) {
                pattern.SetSelectorSrc2(i, selector);
            } else {
                pattern.SetSelectorSrc3(i, selector);
            }
        }
    }

    static int Component(char c) {
        switch (c) {
        case 'x':
            return 0;
        case 'y':
            return 1;
        case 'z':
            return 2;
        default:
            return 3;
        }
    }

    std::vector<u32> program;
    std::vector<u32> swizzles;
};

SourceRegister V(int i) {
    return SourceRegister::MakeInput(i);
}
SourceRegister C(int i) {
    return SourceRegister::MakeFloat(i);
}
SourceRegister R(int i) {
    return SourceRegister::MakeTemporary(i);
}
DestRegister O(int i) {
    return DestRegister::MakeOutput(i);
}
DestRegister T(int i) {
    return DestRegister::MakeTemporary(i);
}

struct VsProgram {
    const char* name;
    VertexShaderBinary binary;
    std::vector<Common::Vec4f> uniforms;
    u32 bool_uniforms = 0;
    std::array<u32, 4> int_uniforms{}; ///< x | y << 8 | z << 16 per uniform
};

/// Input color of the grid quads: (i / 4, j / 4, (i + j) % 2, 1), components in {0, .25, .5, .75}.
VsProgram ArithmeticProgram() {
    using Op = VsAsm::Op;
    VsAsm a;
    a.Arith(Op::MOV, O(0), "xyzw", V(0), "xyzw");
    a.Arith(Op::MUL, T(0), "xyzw", C(0), "xyzw", V(1), "xyzw");          // [0, .5]
    a.Arith(Op::ADD, T(1), "xyzw", C(1), "xyzw", R(0), "xyzw");          // [.25, .75]
    a.Mad(T(2), "xyzw", R(1), "xyzw", C(2), "xyzw", R(0), "wzyx");       // t1 * .5 + t0.wzyx
    a.Arith(Op::MAX, T(3), "xyzw", C(3), "xyzw", R(2), "xyzw");          // max(.3, t2)
    a.Arith(Op::MIN, T(3), "xyzw", C(4), "xyzw", R(3), "xyzw");          // min(.9, t3)
    a.Arith(Op::ADD, T(4), "xyzw", C(5), "xyzw", R(3), "yxwz", false, true); // .95 - t3.yxwz
    a.Arith(Op::MOV, O(1), "xyz", R(4), "xyzw");
    a.Arith(Op::MOV, O(1), "w", C(6), "x");
    a.Simple(Op::END);
    return {"arithmetic",
            a.Build(),
            {{.5f, .5f, .5f, .5f},
             {.25f, .25f, .25f, .25f},
             {.5f, .5f, .5f, .5f},
             {.3f, .3f, .3f, .3f},
             {.9f, .9f, .9f, .9f},
             {.95f, .95f, .95f, .95f},
             {1.f, 1.f, 1.f, 1.f}}};
}

VsProgram DotProductProgram() {
    using Op = VsAsm::Op;
    VsAsm a;
    a.Arith(Op::MOV, O(0), "xyzw", V(0), "xyzw");
    a.Arith(Op::DP3, O(1), "x", C(0), "xyzw", V(1), "xyzw");  // .3 (r + g + b)
    a.Arith(Op::DP4, O(1), "y", C(1), "xyzw", V(1), "xyzw");  // .2 (r + g + b + a)
    // DPH replaces src1.w by 1: src1.w = b here, so DP4 would give a different result for b = 0.
    a.Arith(Op::MOV, T(5), "xyzw", C(2), "xyzw");
    a.Arith(Op::DPH, O(1), "z", V(1), "xyzz", R(5), "xyzw");  // .1 (r + g + b) + .5
    a.Arith(Op::DP3, T(0), "xyzw", C(3), "zyx", V(1), "xyzw"); // broadcast to every component
    a.Arith(Op::MOV, O(1), "w", R(0), "w");
    a.Simple(Op::END);
    return {"dot_products",
            a.Build(),
            {{.3f, .3f, .3f, 9.f}, {.2f, .2f, .2f, .2f}, {.1f, .1f, .1f, .5f}, {.1f, .2f, .3f, 0.f}}};
}

VsProgram SpecialFunctionProgram() {
    using Op = VsAsm::Op;
    VsAsm a;
    a.Arith(Op::MOV, O(0), "xyzw", V(0), "xyzw");
    a.Arith(Op::ADD, T(0), "xyzw", C(0), "xyzw", V(1), "xyzw");    // 1 + color: [1, 2]
    a.Arith(Op::RCP, T(1), "x", R(0), "x");                         // [.5, 1]
    a.Arith(Op::RSQ, T(1), "y", R(0), "y");                         // [.707, 1]
    a.Arith(Op::LG2, T(1), "z", R(0), "z");                         // [0, 1]
    a.Arith(Op::EX2, T(1), "w", V(1), "x", R(0), "xyzw", true);     // 2^-r: [.59, 1]
    a.Arith(Op::MUL, T(2), "xyzw", C(1), "xyzw", V(1), "xyzw");     // 3.9 * color
    a.Arith(Op::FLR, T(2), "xyzw", R(2), "xyzw");                   // {0, 0, 1, 2}
    a.Arith(Op::MUL, T(2), "xyzw", C(2), "xyzw", R(2), "xyzw");     // * .3
    a.Arith(Op::ADD, T(3), "xyzw", C(3), "xyzw", R(1), "xyzw");     // t1 * ... see below
    a.Mad(O(1), "xyzw", R(1), "xyzw", C(4), "xyzw", R(2), "yxzw");  // t1 * .6 + t2.yxzw * ...
    a.Simple(Op::END);
    return {"special_functions",
            a.Build(),
            {{1.f, 1.f, 1.f, 1.f},
             {3.9f, 3.9f, 3.9f, 3.9f},
             {.15f, .15f, .15f, .15f},
             {0.f, 0.f, 0.f, 0.f},
             {.6f, .6f, .6f, .6f}}};
}

VsProgram CompareProgram() {
    using Op = VsAsm::Op;
    VsAsm a;
    a.Arith(Op::MOV, O(0), "xyzw", V(0), "xyzw");
    a.Arith(Op::SGE, T(0), "xyzw", C(0), "xyzw", V(1), "xyzw");          // .4 >= color
    a.Arith(Op::SLT, T(1), "xyzw", C(1), "xyzw", V(1), "yzxw");          // .6 < color.yzx
    a.Arith(Op::MUL, T(0), "xyzw", C(2), "xyzw", R(0), "xyzw");          // * .5
    a.Mad(O(1), "xyzw", R(1), "xyzw", C(3), "xyzw", R(0), "xyzw");       // t1 * .4 + t0
    a.Simple(Op::END);
    return {"set_on_compare",
            a.Build(),
            {{.4f, .4f, .4f, .4f}, {.6f, .6f, .6f, .6f}, {.5f, .5f, .5f, .5f}, {.4f, .4f, .4f, .4f}}};
}

VsProgram BranchProgram() {
    using Op = VsAsm::Op;
    using CompareOp = VsAsm::CompareOp;
    using FlowOp = VsAsm::FlowOp;
    VsAsm a;
    a.Arith(Op::MOV, O(0), "xyzw", V(0), "xyzw");
    a.Arith(Op::MOV, T(0), "xyzw", C(0), "xyzw"); // default color
    // IFU b0 (true): t0.x = .9 else t0.x = .1
    const u32 ifu = a.FlowUniform(Op::IFU, 0, 0, 0);
    a.Arith(Op::MOV, T(0), "x", C(1), "x");
    const u32 ifu_else = a.Here();
    a.Arith(Op::MOV, T(0), "x", C(1), "y");
    a.PatchFlow(ifu, ifu_else, 1);
    // IFU b1 (false): t0.w = .2 else t0.w = .8
    const u32 ifu2 = a.FlowUniform(Op::IFU, 0, 0, 1);
    a.Arith(Op::MOV, T(0), "w", C(1), "z");
    const u32 ifu2_else = a.Here();
    a.Arith(Op::MOV, T(0), "w", C(1), "w");
    a.PatchFlow(ifu2, ifu2_else, 1);
    // CMP .4 <= color.x, .4 > color.y; IFC (x && y): t0.y = .7 else t0.y = .3
    a.Cmp(C(2), "xy", CompareOp::LessEqual, CompareOp::GreaterThan, V(1), "xy");
    const u32 ifc = a.FlowCond(Op::IFC, 0, 0, FlowOp::And, true, true);
    a.Arith(Op::MOV, T(0), "y", C(3), "x");
    const u32 ifc_else = a.Here();
    a.Arith(Op::MOV, T(0), "y", C(3), "y");
    a.PatchFlow(ifc, ifc_else, 1);
    // IFC (JustY: !y): t0.z += .25 (no else block)
    const u32 ifc2 = a.FlowCond(Op::IFC, 0, 0, FlowOp::JustY, false, false);
    a.Arith(Op::ADD, T(0), "z", C(3), "z", R(0), "z");
    a.PatchFlow(ifc2, a.Here(), 0);
    // JMPC (Or: x || !y) over one instruction.
    const u32 jmpc = a.FlowCond(Op::JMPC, 0, 0, FlowOp::Or, true, false);
    a.Arith(Op::MUL, T(0), "z", C(3), "w", R(0), "z");
    a.PatchFlow(jmpc, a.Here(), 0);
    // JMPU b0 (num_instructions bit 0 clear: jump if b0) over one instruction.
    const u32 jmpu = a.FlowUniform(Op::JMPU, 0, 0, 0);
    a.Arith(Op::MOV, T(0), "x", C(0), "x");
    a.PatchFlow(jmpu, a.Here(), 0);
    a.Arith(Op::MOV, O(1), "xyzw", R(0), "xyzw");
    a.Simple(Op::END);
    return {"branches",
            a.Build(),
            {{.5f, .5f, .5f, .5f}, {.9f, .1f, .2f, .8f}, {.4f, .4f, 0.f, 0.f}, {.7f, .3f, .25f, .5f}},
            /*bool_uniforms=*/0b01};
}

VsProgram LoopProgram() {
    using Op = VsAsm::Op;
    using CompareOp = VsAsm::CompareOp;
    using FlowOp = VsAsm::FlowOp;
    VsAsm a;
    a.Arith(Op::MOV, O(0), "xyzw", V(0), "xyzw");
    a.Arith(Op::MOV, T(0), "xyzw", C(0), "xyzw");   // accumulators: 0
    a.Arith(Op::MOV, T(1), "xyzw", V(1), "xyzw");
    // LOOP i0 (count 3 -> 4 iterations, aL = 0, step 1): t0.x += .1; t0.y += c[4 + aL].y
    const u32 loop = a.FlowUniform(Op::LOOP, 0, 0, 0);
    a.Arith(Op::ADD, T(0), "x", C(1), "x", R(0), "x");
    a.Arith(Op::ADD, T(0), "y", C(4), "y", R(0), "y", false, false, 3); // relative to aL
    // IFC inside the loop: t0.w += .05 while t1.x (reduced by .1 each iteration) is >= .25
    a.Arith(Op::ADD, T(1), "x", C(1), "y", R(1), "x");                   // t1.x -= .1
    a.Cmp(C(1), "zz", CompareOp::LessEqual, CompareOp::LessEqual, R(1), "xx");
    const u32 loop_if = a.FlowCond(Op::IFC, 0, 0, FlowOp::JustX, true, false);
    a.Arith(Op::ADD, T(0), "w", C(1), "w", R(0), "w");
    a.PatchFlow(loop_if, a.Here(), 0);
    const u32 loop_end = a.Here();
    a.Arith(Op::ADD, T(0), "z", C(1), "w", R(0), "z");                   // t0.z += .05
    a.PatchFlow(loop, loop_end, 0);
    // CALL a subroutine at the end of the program: t0.w += .6
    const u32 call = a.FlowUniform(Op::CALL, 0, 0, 0);
    // MOVA a0.x = 2 (from c2.x), then relative read c[4 + a0.x] = c6
    a.Arith(Op::MOVA, DestRegister::MakeOutput(0), "x", C(2), "x");
    a.Arith(Op::MOV, T(2), "xyzw", C(4), "xyzw", R(0), "xyzw", false, false, 1);
    a.Arith(Op::ADD, T(0), "xyz", R(2), "xyz", R(0), "xyz");
    a.Arith(Op::MOV, O(1), "xyzw", R(0), "xyzw");
    a.Simple(Op::END);
    const u32 subroutine = a.Here();
    a.Arith(Op::ADD, T(0), "w", C(3), "x", R(0), "w");
    a.PatchFlow(call, subroutine, 1);
    return {"loops_calls_relative",
            a.Build(),
            {{0.f, 0.f, 0.f, 0.f},
             {.1f, -.1f, .25f, .05f},
             {2.f, 0.f, 0.f, 0.f},
             {.6f, 0.f, 0.f, 0.f},
             {0.f, .05f, 0.f, 0.f},  // c4..c7: per-iteration increments of t0.y / a0.x target
             {0.f, .1f, 0.f, 0.f},
             {.05f, .15f, .1f, 0.f},
             {0.f, .2f, 0.f, 0.f}},
            0,
            {3u | (0u << 8) | (1u << 16), 0, 0, 0}};
}

/// BREAKC inside a loop. The hardware vertex shader path may not support it (the GLSL
/// decompiler does not): the draw must then fall back to the software vertex path, with the same
/// result.
VsProgram BreakProgram() {
    using Op = VsAsm::Op;
    using CompareOp = VsAsm::CompareOp;
    using FlowOp = VsAsm::FlowOp;
    VsAsm a;
    a.Arith(Op::MOV, O(0), "xyzw", V(0), "xyzw");
    a.Arith(Op::MOV, T(0), "xyzw", C(0), "xyzw");
    a.Arith(Op::MOV, T(1), "xyzw", V(1), "xyzw");
    const u32 loop = a.FlowUniform(Op::LOOP, 0, 0, 0);
    a.Arith(Op::ADD, T(0), "x", C(1), "x", R(0), "x");                   // t0.x += .1
    a.Arith(Op::ADD, T(1), "x", C(1), "y", R(1), "x");                   // t1.x -= .1
    a.Cmp(C(1), "zz", CompareOp::GreaterThan, CompareOp::GreaterThan, R(1), "xx");
    a.FlowCond(Op::BREAKC, 0, 0, FlowOp::JustX, true, false);           // break if t1.x < .25
    const u32 loop_end = a.Here();
    a.Arith(Op::ADD, T(0), "y", C(1), "w", R(0), "y");                   // t0.y += .2
    a.PatchFlow(loop, loop_end, 0);
    a.Arith(Op::MOV, O(1), "xyzw", R(0), "xyzw");
    a.Simple(Op::END);
    return {"break",
            a.Build(),
            {{0.f, 0.f, .5f, 1.f}, {.1f, -.1f, .25f, .2f}},
            0,
            {3u | (0u << 8) | (1u << 16), 0, 0, 0}};
}

PipelineDraw ProgramDraw(const VsProgram& program) {
    return {program.binary, Grid(4), program.uniforms, [program](Pica::RegsInternal& regs) {
                regs.vs.bool_uniforms.Assign(program.bool_uniforms);
                for (u32 i = 0; i < 4; ++i) {
                    regs.vs.int_uniforms[i].x.Assign(program.int_uniforms[i] & 0xFF);
                    regs.vs.int_uniforms[i].y.Assign((program.int_uniforms[i] >> 8) & 0xFF);
                    regs.vs.int_uniforms[i].z.Assign((program.int_uniforms[i] >> 16) & 0xFF);
                }
            }};
}

} // Anonymous namespace

TEST_CASE("Vertex shader BREAKC (accelerated or software fallback)", "[metal][t5][t5pipe][t5vs]") {
    REQUIRE_METAL_DEVICE();
    const FramebufferSetup fb{};
    CheckFramebufferScenario(CurrentTestName(), fb,
                             PipelineScenario(fb, {ProgramDraw(BreakProgram())}, false), EDGES);
}

TEST_CASE("Vertex shader instruction set", "[metal][t5][t5pipe][t5vs]") {
    REQUIRE_METAL_DEVICE();
    const auto program = GENERATE(ArithmeticProgram(), DotProductProgram(),
                                  SpecialFunctionProgram(), CompareProgram(), BranchProgram(),
                                  LoopProgram());
    INFO(program.name);
    const FramebufferSetup fb{};
    const PipelineDraw draw = ProgramDraw(program);
    CheckFramebufferScenario(fmt::format("{}_{}", CurrentTestName(), program.name), fb,
                             PipelineScenario(fb, {draw}), EDGES);
}
