// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// T9: shader and pipeline creation off the emulation thread.
//
// With a cold macOS shader cache, newLibrary and newRenderPipelineState take tens of ms per
// shader. Like the Vulkan backend (shader/pipeline workers, the pipeline waited for on the
// recording thread), the Metal backend must not compile on the emulation thread, and the
// shaders of one frame must compile concurrently. Draw order and results stay exact.
//
// AZAHAR_MTL_TEST_COMPILE_DELAY_MS (read when a Metal::PipelineCache is constructed) adds that
// many milliseconds to every shader compilation, standing in for a cold cache.

#include <chrono>
#include <cstdlib>
#include <algorithm>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>

#include "tests/video_core/metal/harness.h"
#include "video_core/renderer_metal/mtl_rasterizer.h"

using namespace MetalTest;
using Pica::FramebufferRegs;
using Pica::TexturingRegs;

namespace {

constexpr Tolerance EDGES{2, 0.015};

class ScopedCompileDelay {
public:
    explicit ScopedCompileDelay(u32 ms) {
        // Restored afterwards: the whole suite may run with a delay set by the caller.
        if (const char* previous = std::getenv(VARIABLE)) {
            saved = previous;
        }
        setenv(VARIABLE, fmt::format("{}", ms).c_str(), 1);
    }
    ~ScopedCompileDelay() {
        if (saved) {
            setenv(VARIABLE, saved->c_str(), 1);
        } else {
            unsetenv(VARIABLE);
        }
    }
    ScopedCompileDelay(const ScopedCompileDelay&) = delete;
    ScopedCompileDelay& operator=(const ScopedCompileDelay&) = delete;

private:
    static constexpr const char* VARIABLE = "AZAHAR_MTL_TEST_COMPILE_DELAY_MS";
    std::optional<std::string> saved;
};

/// Number of shader compile workers, same formula as NumWorkerThreads() in
/// mtl_pipeline_cache.cpp (keep in sync).
u32 ShaderWorkerCount() {
    return std::max(std::thread::hardware_concurrency(), 2U) / 2;
}

/// cells x cells quads covering the viewport (scaled by `scale` around the center), colored by
/// position, as a triangle list of position + color vertices.
VertexArrayDraw Grid(u32 cells, float z, float scale) {
    VertexArrayDraw draw;
    const float step = 2.f / static_cast<float>(cells);
    for (u32 j = 0; j < cells; ++j) {
        for (u32 i = 0; i < cells; ++i) {
            const float x0 = (-1.f + step * i) * scale;
            const float y0 = (-1.f + step * j) * scale;
            const float x1 = x0 + step * scale;
            const float y1 = y0 + step * scale;
            const Common::Vec4f color{static_cast<float>(i) / cells, static_cast<float>(j) / cells,
                                      static_cast<float>((i + j) % 2), 1.f};
            for (const auto [x, y] : {std::pair{x0, y0}, {x1, y0}, {x1, y1}, {x0, y0}, {x1, y1},
                                      {x0, y1}}) {
                PushVertex(draw, {x, y, z, 1.f}, color);
            }
        }
    }
    draw.topology = Pica::PipelineRegs::TriangleTopology::List;
    return draw;
}

/// TEV stage 0 of draw `i`: a different combiner (so a different fragment shader) per draw.
void DistinctCombiner(Pica::RegsInternal& regs, u32 i) {
    using Stage = TexturingRegs::TevStageConfig;
    constexpr std::array ops{Stage::Operation::Modulate, Stage::Operation::Add,
                             Stage::Operation::Subtract, Stage::Operation::AddSigned};
    auto& stage = regs.texturing.tev_stage0;
    stage.color_source2.Assign(Stage::Source::Constant);
    stage.color_op.Assign(ops[i % ops.size()]);
    stage.color_modifier2.Assign(i / ops.size() % 2 == 0
                                     ? Stage::ColorModifier::SourceColor
                                     : Stage::ColorModifier::OneMinusSourceColor);
    stage.const_color = 0xFF000000u | (0x30u + 0x18u * i) | ((0x90u - 0x0Cu * i) << 8) |
                        ((0x20u * (i % 4)) << 16);
}

struct Timings {
    double draws_s = 0;  ///< emulation thread time issuing the draws
    double total_s = 0;  ///< draws and Finish()
    u64 accelerated = 0; ///< draws accepted by the hardware vertex shader path
};

/// `count` overlapping, alpha blended draws (the result depends on their order), each with its
/// own fragment shader. On Metal, times the draws and the Finish() that follows them.
Scenario DistinctShaderDraws(const FramebufferSetup& fb, u32 count,
                             std::shared_ptr<Timings> timings) {
    return [fb, count, timings](EmuEnv& env, Backend& backend) {
        using Clock = std::chrono::steady_clock;
        const VertexShaderBinary shader = PassthroughVertexShader(2);
        const auto outputs = DefaultOutputMaps(2);
        u64 accelerated_before = 0;
        if (backend.IsMetal()) {
            accelerated_before =
                static_cast<MetalBackend&>(backend).MetalRasterizer().GetAcceleratedDrawCount();
        }
        const auto start = Clock::now();
        for (u32 i = 0; i < count; ++i) {
            RegWriter writer{env};
            SetupDefaultState(writer.Regs(), fb);
            DistinctCombiner(writer.Regs(), i);
            auto& om = writer.Regs().framebuffer.output_merger;
            om.alphablend_enable.Assign(1);
            om.alpha_blending.factor_source_rgb.Assign(FramebufferRegs::BlendFactor::ConstantAlpha);
            om.alpha_blending.factor_dest_rgb.Assign(
                FramebufferRegs::BlendFactor::OneMinusConstantAlpha);
            om.blend_const.a.Assign(0x60);
            writer.Commit();
            DrawVertexArrays(env, writer, shader,
                             Grid(2 + i % 3, -0.5f, 1.f - 0.08f * static_cast<float>(i)),
                             outputs);
        }
        if (!backend.IsMetal()) {
            return;
        }
        const auto drawn = Clock::now();
        backend.Finish();
        const auto finished = Clock::now();
        timings->draws_s = std::chrono::duration<double>(drawn - start).count();
        timings->total_s = std::chrono::duration<double>(finished - start).count();
        timings->accelerated =
            static_cast<MetalBackend&>(backend).MetalRasterizer().GetAcceleratedDrawCount() -
            accelerated_before;
    };
}

} // Anonymous namespace

TEST_CASE("Shader compilation does not block the emulation thread", "[metal][t9]") {
    REQUIRE_METAL_DEVICE();
    constexpr u32 delay_ms = 80;
    constexpr u32 count = 8;
    const ScopedCompileDelay delay{delay_ms};
    const FramebufferSetup fb{};
    auto timings = std::make_shared<Timings>();

    CheckFramebufferScenario(CurrentTestName(), fb, DistinctShaderDraws(fb, count, timings),
                             EDGES);
    if (OracleOnly()) {
        return;
    }
    INFO(fmt::format("{} draws with {} new fragment shaders, {} ms per compilation: draws {:.1f} "
                     "ms, draws + Finish {:.1f} ms (serial compilation: at least {} ms)",
                     count, count, delay_ms, timings->draws_s * 1e3, timings->total_s * 1e3,
                     count * delay_ms));
    CHECK(timings->accelerated == count);
    // The emulation thread never waits for a compilation.
    CHECK(timings->draws_s * 1e3 < delay_ms);
    // The compilations of one frame run concurrently: they take as many delays as there are
    // waves of `workers` compilations, plus two delays of margin.
    const u32 workers = ShaderWorkerCount();
    const u32 waves = (count + workers - 1) / workers;
    INFO(fmt::format("{} shader workers: {} waves", workers, waves));
    CHECK(timings->total_s * 1e3 < (waves + 2) * delay_ms);
}

TEST_CASE("Draws without new shaders are not delayed by the compile workers", "[metal][t9]") {
    REQUIRE_METAL_DEVICE();
    const FramebufferSetup fb{};
    // The same 8 shaders twice: the second pass must not compile anything, and both passes must
    // give the oracle image.
    auto first = std::make_shared<Timings>();
    auto second = std::make_shared<Timings>();
    const Scenario scenario = [fb, first, second](EmuEnv& env, Backend& backend) {
        DistinctShaderDraws(fb, 8, first)(env, backend);
        DistinctShaderDraws(fb, 8, second)(env, backend);
    };
    {
        const ScopedCompileDelay delay{80};
        CheckFramebufferScenario(CurrentTestName(), fb, scenario, EDGES);
    }
    if (OracleOnly()) {
        return;
    }
    INFO(fmt::format("first pass {:.1f} ms, second pass {:.1f} ms", first->total_s * 1e3,
                     second->total_s * 1e3));
    CHECK(second->accelerated == 8);
    CHECK(second->total_s * 1e3 < 40);
}
