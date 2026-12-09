// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// T10: stream buffer wraps in the middle of a draw (review 2026-12-09, item 2).
//
// Every stream buffer range a draw reads must be guarded by the tick the draw is recorded in.
// A draw maps several ranges (LUTs, vertex arrays, fixed attributes, indices). When one of the
// later Map() calls wraps the ring and has to wait for the tick being recorded, the scheduler
// submits that tick: the draw then lands in the next tick while the ranges mapped before the
// wrap are only guarded by the submitted one. The ring may then hand those ranges out again
// before the draw has executed.
//
// These tests make that deterministic: the ring is positioned so that the draw wraps it half
// way, then the rest of the ring is overwritten with garbage before the draw's command buffer
// is committed. A correct rasterizer either keeps the draw's data out of the overwritten range
// or makes the overwrite wait for the draw. The output is compared with the software oracle.

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>
#include <vector>
#include <catch2/catch_test_macros.hpp>

#include "tests/video_core/metal/harness.h"
#include "video_core/renderer_metal/mtl_rasterizer.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/renderer_metal/mtl_stream_buffer.h"

using namespace MetalTest;
using Pica::TexturingRegs;

namespace {

constexpr u8 GARBAGE = 0xC0; ///< 0xC0C0C0C0 is about -6.02f: off-screen positions, fog factor 0

/// Starts a new lap of the ring whose first `size - remaining` bytes are committed in the
/// current tick, so that the next Map() larger than `remaining` wraps and waits for (submits)
/// the current tick. Everything recorded before must be complete (Scheduler::Finish()).
void StartLapWithRemaining(Metal::StreamBuffer& buffer, u32 remaining) {
    const u32 size = static_cast<u32>(buffer.Size());
    REQUIRE(remaining % 16 == 0);
    // A full-size mapping wraps to the start of the ring unless the ring is already there.
    (void)buffer.Map(size, 1);
    buffer.Commit(0);
    const auto [ptr, offset, wrapped] = buffer.Map(size - remaining, 1);
    REQUIRE(offset == 0);
    buffer.Commit(size - remaining);
}

/// Maps everything from the current offset to the end of the ring and fills it with garbage.
void OverwriteRestOfRing(Metal::StreamBuffer& buffer) {
    const u32 size = static_cast<u32>(buffer.Size());
    const auto [probe, offset, probe_wrapped] = buffer.Map(0, 1);
    const u32 rest = size - offset;
    const auto [ptr, rest_offset, wrapped] = buffer.Map(rest, 1);
    REQUIRE_FALSE(wrapped);
    REQUIRE(rest_offset == offset);
    std::memset(ptr, GARBAGE, rest);
    buffer.Commit(rest);
}

/// Overwrites the whole ring with garbage (a full-size mapping always wraps when the ring is
/// not at its start, and then waits for every range of the current lap).
void OverwriteWholeRing(Metal::StreamBuffer& buffer) {
    const u32 size = static_cast<u32>(buffer.Size());
    const auto [ptr, offset, wrapped] = buffer.Map(size, 16);
    REQUIRE(offset == 0);
    std::memset(ptr, GARBAGE, size);
    buffer.Commit(size);
}

/// cells x cells quads (triangle list), colored by position (or a single gray when `gray`),
/// drawn `repeats` times through an index buffer: 6 * cells^2 vertices, 6 * cells^2 * repeats
/// indices.
VertexArrayDraw IndexedGrid(u32 cells, u32 repeats, bool gray = false) {
    VertexArrayDraw draw;
    const float step = 2.f / static_cast<float>(cells);
    for (u32 j = 0; j < cells; ++j) {
        for (u32 i = 0; i < cells; ++i) {
            const float x0 = -1.f + step * i;
            const float y0 = -1.f + step * j;
            const float x1 = x0 + step;
            const float y1 = y0 + step;
            const Common::Vec4f color =
                gray ? Common::Vec4f{0.5f, 0.5f, 0.5f, 1.f}
                     : Common::Vec4f{static_cast<float>(i) / cells, static_cast<float>(j) / cells,
                                     static_cast<float>((i + j) % 2), 1.f};
            for (const auto [x, y] : {std::pair{x0, y0}, {x1, y0}, {x1, y1}, {x0, y0}, {x1, y1},
                                      {x0, y1}}) {
                PushVertex(draw, {x, y, -0.5f, 1.f}, color);
            }
        }
    }
    const u32 vertex_count = 6 * cells * cells;
    for (u32 r = 0; r < repeats; ++r) {
        for (u32 v = 0; v < vertex_count; ++v) {
            draw.indices.push_back(static_cast<u16>(v));
        }
    }
    return draw;
}

/// Fog LUT: 128 entries, value 0.0.11 in bits 13-23, signed difference 1.1.11 in bits 0-12.
std::vector<u32> FogLut() {
    std::vector<u32> entries(128);
    const auto f = [](float x) { return std::clamp(1.f - x * x, 0.f, 1.f); };
    for (u32 i = 0; i < 128; ++i) {
        const float v = f(i / 128.f);
        const float next = f((i + 1) / 128.f);
        const u32 value = static_cast<u32>(std::lround(v * 2047.f));
        const s32 diff = static_cast<s32>(std::lround((next - v) * 2047.f));
        entries[i] = (value << 13) | (static_cast<u32>(diff) & 0x1FFF);
    }
    return entries;
}

} // Anonymous namespace

TEST_CASE("Stream buffer wraps between the vertex arrays and the indices of a draw",
          "[metal][t10]") {
    REQUIRE_METAL_DEVICE();
    const FramebufferSetup fb{};
    // 96 vertices of 2 attributes (16 bytes each): 3072 bytes of vertex arrays. 768 indices,
    // uploaded as u32: 3072 bytes. The ring is left with room for the vertex arrays (and small
    // fixed attributes) but not for the indices.
    const VertexArrayDraw draw = IndexedGrid(4, 8);
    // Same layout and pipelines, different colors: a lost or corrupted measured draw cannot
    // leave a correct-looking framebuffer behind.
    const VertexArrayDraw warm_up = IndexedGrid(4, 8, true);
    constexpr u32 REMAINING = 3072 + 512;
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        const auto shader = PassthroughVertexShader(2);
        const auto outputs = DefaultOutputMaps(2);
        const auto draw_once = [&](const VertexArrayDraw& d) {
            RegWriter writer{env};
            SetupDefaultState(writer.Regs(), fb);
            writer.Commit();
            DrawVertexArrays(env, writer, shader, d, outputs);
        };
        // Warm up: framebuffer surfaces and pipelines exist before the measured draw, so that
        // nothing else submits the tick in the middle of it.
        draw_once(warm_up);
        if (!backend.IsMetal()) {
            draw_once(draw);
            return;
        }
        auto& metal = static_cast<MetalBackend&>(backend);
        auto& rasterizer = metal.MetalRasterizer();
        auto& scheduler = metal.Scheduler();
        Metal::StreamBuffer& stream = rasterizer.GetStreamBufferForTest();
        scheduler.Finish();
        StartLapWithRemaining(stream, REMAINING);

        const u64 accelerated_before = rasterizer.GetAcceleratedDrawCount();
        const u64 tick_before = scheduler.CurrentTick();
        draw_once(draw);
        {
            INFO("the draw must use the hardware vertex shader path");
            REQUIRE(rasterizer.GetAcceleratedDrawCount() == accelerated_before + 1);
        }
        {
            INFO("the draw must have wrapped the ring and submitted the tick exactly once");
            REQUIRE(scheduler.CurrentTick() == tick_before + 1);
        }
        // The draw is recorded but not committed yet: whatever the ring hands out now must not
        // be memory the draw reads.
        OverwriteRestOfRing(stream);
    };
    CheckFramebufferScenario(CurrentTestName(), fb, scenario, {2, 0.015});
}

TEST_CASE("Stream buffer wraps after the LUTs of a draw were uploaded", "[metal][t10]") {
    REQUIRE_METAL_DEVICE();
    const FramebufferSetup fb{};
    const std::vector<u32> fog_lut = FogLut();
    const std::vector<Pica::OutputVertex> quad{
        MakeVertex(-1.f, -1.f, -0.05f, {1.f, 0.f, 0.f, 1.f}, {0.f, 0.f}, 0.5f),
        MakeVertex(1.f, -1.f, -0.95f, {0.f, 1.f, 0.f, 1.f}, {0.f, 0.f}, 1.f),
        MakeVertex(1.f, 1.f, -0.6f, {0.f, 0.f, 1.f, 1.f}, {0.f, 0.f}, 0.8f),
        MakeVertex(-1.f, -1.f, -0.05f, {1.f, 0.f, 0.f, 1.f}, {0.f, 0.f}, 0.5f),
        MakeVertex(1.f, 1.f, -0.6f, {0.f, 0.f, 1.f, 1.f}, {0.f, 0.f}, 0.8f),
        MakeVertex(-1.f, 1.f, -0.3f, {1.f, 1.f, 1.f, 1.f}, {0.f, 0.f}, 0.6f),
    };
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        // The warm-up draw uses another fog color (a uniform: same pipelines), so that a lost
        // measured draw cannot leave a correct-looking framebuffer behind.
        const auto draw_once = [&](u8 fog_red) {
            {
                RegWriter writer{env};
                writer.UploadFogLut(fog_lut);
            }
            DrawWithDefaultState(env, backend, fb, quad, [fog_red](Pica::RegsInternal& regs) {
                regs.texturing.fog_mode.Assign(TexturingRegs::FogMode::Fog);
                regs.texturing.fog_color.r.Assign(fog_red);
                regs.texturing.fog_color.g.Assign(0x90);
                regs.texturing.fog_color.b.Assign(0xA0);
            });
        };
        draw_once(0x10);
        if (!backend.IsMetal()) {
            draw_once(0x80);
            return;
        }
        auto& metal = static_cast<MetalBackend&>(backend);
        auto& rasterizer = metal.MetalRasterizer();
        auto& scheduler = metal.Scheduler();
        scheduler.Finish();
        // Software vertex path: one vertex mapping, larger than 16 bytes, made after the LUT
        // upload. It wraps and submits the tick the LUTs were uploaded in.
        StartLapWithRemaining(rasterizer.GetStreamBufferForTest(), 16);

        const u64 tick_before = scheduler.CurrentTick();
        draw_once(0x80);
        {
            INFO("the draw must have wrapped the ring and submitted the tick exactly once");
            REQUIRE(scheduler.CurrentTick() == tick_before + 1);
        }
        // The draw is recorded but not committed yet: the LUT ring must not hand out the LUT
        // data the draw reads before the draw has executed.
        OverwriteWholeRing(rasterizer.GetLightingFogLutBufferForTest());
    };
    CheckFramebufferScenario(CurrentTestName(), fb, scenario, {2, 0.}, nullptr, 74);
}
