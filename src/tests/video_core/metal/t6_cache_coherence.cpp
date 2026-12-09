// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// T6: rasterizer cache coherence between GPU rendering, transfers and CPU memory accesses.
// Agent D. Cases tagged [tex] also need basic texture sampling (texture unit 0, nearest
// filtering, TEV stage 0 = texture); they gate Agent E if Agent D has not implemented it.
//
// All draws are flat colored and pixel aligned (or sample a texture with nearest filtering at
// texel centers), so every comparison is exact.

#include <cstring>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <fmt/format.h>

#include "tests/video_core/metal/harness.h"

using namespace MetalTest;
using Pica::FramebufferRegs;
using TextureFormat = Pica::TexturingRegs::TextureFormat;
using CompareFunc = FramebufferRegs::CompareFunc;

namespace {

constexpr Tolerance EXACT{0, 0.};
/// Flat depth: the software rasterizer's (z*w0 + z*w1 + z*w2) / wsum is not exactly z, so its
/// truncation to D24 is off by one on some pixels.
constexpr Tolerance FLAT_DEPTH{1, 0.};

void DepthTest(Pica::RegsInternal& regs, CompareFunc func) {
    auto& om = regs.framebuffer.output_merger;
    om.depth_test_enable.Assign(1);
    om.depth_test_func.Assign(func);
    om.depth_write_enable.Assign(1);
}

/// A pattern of flat 8x8-aligned blocks (exact under any resolution scale).
void DrawBlocks(EmuEnv& env, Backend& backend, const FramebufferSetup& fb, u32 seed,
                const StateTweak& tweak = {}, u32 depth_steps = 1000) {
    std::vector<Pica::OutputVertex> vertices;
    for (u32 by = 0; by < fb.height / 8; ++by) {
        for (u32 bx = 0; bx < fb.width / 8; ++bx) {
            const u32 h = (bx * 73856093u) ^ (by * 19349663u) ^ (seed * 83492791u);
            if (h % 3 == 0) {
                continue;
            }
            const Common::Vec4f color{(h & 0xFF) / 255.f, ((h >> 8) & 0xFF) / 255.f,
                                      ((h >> 16) & 0xFF) / 255.f, ((h >> 24) & 0xFF) / 255.f};
            const float z = -static_cast<float>((h >> 4) % depth_steps) / depth_steps;
            const auto rect = PixelRect(fb, bx * 8, by * 8, bx * 8 + 8, by * 8 + 8, color, z);
            vertices.insert(vertices.end(), rect.begin(), rect.end());
        }
    }
    DrawWithDefaultState(env, backend, fb, vertices, tweak);
}

Pica::MemoryFillConfig MakeFill(PAddr start, u32 size, u32 value, u32 bits) {
    Pica::MemoryFillConfig config{};
    config.address_start = start >> 3;
    config.address_end = (start + size) >> 3;
    config.value_32bit = value;
    config.fill_24bit.Assign(bits == 24);
    config.fill_32bit.Assign(bits == 32);
    config.trigger.Assign(1);
    return config;
}

void CheckRegionsEqual(const DualResult& result, std::span<const Region> regions,
                       std::span<const FramebufferSetup> fbs, std::string_view variant = "") {
    for (std::size_t i = 0; i < regions.size(); ++i) {
        INFO("region " << i);
        CHECK_BYTES_EQUAL(result.software[i], result.metal[i]);
        if ((OracleOnly() || result.software[i] != result.metal[i]) && i < fbs.size()) {
            const auto& fb = fbs[i];
            const auto format = ToPixelFormat(fb.color_format);
            DumpImages(fmt::format("{}{}_{}", CurrentTestName(), variant, i),
                       DecodeColorBuffer(result.software[i], fb.width, fb.height, format),
                       DecodeColorBuffer(result.metal[i], fb.width, fb.height, format));
        }
    }
}

} // Anonymous namespace

TEST_CASE("Memory fill clears, then draws test against the cleared depth", "[metal][t6]") {
    REQUIRE_METAL_DEVICE();
    const FramebufferSetup fb{};
    const Tolerance depth_tolerance = FLAT_DEPTH;
    CheckFramebufferScenario(CurrentTestName(), fb,
                             [&](EmuEnv& env, Backend& backend) {
                                 // Game-style clear: color 0x204060FF, depth 1.0 / stencil 0.
                                 backend.MemoryFill(
                                     MakeFill(fb.color_addr, fb.ColorSize(), 0x204060FF, 32));
                                 backend.MemoryFill(
                                     MakeFill(fb.depth_addr, fb.DepthSize(), 0x00FFFFFF, 32));
                                 DrawBlocks(env, backend, fb, 1, [](Pica::RegsInternal& regs) {
                                     DepthTest(regs, CompareFunc::LessThan);
                                 });
                                 DrawBlocks(env, backend, fb, 2, [](Pica::RegsInternal& regs) {
                                     DepthTest(regs, CompareFunc::LessThan);
                                 });
                             },
                             EXACT, &depth_tolerance, 21);
}

TEST_CASE("Rendered frame is display-transferred to a linear screen buffer", "[metal][t6]") {
    REQUIRE_METAL_DEVICE();
    const auto out_format =
        GENERATE(Pica::PixelFormat::RGBA8, Pica::PixelFormat::RGB8, Pica::PixelFormat::RGB565);
    INFO("output format " << static_cast<u32>(out_format));
    FramebufferSetup fb{};
    fb.width = 240;
    fb.height = 400;
    constexpr PAddr SCREEN_ADDR = 0x18400000;
    const u32 out_size = fb.width * fb.height * Pica::BytesPerPixel(out_format);

    Pica::DisplayTransferConfig config{};
    config.input_address = fb.color_addr >> 3;
    config.output_address = SCREEN_ADDR >> 3;
    config.input_width.Assign(fb.width);
    config.input_height.Assign(fb.height);
    config.output_width.Assign(fb.width);
    config.output_height.Assign(fb.height);
    config.input_format.Assign(Pica::PixelFormat::RGBA8);
    config.output_format.Assign(out_format);
    config.input_linear.Assign(0);
    config.dont_swizzle.Assign(0); // tiled -> linear
    config.flip_vertically.Assign(0);
    config.scaling.Assign(Pica::DisplayTransferConfig::NoScale);
    config.trigger.Assign(1);

    bool metal_accelerated = false;
    const std::array<Region, 1> regions{{{SCREEN_ADDR, out_size}}};
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        DrawBlocks(env, backend, fb, 3);
        const bool accelerated = backend.DisplayTransfer(config);
        if (backend.IsMetal()) {
            metal_accelerated = accelerated;
        }
        // Next frame renders into the same framebuffer and is transferred again.
        DrawBlocks(env, backend, fb, 4);
        backend.DisplayTransfer(config);
    };
    const auto result = RunBoth(scenario, regions, 22);
    if (!OracleOnly()) {
        CHECK(metal_accelerated);
    }
    const Image expected = DecodeLinear(result.software[0], fb.width, fb.height, out_format);
    const Image actual = DecodeLinear(result.metal[0], fb.width, fb.height, out_format);
    const auto compare = CompareImages(expected, actual, 0);
    INFO(compare.Describe());
    CHECK(compare.Passed(EXACT));
    if (!compare.Passed(EXACT)) {
        DumpImages(fmt::format("{}_{}", CurrentTestName(), static_cast<u32>(out_format)),
                   expected, actual);
    }
}

TEST_CASE("Partial flush exposes only rendered data in the flushed range", "[metal][t6]") {
    REQUIRE_METAL_DEVICE();
    const FramebufferSetup fb{};
    // Tile rows 2..4 of the color buffer.
    const u32 row_bytes = fb.width * 8 * 4;
    const u32 offset = 2 * row_bytes;
    const u32 size = 3 * row_bytes;
    std::array<std::vector<u8>, 2> captured; // [0] software, [1] metal
    const std::array<Region, 1> regions{{{fb.color_addr, fb.ColorSize()}}};
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        DrawBlocks(env, backend, fb, 5);
        backend.Rasterizer().FlushRegion(fb.color_addr + offset, size);
        // Read memory right away, before the harness flushes everything.
        const auto memory = env.Phys(fb.color_addr, fb.ColorSize());
        captured[backend.IsMetal() ? 1 : 0].assign(memory.begin(), memory.end());
    };
    const auto result = RunBoth(scenario, regions, 23);
    if (OracleOnly()) {
        return;
    }
    const auto& sw = captured[0];
    const auto& mtl = captured[1];
    REQUIRE(sw.size() == mtl.size());
    // The flushed range must hold the rendered data.
    CHECK(std::equal(sw.begin() + offset, sw.begin() + offset + size, mtl.begin() + offset));
    // After the final flush everything matches.
    CHECK_BYTES_EQUAL(result.software[0], result.metal[0]);
}

TEST_CASE("CPU writes into the depth buffer between draws", "[metal][t6]") {
    REQUIRE_METAL_DEVICE();
    const FramebufferSetup fb{};
    const Tolerance depth_tolerance = FLAT_DEPTH;
    CheckFramebufferScenario(
        CurrentTestName(), fb,
        [&](EmuEnv& env, Backend& backend) {
            backend.MemoryFill(MakeFill(fb.depth_addr, fb.DepthSize(), 0x00FFFFFF, 32));
            DrawBlocks(env, backend, fb, 6, [](Pica::RegsInternal& regs) {
                DepthTest(regs, CompareFunc::Always);
            });
            // The CPU overwrites the middle third of the depth buffer with depth 0x000100 and
            // stencil 0x42 (e.g. a game resetting part of the buffer by hand).
            backend.Rasterizer().FlushRegion(fb.depth_addr, fb.DepthSize());
            auto memory = env.Phys(fb.depth_addr, fb.DepthSize());
            const u32 third = fb.DepthSize() / 3 / 4 * 4;
            for (u32 i = third; i < 2 * third; i += 4) {
                memory[i + 0] = 0x00;
                memory[i + 1] = 0x01;
                memory[i + 2] = 0x00;
                memory[i + 3] = 0x42;
            }
            backend.Rasterizer().InvalidateRegion(fb.depth_addr + third, third);
            DrawWithDefaultState(env, backend, fb,
                                 FullScreenQuad({1.f, 1.f, 1.f, 1.f}, -0.5f),
                                 [](Pica::RegsInternal& regs) {
                                     DepthTest(regs, CompareFunc::GreaterThan);
                                 });
        },
        EXACT, &depth_tolerance, 24);
}

TEST_CASE("Framebuffer memory reused with a different format", "[metal][t6]") {
    REQUIRE_METAL_DEVICE();
    // Frame 1: 64x64 RGBA8. Frame 2: the same bytes used as a 64x128 RGB565 framebuffer, only
    // partly redrawn, so the rest must come from the RGBA8 rendering reinterpreted as bytes.
    FramebufferSetup first{};
    FramebufferSetup second{};
    second.height = 128;
    second.color_format = FramebufferRegs::ColorFormat::RGB565;
    REQUIRE(first.ColorSize() == second.ColorSize());
    const std::array<Region, 1> regions{{{first.color_addr, first.ColorSize()}}};
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        DrawBlocks(env, backend, first, 7);
        DrawWithDefaultState(env, backend, second,
                             PixelRect(second, 8, 40, 56, 88, {0.f, 1.f, 128.f / 255.f, 1.f}));
    };
    const auto result = RunBoth(scenario, regions, 25);
    const std::array<FramebufferSetup, 1> fbs{second};
    CheckRegionsEqual(result, regions, fbs);
}

TEST_CASE("Render to texture, then sample it", "[metal][t6][tex]") {
    REQUIRE_METAL_DEVICE();
    const u32 factor = GENERATE(1u, 2u);
    INFO("resolution factor " << factor);
    FramebufferSetup target{};
    target.color_addr = 0x18300000;
    target.depth_addr = 0x18340000;
    const FramebufferSetup fb{};
    const std::array<Region, 1> regions{{{fb.color_addr, fb.ColorSize()}}};
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        DrawBlocks(env, backend, target, 8);
        // Second pass: draw the rendered texture over the screen, mirrored horizontally.
        auto quad = FullScreenQuad({1.f, 1.f, 1.f, 1.f});
        for (auto& v : quad) {
            v.tc0.x = Pica::f24::FromFloat32(1.f - v.tc0.x.ToFloat32());
        }
        DrawWithDefaultState(env, backend, fb, quad, [&](Pica::RegsInternal& regs) {
            SetupTexture0(regs, target.color_addr, target.width, target.height,
                          TextureFormat::RGBA8);
        });
        // Third pass: draw into the texture again and sample it once more (must not use a
        // stale copy).
        DrawWithDefaultState(env, backend, target,
                             PixelRect(target, 0, 0, 32, 32, {1.f, 0.f, 0.f, 1.f}));
        DrawWithDefaultState(env, backend, fb, PixelRect(fb, 0, 0, 32, 64, {1.f, 1.f, 1.f, 1.f}),
                             [&](Pica::RegsInternal& regs) {
                                 SetupTexture0(regs, target.color_addr, target.width,
                                               target.height, TextureFormat::RGBA8);
                             });
    };
    const auto result = RunBoth(scenario, regions, 26, factor);
    const std::array<FramebufferSetup, 1> fbs{fb};
    CheckRegionsEqual(result, regions, fbs, fmt::format("_x{}", factor));
}

TEST_CASE("Texture copy of a rendered framebuffer, then sample the copy", "[metal][t6][tex]") {
    REQUIRE_METAL_DEVICE();
    FramebufferSetup target{};
    target.color_addr = 0x18300000;
    target.depth_addr = 0x18340000;
    constexpr PAddr COPY_ADDR = 0x18380000;
    const FramebufferSetup fb{};
    const std::array<Region, 1> regions{{{fb.color_addr, fb.ColorSize()}}};

    Pica::DisplayTransferConfig copy{};
    copy.input_address = target.color_addr >> 3;
    copy.output_address = COPY_ADDR >> 3;
    copy.is_texture_copy.Assign(1);
    copy.texture_copy.size = target.ColorSize();
    copy.texture_copy.input_width.Assign(0);
    copy.texture_copy.input_gap.Assign(0);
    copy.texture_copy.output_width.Assign(0);
    copy.texture_copy.output_gap.Assign(0);
    copy.trigger.Assign(1);

    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        DrawBlocks(env, backend, target, 9);
        backend.TextureCopy(copy);
        // Overwrite the original so sampling the copy is distinguishable.
        DrawWithDefaultState(env, backend, target,
                             FullScreenQuad({0.f, 0.f, 0.f, 1.f}));
        DrawWithDefaultState(env, backend, fb, FullScreenQuad({1.f, 1.f, 1.f, 1.f}),
                             [&](Pica::RegsInternal& regs) {
                                 SetupTexture0(regs, COPY_ADDR, target.width, target.height,
                                               TextureFormat::RGBA8);
                             });
    };
    const auto result = RunBoth(scenario, regions, 27);
    const std::array<FramebufferSetup, 1> fbs{fb};
    CheckRegionsEqual(result, regions, fbs);
}

TEST_CASE("CPU updates a texture between draws", "[metal][t6][tex]") {
    REQUIRE_METAL_DEVICE();
    const TextureFormat format =
        GENERATE(TextureFormat::RGBA8, TextureFormat::RGB565, TextureFormat::RGBA4);
    INFO("format " << static_cast<u32>(format));
    constexpr PAddr TEXTURE_ADDR = 0x18300000;
    constexpr u32 SIZE = 32;
    const u32 bytes = SIZE * SIZE * Pica::TexturingRegs::NibblesPerPixel(format) / 2;
    const FramebufferSetup fb{};
    const std::array<Region, 1> regions{{{fb.color_addr, fb.ColorSize()}}};
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        const auto bind = [&](Pica::RegsInternal& regs) {
            SetupTexture0(regs, TEXTURE_ADDR, SIZE, SIZE, format);
        };
        // Left half samples the seeded texture.
        DrawWithDefaultState(env, backend, fb, PixelRect(fb, 0, 0, 32, 64, {1.f, 1.f, 1.f, 1.f}),
                             bind);
        // The CPU rewrites the texture (as a game streaming new texture data would).
        auto memory = env.Phys(TEXTURE_ADDR, bytes);
        for (u32 i = 0; i < bytes; ++i) {
            memory[i] = static_cast<u8>(i * 13 + 5);
        }
        backend.Rasterizer().InvalidateRegion(TEXTURE_ADDR, bytes);
        // Right half must sample the new contents.
        DrawWithDefaultState(env, backend, fb,
                             PixelRect(fb, 32, 0, 64, 64, {1.f, 1.f, 1.f, 1.f}), bind);
    };
    const auto result = RunBoth(scenario, regions, 28);
    const std::array<FramebufferSetup, 1> fbs{fb};
    CheckRegionsEqual(result, regions, fbs, fmt::format("_fmt{}", static_cast<u32>(format)));
}

TEST_CASE("Depth buffer sampled as a color texture", "[metal][t6][tex]") {
    REQUIRE_METAL_DEVICE();
    // Some games read back D24S8 depth through an RGBA8 texture (the cache reinterprets it).
    FramebufferSetup target{};
    target.color_addr = 0x18300000;
    target.depth_addr = 0x18340000;
    const FramebufferSetup fb{};
    const std::array<Region, 1> regions{{{fb.color_addr, fb.ColorSize()}}};
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        backend.MemoryFill(MakeFill(target.depth_addr, target.DepthSize(), 0x00FFFFFF, 32));
        // Depths in steps of 1/4: the depth bytes are sampled as color, so even the software
        // rasterizer's 1 LSB float noise on other flat depths would show.
        DrawBlocks(
            env, backend, target, 10,
            [](Pica::RegsInternal& regs) {
                DepthTest(regs, CompareFunc::Always);
                auto& st = regs.framebuffer.output_merger.stencil_test;
                st.enable.Assign(1);
                st.func.Assign(CompareFunc::Always);
                st.reference_value.Assign(0xA5);
                st.write_mask.Assign(0xFF);
                st.action_depth_pass.Assign(FramebufferRegs::StencilAction::Replace);
            },
            4);
        DrawWithDefaultState(env, backend, fb, FullScreenQuad({1.f, 1.f, 1.f, 1.f}),
                             [&](Pica::RegsInternal& regs) {
                                 SetupTexture0(regs, target.depth_addr, target.width,
                                               target.height, TextureFormat::RGBA8);
                             });
    };
    const auto result = RunBoth(scenario, regions, 29);
    const std::array<FramebufferSetup, 1> fbs{fb};
    CheckRegionsEqual(result, regions, fbs);
}
