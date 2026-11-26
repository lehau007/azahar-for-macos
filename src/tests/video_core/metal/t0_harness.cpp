// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// T0: harness self-tests. These run on the software backend only and must pass before any
// Metal test result is meaningful.

#include <catch2/catch_test_macros.hpp>

#include "tests/video_core/metal/harness.h"
#include "video_core/pica_types.h"

using namespace MetalTest;
using Pica::FramebufferRegs;

TEST_CASE("ToF24 round trips representable values", "[metal][t0]") {
    for (const float value : {0.f, 1.f, -1.f, 0.5f, -0.25f, 2.f, 32.f, 200.f, 400.f}) {
        CHECK(Pica::f24::FromRaw(ToF24(value)).ToFloat32() == value);
    }
}

TEST_CASE("Software backend is deterministic", "[metal][t0]") {
    const FramebufferSetup fb{};
    const std::array<Region, 2> regions{{{fb.color_addr, fb.ColorSize()},
                                         {fb.depth_addr, fb.DepthSize()}}};
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        const std::array vertices{
            MakeVertex(-0.9f, -0.8f, -0.2f, {1.f, 0.f, 0.f, 1.f}),
            MakeVertex(0.7f, -0.6f, -0.5f, {0.f, 1.f, 0.f, 0.5f}),
            MakeVertex(0.1f, 0.9f, -0.9f, {0.f, 0.f, 1.f, 0.f}),
        };
        DrawWithDefaultState(env, backend, fb, vertices, [](Pica::RegsInternal& regs) {
            regs.framebuffer.output_merger.depth_write_enable.Assign(1);
        });
    };
    const auto result = RunSoftwareTwice(scenario, regions);
    CHECK_BYTES_EQUAL(result.software, result.metal);
}

TEST_CASE("Software full screen quad fills every pixel", "[metal][t0]") {
    const FramebufferSetup fb{};
    const std::array<Region, 1> regions{{{fb.color_addr, fb.ColorSize()}}};
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        DrawWithDefaultState(env, backend, fb, FullScreenQuad({1.f, 0.f, 0.f, 1.f}));
    };
    const auto result = RunSoftwareTwice(scenario, regions);
    const Image image = DecodeColorBuffer(result.software[0], fb.width, fb.height,
                                          VideoCore::PixelFormat::RGBA8);
    u32 wrong = 0;
    for (u32 y = 0; y < fb.height; ++y) {
        for (u32 x = 0; x < fb.width; ++x) {
            wrong += image.At(x, y) != Common::Vec4<u8>{255, 0, 0, 255};
        }
    }
    CHECK(wrong == 0);
}

TEST_CASE("Software triangle leaves pixels outside it untouched", "[metal][t0]") {
    const FramebufferSetup fb{};
    const std::array<Region, 1> regions{{{fb.color_addr, fb.ColorSize()}}};
    std::vector<u8> seeded;
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        const auto before = env.Phys(fb.color_addr, fb.ColorSize());
        seeded.assign(before.begin(), before.end());
        // Lower-left half of the screen only.
        const std::array vertices{
            MakeVertex(-1.f, -1.f, -0.5f, {0.f, 1.f, 0.f, 1.f}),
            MakeVertex(1.f, -1.f, -0.5f, {0.f, 1.f, 0.f, 1.f}),
            MakeVertex(-1.f, 1.f, -0.5f, {0.f, 1.f, 0.f, 1.f}),
        };
        DrawWithDefaultState(env, backend, fb, vertices);
    };
    const auto result = RunSoftwareTwice(scenario, regions);
    const Image before =
        DecodeColorBuffer(seeded, fb.width, fb.height, VideoCore::PixelFormat::RGBA8);
    const Image after = DecodeColorBuffer(result.software[0], fb.width, fb.height,
                                          VideoCore::PixelFormat::RGBA8);
    u32 changed = 0;
    u32 green = 0;
    for (u32 y = 0; y < fb.height; ++y) {
        for (u32 x = 0; x < fb.width; ++x) {
            if (after.At(x, y) != before.At(x, y)) {
                ++changed;
            }
            green += after.At(x, y) == Common::Vec4<u8>{0, 255, 0, 255};
        }
    }
    const u32 total = fb.width * fb.height;
    // Roughly half of the pixels are covered; the rest must keep the seeded content.
    CHECK(changed == green);
    CHECK(changed > total * 2 / 5);
    CHECK(changed < total * 3 / 5);
}

TEST_CASE("Software depth write produces the expected value", "[metal][t0]") {
    const FramebufferSetup fb{};
    const std::array<Region, 1> regions{{{fb.depth_addr, fb.DepthSize()}}};
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        DrawWithDefaultState(env, backend, fb, FullScreenQuad({1.f, 1.f, 1.f, 1.f}, -0.5f),
                             [](Pica::RegsInternal& regs) {
                                 auto& om = regs.framebuffer.output_merger;
                                 om.depth_write_enable.Assign(1);
                                 om.depth_test_enable.Assign(1);
                                 om.depth_test_func.Assign(FramebufferRegs::CompareFunc::Always);
                             });
    };
    const auto result = RunSoftwareTwice(scenario, regions);
    const Image depth = DecodeDepthBuffer(result.software[0], fb.width, fb.height,
                                          VideoCore::PixelFormat::D24S8);
    // depth = -z/w = 0.5 -> 0x7FFFFF, top byte 0x7F. Stencil untouched is seeded noise, so only
    // RGB is checked.
    u32 wrong = 0;
    for (u32 y = 0; y < fb.height; ++y) {
        for (u32 x = 0; x < fb.width; ++x) {
            const auto px = depth.At(x, y);
            wrong += px.r() < 0x7E || px.r() > 0x80;
        }
    }
    CHECK(wrong == 0);
}

TEST_CASE("Image comparison detects differences", "[metal][t0]") {
    Image a{4, 4, std::vector<u8>(64, 100)};
    Image b = a;
    CHECK(CompareImages(a, b, 0).mismatched_pixels == 0);
    b.rgba[4 * 5 + 2] = 103; // pixel (1, 1), blue channel
    const auto r = CompareImages(a, b, 2);
    CHECK(r.mismatched_pixels == 1);
    CHECK(r.worst_delta == 3);
    CHECK(r.first_x == 1);
    CHECK(r.first_y == 1);
    CHECK(r.Passed({.max_channel_delta = 2, .max_mismatch_fraction = 1.0 / 16}));
    CHECK_FALSE(r.Passed({.max_channel_delta = 2, .max_mismatch_fraction = 0.0}));
    CHECK(CompareImages(a, b, 3).mismatched_pixels == 0);
}

TEST_CASE("Software memory fill writes the fill value", "[metal][t0]") {
    constexpr PAddr addr = 0x18200000;
    constexpr u32 size = 0x1000;
    const std::array<Region, 1> regions{{{addr, size}}};
    const auto scenario = [&](EmuEnv&, Backend& backend) {
        Pica::MemoryFillConfig config{};
        config.address_start = addr >> 3;
        config.address_end = (addr + size) >> 3;
        config.value_32bit = 0xDEADBEEF;
        config.fill_32bit.Assign(1);
        config.trigger.Assign(1);
        CHECK_FALSE(backend.MemoryFill(config)); // software never accelerates
    };
    const auto result = RunSoftwareTwice(scenario, regions);
    u32 wrong = 0;
    for (u32 i = 0; i < size; i += 4) {
        u32 word;
        std::memcpy(&word, result.software[0].data() + i, 4);
        wrong += word != 0xDEADBEEF;
    }
    CHECK(wrong == 0);
}

namespace {

/// Runs one PICA pipeline draw on the software backend and returns the decoded color buffer.
Image SoftwarePipelineDraw(const FramebufferSetup& fb, const VertexShaderBinary& shader,
                           const VertexArrayDraw& draw, std::span<const Common::Vec4f> uniforms) {
    const std::array<Region, 1> regions{{{fb.color_addr, fb.ColorSize()}}};
    const auto scenario = [&](EmuEnv& env, Backend& backend) {
        RegWriter writer{env};
        SetupDefaultState(writer.Regs(), fb);
        writer.Commit();
        if (!uniforms.empty()) {
            writer.UploadVertexUniforms(0, uniforms);
        }
        DrawVertexArrays(env, writer, shader, draw, DefaultOutputMaps(draw.num_attributes));
    };
    const auto result = RunSoftwareTwice(scenario, regions);
    CHECK_BYTES_EQUAL(result.software, result.metal);
    return DecodeColorBuffer(result.software[0], fb.width, fb.height,
                             VideoCore::PixelFormat::RGBA8);
}

u32 CountColor(const Image& image, Common::Vec4<u8> color) {
    u32 count = 0;
    for (u32 y = 0; y < image.height; ++y) {
        for (u32 x = 0; x < image.width; ++x) {
            count += image.At(x, y) == color;
        }
    }
    return count;
}

} // Anonymous namespace

TEST_CASE("Software pipeline draw: passthrough shader, list and indexed", "[metal][t0]") {
    const FramebufferSetup fb{};
    VertexArrayDraw draw;
    for (const auto [x, y] : {std::pair{-1.f, -1.f}, {1.f, -1.f}, {1.f, 1.f}, {-1.f, -1.f},
                              {1.f, 1.f}, {-1.f, 1.f}}) {
        PushVertex(draw, {x, y, -0.5f, 1.f}, {0.f, 1.f, 0.f, 1.f});
    }
    const auto full = SoftwarePipelineDraw(fb, PassthroughVertexShader(2), draw, {});
    CHECK(CountColor(full, {0, 255, 0, 255}) == fb.width * fb.height);

    // Same quad through 4 vertices + u8 indices.
    VertexArrayDraw indexed;
    for (const auto [x, y] : {std::pair{-1.f, -1.f}, {1.f, -1.f}, {1.f, 1.f}, {-1.f, 1.f}}) {
        PushVertex(indexed, {x, y, -0.5f, 1.f}, {1.f, 0.f, 1.f, 1.f});
    }
    indexed.indices = {0, 1, 2, 0, 2, 3};
    indexed.short_indices = false;
    const auto by_index = SoftwarePipelineDraw(fb, PassthroughVertexShader(2), indexed, {});
    CHECK(CountColor(by_index, {255, 0, 255, 255}) == fb.width * fb.height);
}

TEST_CASE("Software pipeline draw: fan and vertex offset", "[metal][t0]") {
    const FramebufferSetup fb{};
    VertexArrayDraw fan;
    fan.topology = Pica::PipelineRegs::TriangleTopology::Fan;
    // Two junk vertices skipped by vertex_offset, then a full-screen fan.
    for (const auto [x, y] : {std::pair{0.f, 0.f}, {0.f, 0.f}, {-1.f, -1.f}, {1.f, -1.f},
                              {1.f, 1.f}, {-1.f, 1.f}}) {
        PushVertex(fan, {x, y, -0.5f, 1.f}, {0.f, 0.f, 1.f, 1.f});
    }
    fan.vertex_offset = 2;
    const auto image = SoftwarePipelineDraw(fb, PassthroughVertexShader(2), fan, {});
    CHECK(CountColor(image, {0, 0, 255, 255}) == fb.width * fb.height);
}

TEST_CASE("Software pipeline draw: matrix shader reads uniforms", "[metal][t0]") {
    const FramebufferSetup fb{};
    VertexArrayDraw draw;
    // A full-screen quad scaled by 0.5 in x and shifted right by 0.5 covers the right half.
    for (const auto [x, y] : {std::pair{-1.f, -1.f}, {1.f, -1.f}, {1.f, 1.f}, {-1.f, -1.f},
                              {1.f, 1.f}, {-1.f, 1.f}}) {
        PushVertex(draw, {x, y, -0.5f, 1.f}, {1.f, 1.f, 0.f, 1.f});
    }
    const std::array<Common::Vec4f, 4> m{{
        {0.5f, 0.f, 0.f, 0.5f},
        {0.f, 1.f, 0.f, 0.f},
        {0.f, 0.f, 1.f, 0.f},
        {0.f, 0.f, 0.f, 1.f},
    }};
    const auto image = SoftwarePipelineDraw(fb, MatrixVertexShader(), draw, m);
    CHECK(CountColor(image, {255, 255, 0, 255}) == fb.width * fb.height / 2);
    CHECK(image.At(fb.width - 1, 0) == Common::Vec4<u8>{255, 255, 0, 255});
}
