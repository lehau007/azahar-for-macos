// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// T3: memory fill, display transfer and texture copy (Agent B).
//
// Each case runs on the software blitter (oracle) and on Metal. For Metal the test also asserts
// that the accelerated path was taken where the Vulkan backend accelerates it, so a backend
// that always declines (and silently falls back to the CPU blitter) does not pass.

#include <cstring>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <fmt/format.h>

#include "tests/video_core/metal/harness.h"

using namespace MetalTest;
using VideoCore::PixelFormat;
using GpuFormat = Pica::PixelFormat;
using Config = Pica::DisplayTransferConfig;

namespace {

constexpr PAddr SRC_ADDR = 0x18000000;
constexpr PAddr DST_ADDR = 0x18200000;

PixelFormat ToSurfaceFormat(GpuFormat format) {
    return VideoCore::PixelFormatFromGPUPixelFormat(format);
}

std::string_view Name(GpuFormat format) {
    return VideoCore::PixelFormatAsString(ToSurfaceFormat(format));
}

/// Largest per-channel error (in 8-bit units) of one rounding step in the destination format.
u32 ConversionTolerance(GpuFormat format) {
    switch (format) {
    case GpuFormat::RGB565:
    case GpuFormat::RGB5A1:
        // 5-bit channels (6-bit green is finer). Reviewer: adjacent 5-bit codes expand to 8-bit
        // values 8 or 9 apart (255 / 31 = 8.2), so one step is up to 9, not 8.
        return 9;
    case GpuFormat::RGBA4:
        return 17;
    default:
        return 0;
    }
}

struct TransferCase {
    u32 in_width = 240;
    u32 in_height = 400;
    GpuFormat in_format = GpuFormat::RGBA8;
    GpuFormat out_format = GpuFormat::RGBA8;
    bool input_linear = false;
    bool dont_swizzle = false;
    bool flip = false;
    Config::ScalingMode scaling = Config::NoScale;
};

Config MakeDisplayTransfer(const TransferCase& c) {
    Config config{};
    config.input_address = SRC_ADDR >> 3;
    config.output_address = DST_ADDR >> 3;
    config.input_width.Assign(c.in_width);
    config.input_height.Assign(c.in_height);
    config.output_width.Assign(c.in_width);
    config.output_height.Assign(c.in_height);
    config.flip_vertically.Assign(c.flip);
    config.input_linear.Assign(c.input_linear);
    config.dont_swizzle.Assign(c.dont_swizzle);
    config.input_format.Assign(c.in_format);
    config.output_format.Assign(c.out_format);
    config.scaling.Assign(c.scaling);
    config.trigger.Assign(1);
    return config;
}

u32 OutWidth(const TransferCase& c) {
    return c.scaling != Config::NoScale ? c.in_width / 2 : c.in_width;
}

u32 OutHeight(const TransferCase& c) {
    return c.scaling == Config::ScaleXY ? c.in_height / 2 : c.in_height;
}

bool OutputTiled(const TransferCase& c) {
    return c.input_linear != c.dont_swizzle;
}

u32 OutSize(const TransferCase& c) {
    return OutWidth(c) * OutHeight(c) * Pica::BytesPerPixel(c.out_format);
}

Image DecodeOutput(std::span<const u8> data, const TransferCase& c) {
    if (OutputTiled(c)) {
        return DecodeColorBuffer(data, OutWidth(c), OutHeight(c), ToSurfaceFormat(c.out_format));
    }
    return DecodeLinear(data, OutWidth(c), OutHeight(c), c.out_format);
}

/// Runs a display transfer whose source is a GPU-owned surface (as after rendering).
void CheckDisplayTransfer(const TransferCase& c, u32 tolerance, u32 metal_resolution_factor = 1) {
    const Config config = MakeDisplayTransfer(c);
    const std::array<Region, 1> regions{{{DST_ADDR, OutSize(c)}}};
    bool metal_accelerated = false;

    const auto scenario = [&](EmuEnv&, Backend& backend) {
        const auto src = MakeSurfaceParams(SRC_ADDR, c.in_width, c.in_height,
                                           ToSurfaceFormat(c.in_format), !c.input_linear,
                                           metal_resolution_factor);
        backend.CacheSurface(src, true);
        const bool accelerated = backend.DisplayTransfer(config);
        if (backend.IsMetal()) {
            metal_accelerated = accelerated;
        }
    };
    const auto result = RunBoth(scenario, regions, 11, metal_resolution_factor);
    CHECK(metal_accelerated);

    const Image expected = DecodeOutput(result.software[0], c);
    const Image actual = DecodeOutput(result.metal[0], c);
    const auto cmp = CompareImages(expected, actual, tolerance);
    INFO(cmp.Describe());
    if (cmp.mismatched_pixels != 0) {
        DumpImages(CurrentTestName() + fmt::format("/{}_to_{}", Name(c.in_format), Name(c.out_format)),
                   expected, actual);
    }
    CHECK(cmp.mismatched_pixels == 0);
}

Pica::MemoryFillConfig MakeFill(PAddr start, PAddr end, u32 value, u32 bits) {
    Pica::MemoryFillConfig config{};
    config.address_start = start >> 3;
    config.address_end = end >> 3;
    config.value_32bit = value;
    config.fill_24bit.Assign(bits == 24);
    config.fill_32bit.Assign(bits == 32);
    config.trigger.Assign(1);
    return config;
}

} // Anonymous namespace

// ---------------------------------------------------------------------------------------------
// Memory fill
// ---------------------------------------------------------------------------------------------

TEST_CASE("Memory fill matches the software blitter", "[metal][t3]") {
    REQUIRE_METAL_DEVICE();
    const u32 bits = GENERATE(16u, 24u, 32u);
    INFO(bits << "-bit fill");

    constexpr u32 size = 240 * 400 * 4;
    const std::array<Region, 1> regions{{{DST_ADDR, size}}};
    bool metal_accelerated = false;
    const auto scenario = [&](EmuEnv&, Backend& backend) {
        const bool accelerated =
            backend.MemoryFill(MakeFill(DST_ADDR, DST_ADDR + size, 0x11223344, bits));
        if (backend.IsMetal()) {
            metal_accelerated = accelerated;
        }
    };
    const auto result = RunBoth(scenario, regions);
    CHECK(metal_accelerated);
    CHECK_BYTES_EQUAL(result.software[0], result.metal[0]);
}

TEST_CASE("Memory fill over a cached framebuffer clears it", "[metal][t3]") {
    REQUIRE_METAL_DEVICE();
    const auto [format, bits] = GENERATE(std::pair{PixelFormat::RGBA8, 32u},
                                         std::pair{PixelFormat::RGB8, 24u},
                                         std::pair{PixelFormat::RGB565, 16u},
                                         std::pair{PixelFormat::D24S8, 32u},
                                         std::pair{PixelFormat::D16, 16u});
    INFO(VideoCore::PixelFormatAsString(format));
    const u32 res_scale = GENERATE(1u, 2u);

    const auto params = MakeSurfaceParams(DST_ADDR, 240, 400, format, true, res_scale);
    const std::array<Region, 1> regions{{{params.addr, params.size}}};
    const auto scenario = [&](EmuEnv&, Backend& backend) {
        backend.CacheSurface(params, true);
        backend.MemoryFill(MakeFill(params.addr, params.end, 0xA5C3E1F0, bits));
        // Use the framebuffer again: the fill must be applied to the GPU surface
        // (TextureRuntime::ClearTexture) and later downloaded.
        backend.CacheSurface(params, true);
    };
    const auto result = RunBoth(scenario, regions, 12, res_scale);
    CHECK_BYTES_EQUAL(result.software[0], result.metal[0]);
}

TEST_CASE("Partial memory fill inside a cached framebuffer", "[metal][t3]") {
    REQUIRE_METAL_DEVICE();
    const auto params = MakeSurfaceParams(DST_ADDR, 64, 64, PixelFormat::RGBA8);
    // Fill tile rows 1..2 only.
    const u32 row = 64 * 8 * 4;
    const std::array<Region, 1> regions{{{params.addr, params.size}}};
    const auto scenario = [&](EmuEnv&, Backend& backend) {
        backend.CacheSurface(params, true);
        backend.MemoryFill(MakeFill(params.addr + row, params.addr + 3 * row, 0xFF00FF00, 32));
        backend.CacheSurface(params, true);
    };
    const auto result = RunBoth(scenario, regions, 13);
    CHECK_BYTES_EQUAL(result.software[0], result.metal[0]);
}

// ---------------------------------------------------------------------------------------------
// Display transfer
// ---------------------------------------------------------------------------------------------

TEST_CASE("Display transfer tiled to linear, same format", "[metal][t3]") {
    REQUIRE_METAL_DEVICE();
    const GpuFormat format =
        GENERATE(GpuFormat::RGBA8, GpuFormat::RGB8, GpuFormat::RGB565, GpuFormat::RGB5A1,
                 GpuFormat::RGBA4);
    INFO(Name(format));
    CheckDisplayTransfer({.in_format = format, .out_format = format}, 0);
}

TEST_CASE("Display transfer converts RGBA8 to display formats", "[metal][t3]") {
    REQUIRE_METAL_DEVICE();
    const GpuFormat out =
        GENERATE(GpuFormat::RGB8, GpuFormat::RGB565, GpuFormat::RGB5A1, GpuFormat::RGBA4);
    INFO("RGBA8 -> " << Name(out));
    // Software truncates, the GPU may round: allow one step of the destination format.
    CheckDisplayTransfer({.in_format = GpuFormat::RGBA8, .out_format = out},
                         ConversionTolerance(out));
}

TEST_CASE("Display transfer flips vertically", "[metal][t3]") {
    REQUIRE_METAL_DEVICE();
    CheckDisplayTransfer({.flip = true}, 0);
}

TEST_CASE("Display transfer downscales with a box filter", "[metal][t3]") {
    REQUIRE_METAL_DEVICE();
    const Config::ScalingMode scaling = GENERATE(Config::ScaleX, Config::ScaleXY);
    INFO("scaling " << static_cast<u32>(scaling));
    // Software averages with integer division, the GPU may round the average.
    CheckDisplayTransfer({.scaling = scaling}, 1);
}

TEST_CASE("Display transfer linear to tiled", "[metal][t3]") {
    REQUIRE_METAL_DEVICE();
    CheckDisplayTransfer({.in_width = 64, .in_height = 64, .input_linear = true}, 0);
}

TEST_CASE("Display transfer tiled to tiled", "[metal][t3]") {
    REQUIRE_METAL_DEVICE();
    CheckDisplayTransfer({.in_width = 64, .in_height = 64, .dont_swizzle = true}, 0);
}

TEST_CASE("Display transfer from an upscaled framebuffer", "[metal][t3]") {
    REQUIRE_METAL_DEVICE();
    const u32 scale = GENERATE(2u, 4u);
    INFO("res scale " << scale);
    CheckDisplayTransfer({}, 0, scale);
}

// ---------------------------------------------------------------------------------------------
// Texture copy
// ---------------------------------------------------------------------------------------------

TEST_CASE("Texture copy of a cached surface", "[metal][t3]") {
    REQUIRE_METAL_DEVICE();
    const u32 res_scale = GENERATE(1u, 2u);
    const auto src = MakeSurfaceParams(SRC_ADDR, 64, 64, PixelFormat::RGBA8, true, res_scale);

    Config config{};
    config.input_address = SRC_ADDR >> 3;
    config.output_address = DST_ADDR >> 3;
    config.is_texture_copy.Assign(1);
    config.texture_copy.size = src.size;
    config.texture_copy.input_width.Assign(0);
    config.texture_copy.input_gap.Assign(0);
    config.texture_copy.output_width.Assign(0);
    config.texture_copy.output_gap.Assign(0);
    config.trigger.Assign(1);

    const std::array<Region, 1> regions{{{DST_ADDR, src.size}}};
    bool metal_accelerated = false;
    const auto scenario = [&](EmuEnv&, Backend& backend) {
        backend.CacheSurface(src, true);
        const bool accelerated = backend.TextureCopy(config);
        if (backend.IsMetal()) {
            metal_accelerated = accelerated;
        }
    };
    const auto result = RunBoth(scenario, regions, 14, res_scale);
    CHECK(metal_accelerated);
    CHECK_BYTES_EQUAL(result.software[0], result.metal[0]);
}

TEST_CASE("Texture copy of a sub-rectangle with gaps", "[metal][t3]") {
    REQUIRE_METAL_DEVICE();
    // Source: 64x64 tiled RGBA8. Copy the left 32 columns of tile rows 0..3 into a 32 pixel
    // wide tiled destination. In tiled units a row of 8x8 tiles 32 pixels wide is
    // 32 * 8 * 4 = 1024 bytes, the source tile row is 2048 bytes.
    const auto src = MakeSurfaceParams(SRC_ADDR, 64, 64, PixelFormat::RGBA8, true);
    constexpr u32 tile_row_bytes = 64 * 8 * 4;
    constexpr u32 copy_width = 32 * 8 * 4;
    constexpr u32 rows = 4;

    Config config{};
    config.input_address = SRC_ADDR >> 3;
    config.output_address = DST_ADDR >> 3;
    config.is_texture_copy.Assign(1);
    config.texture_copy.size = copy_width * rows;
    config.texture_copy.input_width.Assign(copy_width / 16);
    config.texture_copy.input_gap.Assign((tile_row_bytes - copy_width) / 16);
    config.texture_copy.output_width.Assign(copy_width / 16);
    config.texture_copy.output_gap.Assign(0);
    config.trigger.Assign(1);

    const std::array<Region, 1> regions{{{DST_ADDR, copy_width * rows}}};
    bool metal_accelerated = false;
    const auto scenario = [&](EmuEnv&, Backend& backend) {
        backend.CacheSurface(src, true);
        const bool accelerated = backend.TextureCopy(config);
        if (backend.IsMetal()) {
            metal_accelerated = accelerated;
        }
    };
    const auto result = RunBoth(scenario, regions, 15);
    CHECK(metal_accelerated);
    CHECK_BYTES_EQUAL(result.software[0], result.metal[0]);
}
