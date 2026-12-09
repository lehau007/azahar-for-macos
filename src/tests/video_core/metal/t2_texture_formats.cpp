// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// T2: texture runtime upload/download round trips (Agent B).
//
// Every framebuffer-capable format must survive memory -> GPU surface -> memory unchanged, at
// any resolution scale (scaling blits use nearest filtering, so the round trip is exact).
// Texture-only formats (IA8 ... ETC1A4) are never downloaded; their upload is verified by the
// texture sampling tests in T5.

#include <cstring>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <fmt/format.h>

#include "tests/video_core/metal/harness.h"
#include "video_core/renderer_metal/mtl_common.h"
#include "video_core/renderer_metal/mtl_rasterizer.h"
#include "video_core/renderer_metal/mtl_scheduler.h"

using namespace MetalTest;
using VideoCore::PixelFormat;

namespace {

constexpr PAddr SURFACE_ADDR = 0x18000000;

struct RoundTripResult {
    std::vector<u8> original;
    std::vector<u8> downloaded;
};

/// Loads the region into a surface, wipes memory, makes the surface the owner of the region and
/// flushes [flush_offset, flush_offset + flush_size) back.
RoundTripResult RoundTrip(PixelFormat format, u32 width, u32 height, u32 res_scale,
                          u32 flush_offset = 0, u32 flush_size = 0) {
    ScopedSettings settings{Settings::GraphicsAPI::Metal, res_scale};
    Metal::AutoreleasePool pool;
    EmuEnv env{0x5EED + static_cast<u64>(format)};
    MetalBackend backend{env};
    auto& cache = backend.MetalRasterizer().GetResCache();

    const auto params = MakeSurfaceParams(SURFACE_ADDR, width, height, format, true, res_scale);
    auto region = env.Phys(params.addr, params.size);
    RoundTripResult result;
    result.original.assign(region.begin(), region.end());

    const VideoCore::SurfaceId id = cache.GetSurface(params, VideoCore::ScaleMatch::Exact, true);
    REQUIRE(static_cast<bool>(id));
    CHECK(cache.GetSurface(id).res_scale == res_scale);

    std::memset(region.data(), 0, region.size());
    cache.InvalidateRegion(params.addr, params.size, id);
    if (flush_size == 0) {
        cache.FlushRegion(params.addr, params.size);
    } else {
        cache.FlushRegion(params.addr + flush_offset, flush_size);
    }
    backend.Scheduler().Finish();

    result.downloaded.assign(region.begin(), region.end());
    return result;
}

std::string FormatName(PixelFormat format) {
    return std::string{VideoCore::PixelFormatAsString(format)};
}

u32 CountDifferentBytes(std::span<const u8> a, std::span<const u8> b) {
    REQUIRE(a.size() == b.size());
    u32 count = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        count += a[i] != b[i];
    }
    return count;
}

} // Anonymous namespace

TEST_CASE("Framebuffer formats round trip exactly", "[metal][t2]") {
    REQUIRE_METAL_DEVICE();
    const PixelFormat format = GENERATE(PixelFormat::RGBA8, PixelFormat::RGB8, PixelFormat::RGB5A1,
                                        PixelFormat::RGB565, PixelFormat::RGBA4, PixelFormat::D16,
                                        PixelFormat::D24, PixelFormat::D24S8);
    const u32 res_scale = GENERATE(1u, 2u, 4u);
    INFO("format " << FormatName(format) << ", scale " << res_scale);

    const auto result = RoundTrip(format, 64, 64, res_scale);
    CHECK(CountDifferentBytes(result.original, result.downloaded) == 0);
}

TEST_CASE("Screen sized surfaces round trip exactly", "[metal][t2]") {
    REQUIRE_METAL_DEVICE();
    // 3DS framebuffers are stored rotated: top 240x400, bottom 240x320.
    const auto [width, height] = GENERATE(std::pair{240u, 400u}, std::pair{240u, 320u},
                                          std::pair{8u, 8u}, std::pair{512u, 256u});
    const PixelFormat format = GENERATE(PixelFormat::RGBA8, PixelFormat::RGB8, PixelFormat::D24S8);
    INFO(width << "x" << height << " " << FormatName(format));

    const auto result = RoundTrip(format, width, height, 1);
    CHECK(CountDifferentBytes(result.original, result.downloaded) == 0);
}

TEST_CASE("Partial flush only writes the requested range", "[metal][t2]") {
    REQUIRE_METAL_DEVICE();
    const PixelFormat format = GENERATE(PixelFormat::RGBA8, PixelFormat::RGB565, PixelFormat::D24S8);
    const u32 res_scale = GENERATE(1u, 2u);
    INFO(FormatName(format) << " scale " << res_scale);

    constexpr u32 width = 64;
    constexpr u32 height = 64;
    const u32 bpp = VideoCore::GetFormatBpp(format) / 8;
    // Tile rows 2..4 (8 pixel rows each).
    const u32 row_bytes = width * 8 * bpp;
    const u32 offset = 2 * row_bytes;
    const u32 size = 3 * row_bytes;

    const auto result = RoundTrip(format, width, height, res_scale, offset, size);
    const std::span<const u8> original{result.original};
    const std::span<const u8> downloaded{result.downloaded};

    CHECK(CountDifferentBytes(original.subspan(offset, size), downloaded.subspan(offset, size)) ==
          0);
    // Outside the flushed range memory must still be zero (the surface stays the owner there).
    u32 nonzero_outside = 0;
    for (std::size_t i = 0; i < downloaded.size(); ++i) {
        if (i < offset || i >= offset + size) {
            nonzero_outside += downloaded[i] != 0;
        }
    }
    CHECK(nonzero_outside == 0);
}

TEST_CASE("Surfaces are re-uploaded after the CPU modifies memory", "[metal][t2]") {
    REQUIRE_METAL_DEVICE();
    ScopedSettings settings{Settings::GraphicsAPI::Metal, 1};
    Metal::AutoreleasePool pool;
    EmuEnv env{77};
    MetalBackend backend{env};
    auto& cache = backend.MetalRasterizer().GetResCache();

    const auto params = MakeSurfaceParams(SURFACE_ADDR, 64, 64, PixelFormat::RGBA8);
    auto region = env.Phys(params.addr, params.size);

    REQUIRE(static_cast<bool>(cache.GetSurface(params, VideoCore::ScaleMatch::Exact, true)));

    // CPU overwrites the memory and notifies the cache (as Memory::RasterizerFlush... would).
    for (std::size_t i = 0; i < region.size(); ++i) {
        region[i] = static_cast<u8>(i * 7);
    }
    const std::vector<u8> expected(region.begin(), region.end());
    cache.InvalidateRegion(params.addr, params.size);

    const VideoCore::SurfaceId id = cache.GetSurface(params, VideoCore::ScaleMatch::Exact, true);
    REQUIRE(static_cast<bool>(id));
    std::memset(region.data(), 0, region.size());
    cache.InvalidateRegion(params.addr, params.size, id);
    cache.FlushRegion(params.addr, params.size);
    backend.Scheduler().Finish();

    CHECK(CountDifferentBytes(expected, std::vector<u8>(region.begin(), region.end())) == 0);
}

TEST_CASE("Two surfaces in different places stay independent", "[metal][t2]") {
    REQUIRE_METAL_DEVICE();
    ScopedSettings settings{Settings::GraphicsAPI::Metal, 2};
    Metal::AutoreleasePool pool;
    EmuEnv env{78};
    MetalBackend backend{env};
    auto& cache = backend.MetalRasterizer().GetResCache();

    const auto a = MakeSurfaceParams(0x18000000, 64, 64, PixelFormat::RGBA8, true, 2);
    const auto b = MakeSurfaceParams(0x18100000, 128, 32, PixelFormat::RGB565, true, 2);
    auto region_a = env.Phys(a.addr, a.size);
    auto region_b = env.Phys(b.addr, b.size);
    const std::vector<u8> original_a(region_a.begin(), region_a.end());
    const std::vector<u8> original_b(region_b.begin(), region_b.end());

    const auto id_a = cache.GetSurface(a, VideoCore::ScaleMatch::Exact, true);
    const auto id_b = cache.GetSurface(b, VideoCore::ScaleMatch::Exact, true);
    REQUIRE(static_cast<bool>(id_a));
    REQUIRE(static_cast<bool>(id_b));
    CHECK(id_a != id_b);

    std::memset(region_a.data(), 0, region_a.size());
    std::memset(region_b.data(), 0, region_b.size());
    cache.InvalidateRegion(a.addr, a.size, id_a);
    cache.InvalidateRegion(b.addr, b.size, id_b);
    cache.FlushAll();
    backend.Scheduler().Finish();

    CHECK(CountDifferentBytes(original_a, std::vector<u8>(region_a.begin(), region_a.end())) == 0);
    CHECK(CountDifferentBytes(original_b, std::vector<u8>(region_b.begin(), region_b.end())) == 0);
}
