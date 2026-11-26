// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// T1: Metal infrastructure (Agent A): Instance, Scheduler, StreamBuffer.

#include <bit>
#include <cstring>
#include <numeric>
#include <mach/mach.h>
#include <catch2/catch_test_macros.hpp>

#include "tests/video_core/metal/harness.h"
#include "video_core/renderer_metal/mtl_instance.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/renderer_metal/mtl_stream_buffer.h"

using namespace MetalTest;

namespace {

Metal::Ref<MTL::Buffer> MakeSharedBuffer(const Metal::Instance& instance, std::size_t size) {
    auto buffer = Metal::Adopt(
        instance.GetDevice()->newBuffer(size, MTL::ResourceStorageModeShared));
    REQUIRE(buffer.get() != nullptr);
    return buffer;
}

void FillPattern(void* data, std::size_t size, u32 seed) {
    auto* bytes = static_cast<u8*>(data);
    for (std::size_t i = 0; i < size; ++i) {
        bytes[i] = static_cast<u8>((i * 131 + seed * 7 + (i >> 8)) & 0xFF);
    }
}

bool CheckPattern(const void* data, std::size_t size, u32 seed) {
    const auto* bytes = static_cast<const u8*>(data);
    for (std::size_t i = 0; i < size; ++i) {
        if (bytes[i] != static_cast<u8>((i * 131 + seed * 7 + (i >> 8)) & 0xFF)) {
            return false;
        }
    }
    return true;
}

std::size_t ResidentBytes() {
    mach_task_basic_info info{};
    mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO, reinterpret_cast<task_info_t>(&info),
                  &count) != KERN_SUCCESS) {
        return 0;
    }
    return info.resident_size;
}

Metal::Ref<MTL::Texture> MakeRenderTarget(const Metal::Instance& instance, u32 size) {
    auto* desc = MTL::TextureDescriptor::texture2DDescriptor(MTL::PixelFormatRGBA8Unorm, size,
                                                             size, false);
    desc->setUsage(MTL::TextureUsageRenderTarget | MTL::TextureUsageShaderRead);
    desc->setStorageMode(MTL::StorageModeShared);
    auto texture = Metal::Adopt(instance.GetDevice()->newTexture(desc));
    REQUIRE(texture.get() != nullptr);
    return texture;
}

MTL::RenderPassDescriptor* MakePass(MTL::Texture* target, MTL::LoadAction load,
                                    MTL::ClearColor clear = {0, 0, 0, 0}) {
    auto* pass = MTL::RenderPassDescriptor::renderPassDescriptor();
    auto* color = pass->colorAttachments()->object(0);
    color->setTexture(target);
    color->setLoadAction(load);
    color->setStoreAction(MTL::StoreActionStore);
    color->setClearColor(clear);
    return pass;
}

} // Anonymous namespace

// ---------------------------------------------------------------------------------------------
// Instance
// ---------------------------------------------------------------------------------------------

TEST_CASE("Instance creates a device and a queue", "[metal][t1]") {
    REQUIRE_METAL_DEVICE();
    Metal::AutoreleasePool pool;
    Metal::Instance instance;
    REQUIRE(instance.IsValid());
    CHECK(instance.GetDevice() != nullptr);
    CHECK(instance.GetQueue() != nullptr);
    CHECK_FALSE(instance.GetDeviceName().empty());
    CHECK(instance.GetDeviceName() == instance.GetDevice()->name()->utf8String());
}

TEST_CASE("Instance capabilities match the device", "[metal][t1]") {
    REQUIRE_METAL_DEVICE();
    Metal::AutoreleasePool pool;
    Metal::Instance instance;
    REQUIRE(instance.IsValid());
    MTL::Device* device = instance.GetDevice();

    CHECK(instance.IsAppleSilicon() == device->supportsFamily(MTL::GPUFamilyApple7));
    CHECK(instance.SupportsFramebufferFetch() == device->supportsFamily(MTL::GPUFamilyApple1));
    CHECK(instance.SupportsRasterOrderGroups() == device->rasterOrderGroupsSupported());
    if (device->supportsFamily(MTL::GPUFamilyApple7)) {
        // M1 and later on macOS 14+ support atomics on r32uint textures.
        CHECK(instance.SupportsTextureAtomics());
    }

    const u32 alignment = instance.GetBufferOffsetAlignment();
    CHECK(alignment >= 4);
    CHECK(std::has_single_bit(alignment));
}

// ---------------------------------------------------------------------------------------------
// Scheduler
// ---------------------------------------------------------------------------------------------

TEST_CASE("Scheduler ticks advance on flush and complete on finish", "[metal][t1]") {
    REQUIRE_METAL_DEVICE();
    Metal::AutoreleasePool pool;
    Metal::Instance instance;
    REQUIRE(instance.IsValid());
    Metal::Scheduler scheduler{instance};

    const u64 first = scheduler.CurrentTick();
    CHECK(first >= 1);
    CHECK_FALSE(scheduler.IsFree(first));
    if (first > 1) {
        CHECK(scheduler.IsFree(first - 1));
    }

    auto src = MakeSharedBuffer(instance, 4096);
    auto dst = MakeSharedBuffer(instance, 4096);
    for (u64 i = 0; i < 3; ++i) {
        scheduler.GetBlitEncoder()->copyFromBuffer(src.get(), 0, dst.get(), 0, 4096);
        scheduler.Flush();
        CHECK(scheduler.CurrentTick() == first + i + 1);
    }

    scheduler.GetBlitEncoder()->copyFromBuffer(src.get(), 0, dst.get(), 0, 4096);
    const u64 last = scheduler.CurrentTick();
    scheduler.Finish();
    CHECK(scheduler.CurrentTick() == last + 1);
    for (u64 tick = first; tick <= last; ++tick) {
        CHECK(scheduler.IsFree(tick));
    }
    CHECK_FALSE(scheduler.IsFree(scheduler.CurrentTick()));
}

TEST_CASE("Scheduler blit encoder copies buffers", "[metal][t1]") {
    REQUIRE_METAL_DEVICE();
    Metal::AutoreleasePool pool;
    Metal::Instance instance;
    REQUIRE(instance.IsValid());
    Metal::Scheduler scheduler{instance};

    constexpr std::size_t size = 1 << 20;
    auto src = MakeSharedBuffer(instance, size);
    auto dst = MakeSharedBuffer(instance, size);
    FillPattern(src->contents(), size, 1);
    std::memset(dst->contents(), 0, size);

    MTL::BlitCommandEncoder* blit = scheduler.GetBlitEncoder();
    REQUIRE(blit != nullptr);
    blit->copyFromBuffer(src.get(), 0, dst.get(), 0, size);
    scheduler.Finish();
    CHECK(CheckPattern(dst->contents(), size, 1));
}

TEST_CASE("Scheduler keeps work ordered across encoder switches", "[metal][t1]") {
    REQUIRE_METAL_DEVICE();
    Metal::AutoreleasePool pool;
    Metal::Instance instance;
    REQUIRE(instance.IsValid());
    Metal::Scheduler scheduler{instance};

    constexpr std::size_t size = 64 * 1024;
    auto a = MakeSharedBuffer(instance, size);
    auto b = MakeSharedBuffer(instance, size);
    auto c = MakeSharedBuffer(instance, size);
    FillPattern(a->contents(), size, 2);
    std::memset(b->contents(), 0, size);
    std::memset(c->contents(), 0, size);

    scheduler.GetBlitEncoder()->copyFromBuffer(a.get(), 0, b.get(), 0, size);
    REQUIRE(scheduler.GetComputeEncoder() != nullptr); // forces the blit encoder to end
    scheduler.GetBlitEncoder()->copyFromBuffer(b.get(), 0, c.get(), 0, size);
    scheduler.EndEncoding();
    scheduler.Finish();
    CHECK(CheckPattern(c->contents(), size, 2));
}

TEST_CASE("Scheduler reuses render encoders for identical load passes", "[metal][t1]") {
    REQUIRE_METAL_DEVICE();
    Metal::AutoreleasePool pool;
    Metal::Instance instance;
    REQUIRE(instance.IsValid());
    Metal::Scheduler scheduler{instance};

    auto target = MakeRenderTarget(instance, 16);
    auto other = MakeRenderTarget(instance, 16);

    MTL::RenderCommandEncoder* first =
        scheduler.GetRenderEncoder(MakePass(target.get(), MTL::LoadActionLoad));
    REQUIRE(first != nullptr);
    // Keep our own reference: once the scheduler ends `first`, Metal could otherwise hand its
    // address to the next encoder and the identity comparison below would be meaningless.
    const auto keep_first = Metal::Retain(first);
    MTL::RenderCommandEncoder* again =
        scheduler.GetRenderEncoder(MakePass(target.get(), MTL::LoadActionLoad));
    CHECK(again == first);
    MTL::RenderCommandEncoder* different =
        scheduler.GetRenderEncoder(MakePass(other.get(), MTL::LoadActionLoad));
    CHECK(different != nullptr);
    CHECK(different != first);
    scheduler.Finish();
}

TEST_CASE("Scheduler executes clear passes", "[metal][t1]") {
    REQUIRE_METAL_DEVICE();
    Metal::AutoreleasePool pool;
    Metal::Instance instance;
    REQUIRE(instance.IsValid());
    Metal::Scheduler scheduler{instance};

    auto target = MakeRenderTarget(instance, 8);
    REQUIRE(scheduler.GetRenderEncoder(
                MakePass(target.get(), MTL::LoadActionClear, {1.0, 0.0, 0.0, 1.0})) != nullptr);
    // A second clear to the same target must not be merged into the first one.
    REQUIRE(scheduler.GetRenderEncoder(
                MakePass(target.get(), MTL::LoadActionClear, {0.0, 0.0, 1.0, 1.0})) != nullptr);
    scheduler.Finish();

    std::array<u8, 8 * 8 * 4> pixels{};
    target->getBytes(pixels.data(), 8 * 4, MTL::Region::Make2D(0, 0, 8, 8), 0);
    u32 wrong = 0;
    for (std::size_t i = 0; i < pixels.size(); i += 4) {
        wrong += !(pixels[i] == 0 && pixels[i + 1] == 0 && pixels[i + 2] == 255 &&
                   pixels[i + 3] == 255);
    }
    CHECK(wrong == 0);
}

TEST_CASE("Scheduler Wait blocks until the tick completed", "[metal][t1]") {
    REQUIRE_METAL_DEVICE();
    Metal::AutoreleasePool pool;
    Metal::Instance instance;
    REQUIRE(instance.IsValid());
    Metal::Scheduler scheduler{instance};

    constexpr std::size_t size = 4 << 20;
    auto src = MakeSharedBuffer(instance, size);
    auto dst = MakeSharedBuffer(instance, size);
    FillPattern(src->contents(), size, 3);
    std::memset(dst->contents(), 0, size);

    scheduler.GetBlitEncoder()->copyFromBuffer(src.get(), 0, dst.get(), 0, size);
    const u64 tick = scheduler.CurrentTick();
    scheduler.Wait(tick); // must flush the current command buffer itself
    CHECK(scheduler.IsFree(tick));
    CHECK(CheckPattern(dst->contents(), size, 3));
}

TEST_CASE("Scheduler calls the submit callback once per flush", "[metal][t1]") {
    REQUIRE_METAL_DEVICE();
    Metal::AutoreleasePool pool;
    Metal::Instance instance;
    REQUIRE(instance.IsValid());
    Metal::Scheduler scheduler{instance};

    u32 calls = 0;
    scheduler.RegisterOnSubmit([&calls] { ++calls; });
    auto src = MakeSharedBuffer(instance, 256);
    auto dst = MakeSharedBuffer(instance, 256);
    for (int i = 0; i < 4; ++i) {
        scheduler.GetBlitEncoder()->copyFromBuffer(src.get(), 0, dst.get(), 0, 256);
        scheduler.Flush();
    }
    scheduler.GetBlitEncoder()->copyFromBuffer(src.get(), 0, dst.get(), 0, 256);
    scheduler.Finish();
    CHECK(calls == 5);
}

TEST_CASE("Scheduler survives many frames without growing memory", "[metal][t1]") {
    REQUIRE_METAL_DEVICE();
    Metal::Instance instance;
    REQUIRE(instance.IsValid());
    Metal::Scheduler scheduler{instance};
    auto target = MakeRenderTarget(instance, 64);
    auto src = MakeSharedBuffer(instance, 4096);
    auto dst = MakeSharedBuffer(instance, 4096);

    const auto run_frames = [&](int count) {
        for (int i = 0; i < count; ++i) {
            Metal::AutoreleasePool pool;
            scheduler.GetBlitEncoder()->copyFromBuffer(src.get(), 0, dst.get(), 0, 4096);
            (void)scheduler.GetRenderEncoder(MakePass(target.get(), MTL::LoadActionClear));
            scheduler.Flush();
        }
        scheduler.Finish();
    };

    run_frames(100); // warm up driver caches
    const std::size_t before = ResidentBytes();
    run_frames(1000);
    const std::size_t after = ResidentBytes();
    INFO("resident before " << before << " after " << after);
    CHECK(after < before + (32u << 20));
}

// ---------------------------------------------------------------------------------------------
// StreamBuffer
// ---------------------------------------------------------------------------------------------

TEST_CASE("StreamBuffer maps aligned shared memory", "[metal][t1]") {
    REQUIRE_METAL_DEVICE();
    Metal::AutoreleasePool pool;
    Metal::Instance instance;
    REQUIRE(instance.IsValid());
    Metal::Scheduler scheduler{instance};
    Metal::StreamBuffer stream{instance, scheduler, 1 << 20, Metal::BufferType::Upload};

    REQUIRE(stream.Handle() != nullptr);
    CHECK(stream.Handle()->length() >= (1u << 20));
    CHECK(stream.Handle()->storageMode() == MTL::StorageModeShared);

    for (const u64 alignment : {4ull, 16ull, 256ull, 4096ull}) {
        auto [ptr, offset, invalidated] = stream.Map(1000, alignment);
        REQUIRE(ptr != nullptr);
        CHECK(offset % alignment == 0);
        CHECK(ptr == static_cast<u8*>(stream.Handle()->contents()) + offset);
        stream.Commit(1000);
    }
}

TEST_CASE("StreamBuffer data reaches the GPU", "[metal][t1]") {
    REQUIRE_METAL_DEVICE();
    Metal::AutoreleasePool pool;
    Metal::Instance instance;
    REQUIRE(instance.IsValid());
    Metal::Scheduler scheduler{instance};
    Metal::StreamBuffer stream{instance, scheduler, 1 << 20, Metal::BufferType::Upload};

    constexpr u32 size = 64 * 1024;
    auto dst = MakeSharedBuffer(instance, size);
    auto [ptr, offset, invalidated] = stream.Map(size, 256);
    REQUIRE(ptr != nullptr);
    FillPattern(ptr, size, 4);
    stream.Commit(size);
    scheduler.GetBlitEncoder()->copyFromBuffer(stream.Handle(), offset, dst.get(), 0, size);
    scheduler.Finish();
    CHECK(CheckPattern(dst->contents(), size, 4));
}

TEST_CASE("StreamBuffer never overwrites data the GPU has not consumed", "[metal][t1]") {
    REQUIRE_METAL_DEVICE();
    Metal::AutoreleasePool pool;
    Metal::Instance instance;
    REQUIRE(instance.IsValid());
    Metal::Scheduler scheduler{instance};

    constexpr u32 ring_size = 64 * 1024;
    constexpr u32 chunk = 16 * 1024;
    constexpr u32 iterations = 40; // wraps the ring 10 times
    Metal::StreamBuffer stream{instance, scheduler, ring_size, Metal::BufferType::Upload};
    auto dst = MakeSharedBuffer(instance, std::size_t{chunk} * iterations);

    bool saw_invalidation = false;
    for (u32 i = 0; i < iterations; ++i) {
        auto [ptr, offset, invalidated] = stream.Map(chunk, 256);
        REQUIRE(ptr != nullptr);
        saw_invalidation |= invalidated;
        FillPattern(ptr, chunk, 100 + i);
        stream.Commit(chunk);
        scheduler.GetBlitEncoder()->copyFromBuffer(stream.Handle(), offset, dst.get(),
                                                   std::size_t{chunk} * i, chunk);
        scheduler.Flush(); // no waiting: the stream buffer must protect itself
    }
    scheduler.Finish();
    CHECK(saw_invalidation);

    u32 corrupted = 0;
    for (u32 i = 0; i < iterations; ++i) {
        corrupted += !CheckPattern(static_cast<u8*>(dst->contents()) + std::size_t{chunk} * i,
                                   chunk, 100 + i);
    }
    CHECK(corrupted == 0);
}

TEST_CASE("StreamBuffer partial commits pack allocations", "[metal][t1]") {
    REQUIRE_METAL_DEVICE();
    Metal::AutoreleasePool pool;
    Metal::Instance instance;
    REQUIRE(instance.IsValid());
    Metal::Scheduler scheduler{instance};
    Metal::StreamBuffer stream{instance, scheduler, 1 << 20, Metal::BufferType::Upload};

    auto [ptr0, offset0, inv0] = stream.Map(4096, 4);
    REQUIRE(ptr0 != nullptr);
    stream.Commit(100); // only 100 of the 4096 mapped bytes were used
    auto [ptr1, offset1, inv1] = stream.Map(4096, 4);
    REQUIRE(ptr1 != nullptr);
    CHECK(offset1 == offset0 + 100);
    stream.Commit(4096);
}
