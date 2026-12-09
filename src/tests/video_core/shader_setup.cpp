// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <cstring>
#include <memory>
#include <new>
#include <catch2/catch_test_macros.hpp>
#include "video_core/pica/shader_setup.h"

namespace {

u8 RawByte(const bool& value) {
    u8 byte;
    std::memcpy(&byte, &value, 1);
    return byte;
}

} // Anonymous namespace

// Uniforms left uninitialized made uniforms_dirty hold a value other than 0 or 1 after the first
// bool uniform write, and the hardware renderers then never uploaded the vertex uniforms.
TEST_CASE("ShaderSetup does not depend on the previous contents of its memory",
          "[video_core][shader_setup]") {
    // Construct on top of garbage, as a recycled heap allocation would be.
    constexpr std::align_val_t alignment{alignof(Pica::ShaderSetup)};
    void* storage = ::operator new(sizeof(Pica::ShaderSetup), alignment);
    std::memset(storage, 0xAA, sizeof(Pica::ShaderSetup));
    auto* setup = new (storage) Pica::ShaderSetup;

    for (const bool& value : setup->uniforms.b) {
        CHECK(RawByte(value) == 0);
    }
    for (const auto& value : setup->uniforms.i) {
        CHECK((value.x == 0 && value.y == 0 && value.z == 0 && value.w == 0));
    }

    setup->uniforms_dirty = false;
    setup->WriteUniformBoolReg(0x2);
    CHECK(RawByte(setup->uniforms_dirty) == 1);

    std::destroy_at(setup);
    ::operator delete(storage, alignment);
}
