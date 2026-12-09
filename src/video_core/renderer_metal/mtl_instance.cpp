// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include "common/logging/log.h"
#include "video_core/renderer_metal/mtl_instance.h"
#include "video_core/shader/generator/metal_experiment.h"

namespace Metal {

Instance::Instance() {
    AutoreleasePool pool;
    device = Adopt(MTL::CreateSystemDefaultDevice());
    if (!device) {
        LOG_CRITICAL(Render, "No Metal device available");
        return;
    }
    // More compiler threads: with the shader and pipeline workers several compilations run at
    // once, and with a cold macOS shader cache this halves the worst frames (BENCHMARK.md).
    if (!Pica::Shader::Generator::MetalExperiment("AZAHAR_MTL_EXP_NO_MAX_CONCURRENT")) {
        if (__builtin_available(macOS 13.3, iOS 16.4, *)) {
            device->setShouldMaximizeConcurrentCompilation(true);
        }
    }
    queue = Adopt(device->newCommandQueue());
    if (!queue) {
        LOG_CRITICAL(Render, "Unable to create a Metal command queue");
        device.reset();
        return;
    }
    queue->setLabel(MakeNSString("Azahar command queue"));
    LOG_INFO(Render, "Metal device: {}", GetDeviceName());
}

Instance::~Instance() {
    // Tearing down the queue and device may autorelease objects.
    AutoreleasePool pool;
    queue.reset();
    device.reset();
}

std::string Instance::GetDeviceName() const {
    if (!device) {
        return {};
    }
    AutoreleasePool pool;
    const NS::String* name = device->name();
    return name ? std::string{name->utf8String()} : std::string{};
}

bool Instance::IsAppleSilicon() const {
    return device && device->supportsFamily(MTL::GPUFamilyApple7);
}

bool Instance::SupportsFramebufferFetch() const {
    // Programmable blending ([[color(n)]] inputs) is available on every Apple GPU family.
    return device && device->supportsFamily(MTL::GPUFamilyApple1);
}

bool Instance::SupportsRasterOrderGroups() const {
    return device && device->rasterOrderGroupsSupported();
}

bool Instance::SupportsTextureAtomics() const {
    if (!device) {
        return false;
    }
    // Atomic functions on textures require MSL 3.1 (macOS 14) and an Apple6+ or Mac2 GPU.
    if (__builtin_available(macOS 14.0, iOS 17.0, *)) {
        return device->supportsFamily(MTL::GPUFamilyApple6) ||
               device->supportsFamily(MTL::GPUFamilyMac2);
    }
    return false;
}

u32 Instance::GetBufferOffsetAlignment() const {
    // Apple GPUs need buffer offsets aligned to the largest vector type in the constant address
    // space (16 bytes); other macOS GPUs require 256 bytes.
    if (device && device->supportsFamily(MTL::GPUFamilyApple1)) {
        return 16;
    }
    return 256;
}

} // namespace Metal
