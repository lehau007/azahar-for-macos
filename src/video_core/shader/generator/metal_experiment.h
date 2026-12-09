// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <cstdlib>

namespace Pica::Shader::Generator {

/// Metal performance experiment toggles, read from the environment (value "1" enables them).
/// They trade accuracy for speed and exist only to measure where the Metal backend spends time:
///   AZAHAR_MTL_EXP_FAST_MATH       compile MSL with fast math
///   AZAHAR_MTL_EXP_FIXED_MERGER    fixed-function blending and depth instead of the shader
///                                  output merger (no framebuffer fetch, no depth truncation)
///   AZAHAR_MTL_EXP_FLOAT_TEV       float TEV combiners (like OpenGL/Vulkan) instead of integer
///   AZAHAR_MTL_EXP_MAX_CONCURRENT  MTLDevice.shouldMaximizeConcurrentCompilation
inline bool MetalExperiment(const char* name) {
    const char* value = std::getenv(name);
    return value && value[0] == '1';
}

} // namespace Pica::Shader::Generator
