// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <cstdlib>

namespace Pica::Shader::Generator {

/// Metal performance experiment toggles, read from the environment (value "1" enables them).
/// They exist only to measure where the Metal backend spends time; FAST_MATH, FIXED_MERGER and
/// FLOAT_TEV give up accuracy:
///   AZAHAR_MTL_EXP_FAST_MATH       compile every MSL shader with fastMathEnabled (by default
///                                  only fragment shaders use fast math, in relaxed mode)
///   AZAHAR_MTL_EXP_PRECISE_MATH    compile fragment shaders without fast math
///   AZAHAR_MTL_EXP_FIXED_MERGER    fixed-function blending and depth instead of the shader
///                                  output merger (no framebuffer fetch, no depth truncation)
///   AZAHAR_MTL_EXP_FLOAT_TEV       float TEV combiners (like OpenGL/Vulkan) instead of exact ones
///   AZAHAR_MTL_EXP_INT_MERGE       the previous int32 implementation of the exact TEV combiners
///                                  and output merger (default: the same math with exact fp32)
///   AZAHAR_MTL_EXP_NO_MAX_CONCURRENT  do not set MTLDevice.shouldMaximizeConcurrentCompilation
///                                  (set by default)
///   AZAHAR_MTL_EXP_GLSLANG         every shader takes the previous path: the generators write
///                                  GLSL, translated with glslang (SPIR-V) and SPIRV-Cross (MSL)
///                                  (by default they write MSL directly, see msl_prelude.h; only
///                                  shadow rendering fragment shaders use glslang). Same images,
///                                  for A/B comparisons of the shader creation time
///   AZAHAR_MTL_EXP_SYNC_RECORD     no recording thread and no compile workers: the scheduler
///                                  runs recorded closures immediately on the calling thread and
///                                  the pipeline cache compiles shaders and pipelines in the
///                                  lookups (like Vulkan with its worker disabled). Same images,
///                                  for A/B comparisons and debugging. Read when a Scheduler or
///                                  PipelineCache is constructed
inline bool MetalExperiment(const char* name) {
    const char* value = std::getenv(name);
    return value && value[0] == '1';
}

} // namespace Pica::Shader::Generator
