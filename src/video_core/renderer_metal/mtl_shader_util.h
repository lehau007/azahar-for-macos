// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <span>
#include <string>
#include <string_view>
#include <vector>
#include "common/common_types.h"
#include "video_core/renderer_metal/mtl_common.h"
#include "video_core/shader/generator/profile.h"

namespace Pica {
struct ShaderSetup;
}

namespace Pica::Shader {
struct FSConfig;
union UserConfig;
} // namespace Pica::Shader

namespace Pica::Shader::Generator {
struct PicaVSConfig;
struct ExtraVSConfig;
} // namespace Pica::Shader::Generator

namespace Metal {

class Instance;

enum class ShaderStage : u32 {
    Vertex,
    Fragment,
};

/// Result of compiling one shader to a Metal function.
struct ShaderCompileResult {
    Ref<MTL::Function> function; ///< Null on failure.
    std::string msl;             ///< Generated MSL source (kept for diagnostics).
    std::string error;           ///< Translation or compiler error message on failure.

    [[nodiscard]] explicit operator bool() const noexcept {
        return function.get() != nullptr;
    }
};

/// Shader generator profile describing what the Metal backend supports.
/// Owner: Agent C.
[[nodiscard]] Pica::Shader::Profile MakeShaderProfile(const Instance& instance);

/// Translates SPIR-V to MSL with SPIRV-Cross. Returns an empty string and fills `error` on
/// failure. Entry point is always named "main0" (SPIRV-Cross default).
[[nodiscard]] std::string SpirvToMsl(std::span<const u32> spirv, ShaderStage stage,
                                     std::string* error = nullptr);

/// Compiles MSL source at runtime and returns the function `entry_point`.
[[nodiscard]] ShaderCompileResult CompileMsl(const Instance& instance, std::string_view msl,
                                             std::string_view entry_point = "main0");

/// Generates, translates and compiles the fragment shader for a PICA fragment configuration.
[[nodiscard]] ShaderCompileResult CompileFragmentShader(const Instance& instance,
                                                        const Pica::Shader::FSConfig& config,
                                                        const Pica::Shader::UserConfig& user);

/// Generates, translates and compiles the programmable vertex shader for a PICA shader setup.
[[nodiscard]] ShaderCompileResult CompileVertexShader(
    const Instance& instance, const Pica::ShaderSetup& setup,
    const Pica::Shader::Generator::PicaVSConfig& config,
    const Pica::Shader::Generator::ExtraVSConfig& extra);

/// Compiles the trivial (pass-through) vertex shader used for software vertex processing.
[[nodiscard]] ShaderCompileResult CompileTrivialVertexShader(const Instance& instance,
                                                             bool use_clip_planes);

} // namespace Metal
