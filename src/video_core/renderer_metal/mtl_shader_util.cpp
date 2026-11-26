// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// STUB (Phase 0). Owner: Agent C.

#include "video_core/renderer_metal/mtl_shader_util.h"

namespace Metal {

Pica::Shader::Profile MakeShaderProfile(const Instance&) {
    return {};
}

std::string SpirvToMsl(std::span<const u32>, ShaderStage, std::string* error) {
    if (error) {
        *error = "SpirvToMsl is a stub";
    }
    return {};
}

ShaderCompileResult CompileMsl(const Instance&, std::string_view msl, std::string_view) {
    return {.function = {}, .msl = std::string{msl}, .error = "CompileMsl is a stub"};
}

ShaderCompileResult CompileFragmentShader(const Instance&, const Pica::Shader::FSConfig&,
                                          const Pica::Shader::UserConfig&) {
    return {.function = {}, .msl = {}, .error = "CompileFragmentShader is a stub"};
}

ShaderCompileResult CompileVertexShader(const Instance&, const Pica::ShaderSetup&,
                                        const Pica::Shader::Generator::PicaVSConfig&,
                                        const Pica::Shader::Generator::ExtraVSConfig&) {
    return {.function = {}, .msl = {}, .error = "CompileVertexShader is a stub"};
}

ShaderCompileResult CompileTrivialVertexShader(const Instance&, bool) {
    return {.function = {}, .msl = {}, .error = "CompileTrivialVertexShader is a stub"};
}

} // namespace Metal
