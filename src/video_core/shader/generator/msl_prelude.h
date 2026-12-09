// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <string>
#include <string_view>

namespace Pica::Shader::Generator::MSL {

/**
 * Metal: the GLSL generators can write Metal Shading Language directly (no glslang and no
 * SPIRV-Cross, see Metal::CompileFragmentShader). They keep their GLSL statements and wrap them:
 *  - the prelude defines, in namespace `glsl`, the GLSL names the statements use (vec4, ivec2,
 *    min, mix, texelFetch, textureLod, ...). Each one does exactly what the code SPIRV-Cross
 *    used to emit for it did: GLSL min/max/clamp on floats are fast::min/max/clamp,
 *    normalize is fast::normalize, mix with a boolean selector is select(), integer % is the
 *    SPIR-V OpSMod (smod), the samplers are references to texture + sampler pairs, etc. Names
 *    the prelude does not define (round, floor, dot, fma, ...) are the Metal functions, like in
 *    SPIRV-Cross output;
 *  - MSL has no mutable program scope variables and functions cannot see resources as globals,
 *    so the GLSL globals, inputs, outputs and resources become members of a struct declared in
 *    namespace glsl, whose member functions are the GLSL functions. The entry point `main0`
 *    declares the Metal interface with the resource indices, attribute indices and
 *    [[user(locnN)]] names SPIRV-Cross used, fills the struct, calls its `shader_main` and
 *    returns the outputs. The struct holds references to the textures and samplers (a texture
 *    held by value makes the compiler instantiate the Metal texture class, which is slow to
 *    compile). Its member functions are always_inline, like the functions SPIRV-Cross emitted
 *    (#pragma clang attribute around the struct). The vertex shader struct has no default
 *    member initializers: with them, its initialization made the pipeline creation much slower;
 *  - uniform blocks keep the std140 layout uploaded by the renderer (the struct declarations
 *    are the ones SPIRV-Cross emitted). Members of anonymous GLSL blocks are macros naming the
 *    member of the block reference.
 */
/// Around the shader struct: its member functions are always_inline (#pragma clang attribute
/// cannot appear inside a struct).
constexpr std::string_view AlwaysInlineBegin =
    "#pragma clang attribute push (__attribute__((always_inline)), apply_to = function)\n";
constexpr std::string_view AlwaysInlineEnd = "#pragma clang attribute pop\n";

/// The prelude for a shader whose code after the prelude is `source`: only the definitions of the
/// GLSL names `source` uses (each declaration of the prelude costs compile time).
std::string Prelude(std::string_view source);

/// True if `source` contains `name` as a whole identifier.
bool UsesIdentifier(std::string_view source, std::string_view name);

} // namespace Pica::Shader::Generator::MSL
