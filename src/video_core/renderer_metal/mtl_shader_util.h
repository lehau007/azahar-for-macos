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

/**
 * Shader pipeline overview
 * ------------------------
 * The GLSL generators (glsl_fs_shader_gen, glsl_shader_gen and its PICA decompiler, with the
 * Metal profile: Profile::is_metal = 1, Vulkan dialect) write MSL 3.0 (macOS 13+) directly, see
 * Pica::Shader::Generator::MSL::Prelude(). It is compiled at runtime with MTLDevice::newLibrary
 * (invariance preserved; fast math for fragment shaders only, see MslMath).
 * Exceptions, which take the GLSL -> glslang (SPIR-V) -> SPIRV-Cross (MSL) path:
 *   - shadow rendering fragment shaders (image atomics or raster order groups on shadow_buffer);
 *   - every shader with AZAHAR_MTL_EXP_GLSLANG=1 (A/B comparisons, see UseGlslang()).
 * The direct MSL uses the same interface, resource indices and uniform layouts as the SPIRV-Cross
 * translation of the GLSL shader, so shaders of both paths link and see the same data.
 * The entry point of every generated function is "main0".
 *
 * Resource binding mapping (Vulkan descriptor set/binding -> Metal argument table index)
 * ------------------------------------------------------------------------------------
 * Fixed for every generated shader, see ShaderBinding below. The rasterizer binds resources
 * directly with set{Vertex,Fragment}{Buffer,Bytes,Texture,SamplerState} at these indices.
 *
 *   set binding  GLSL name                Metal (stage)
 *   0   0        vs_pica_data (UBO)       buffer(0)  vertex    Generator::VSPicaUniformData
 *   0   1        vs_data (UBO)            buffer(1)  vertex    Generator::VSUniformData
 *   0   2        fs_data (UBO)            buffer(2)  fragment  Generator::FSUniformData
 *   0   3        texture_buffer_lut_lf    texture(11) fragment texture_buffer<float>  (RG32Float)
 *   0   4        texture_buffer_lut_rg    texture(12) fragment texture_buffer<float>  (RG32Float)
 *   0   5        texture_buffer_lut_rgba  texture(13) fragment texture_buffer<float>  (RGBA32Float)
 *   1   0        tex0                     texture(0)  + sampler(0)  fragment
 *                                         (texture2d<float>, texturecube<float>, texture2d<uint>
 *                                          for Shadow2D; ShadowCube is array<texture2d<uint>, 6>
 *                                          occupying texture(0..5) + sampler(0..5), face order
 *                                          px, nx, py, ny, pz, nz)
 *   1   1        tex1                     texture(6)  + sampler(6)  fragment
 *   1   2        tex2                     texture(7)  + sampler(7)  fragment
 *   1   3        tex_color (blend copy)   texture(8)  + sampler(8)  fragment
 *   2   0        shadow_buffer (r32ui)    texture(10) fragment, texture2d<uint, access::read_write>
 *                                         + buffer(3) "device atomic_uint*" only when the device
 *                                         has no raster order groups (atomic emulation, see below)
 *   2   1        tex_normal               texture(9)  + sampler(9)  fragment
 *   vertex input location N               [[attribute(N)]] (stage_in), vertex buffers bound at
 *                                         buffer(ShaderBinding::VertexBufferBase + binding)
 *   fragment output                       [[color(0)]]
 *
 * Uniform buffer layout: SPIRV-Cross keeps the std140 offsets of the GLSL/SPIR-V blocks (it emits
 * packed_float3/padding members as needed), so the C++ structs in shader_uniforms.h, which mirror
 * std140, are uploaded byte for byte exactly as in the Vulkan backend. Offsets of uniform buffers
 * must be aligned to Instance::GetBufferOffsetAlignment(); setVertexBytes/setFragmentBytes may be
 * used for data < 4 KiB. GLSL bools in vs_data are 32-bit uints in MSL (matches VSUniformData).
 *
 * Shadow rendering (fs shadow_buffer): when Instance::SupportsRasterOrderGroups() (all Apple GPUs)
 * the profile enables fragment shader interlock; SPIRV-Cross then emits plain read/write accesses
 * to shadow_buffer tagged [[raster_order_group(0)]] and no atomic buffer. Without raster order
 * groups the GLSL generator uses imageAtomicCompSwap; MSL 3.0 has no texture atomics, so
 * SPIRV-Cross emulates them on buffer(3): shadow_buffer must then be a linear r32Uint texture
 * created from that MTL::Buffer with bytesPerRow = AlignUp(width * 4, 256) (texel (x, y) is
 * element y * bytesPerRow / 4 + x).
 *
 * Coordinate conventions are the Vulkan ones (the generators are shared): clip-space z in [0, 1],
 * framebuffer origin top-left in gl_FragCoord. Metal NDC has +y up whereas Vulkan has +y down, so
 * the rasterizer must handle the y flip with the viewport (Metal accepts negative heights) or the
 * vs_data.flip_viewport uniform, as it sees fit.
 */
namespace ShaderBinding {
// Buffers
constexpr u32 VSPicaUniforms = 0;
constexpr u32 VSUniforms = 1;
constexpr u32 FSUniforms = 2;
constexpr u32 ShadowBufferAtomic = 3;
/// Vertex buffer `binding` (VertexLayout binding index) is bound at VertexBufferBase + binding.
constexpr u32 VertexBufferBase = 16;
constexpr u32 MaxVertexBuffers = 14; ///< VertexBufferBase + 13 < 31 (Metal buffer table size)

// Textures (fragment stage). Samplers of combined image samplers use the same index.
constexpr u32 Tex0 = 0; ///< ShadowCube: faces at Tex0 + 0..5
constexpr u32 Tex1 = 6;
constexpr u32 Tex2 = 7;
constexpr u32 TexColor = 8;
constexpr u32 TexNormal = 9;
constexpr u32 ShadowBuffer = 10;
constexpr u32 LutLF = 11;
constexpr u32 LutRG = 12;
constexpr u32 LutRGBA = 13;
} // namespace ShaderBinding

enum class ShaderStage : u32 {
    Vertex,
    Fragment,
};

/// Floating-point optimizations allowed when compiling MSL.
enum class MslMath : u32 {
    /// No transformation that changes results (MTLMathModeSafe, precise math functions): IEEE
    /// division, no reassociation. a * b + c is still contracted to an FMA.
    Precise,
    /// Fragment shaders: reassociation, approximate division and fast math functions, with Inf and
    /// NaN honored (MTLMathModeRelaxed; fastMathEnabled before macOS 15). The generators keep the
    /// computations that must be exact out of reach of these optimizations.
    Fast,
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

/// False by default: the generators write MSL. AZAHAR_MTL_EXP_GLSLANG=1 makes every shader take the
/// previous GLSL -> SPIR-V -> MSL path (see metal_experiment.h).
[[nodiscard]] bool UseGlslang();

/// Shader generator profile describing what the Metal backend supports:
/// no geometry shaders, no logic op (emulated in the fragment shader; ops other than
/// Clear/Set/Copy/NoOp need programmable blending, to be added), no min/max blend factors,
/// no custom border colors (emulated in the shader), clip distances supported, fragment shader
/// interlock = raster order groups, Vulkan dialect for the GLSL generators.
[[nodiscard]] Pica::Shader::Profile MakeShaderProfile(const Instance& instance);

/// Compiles Vulkan-dialect GLSL (version 450) to SPIR-V 1.3 with glslang. Returns an empty vector
/// and fills `error` on failure. Thread-safe.
[[nodiscard]] std::vector<u32> CompileGlslToSpirv(std::string_view glsl, ShaderStage stage,
                                                  std::string* error = nullptr);

/// GLSL (Vulkan dialect) -> SPIR-V -> MSL -> MTL::Function.
[[nodiscard]] ShaderCompileResult CompileGlsl(const Instance& instance, std::string_view glsl,
                                              ShaderStage stage);

/// SPIR-V -> MSL -> MTL::Function.
[[nodiscard]] ShaderCompileResult CompileSpirv(const Instance& instance,
                                               std::span<const u32> spirv, ShaderStage stage);

/// Translates SPIR-V to MSL 3.0 with SPIRV-Cross using the ShaderBinding mapping. Returns an empty
/// string and fills `error` on failure. Entry point is always named "main0". The body of the
/// GLSL::MetalPreciseDivide helper, if present, becomes precise::divide. Thread-safe.
[[nodiscard]] std::string SpirvToMsl(std::span<const u32> spirv, ShaderStage stage,
                                     std::string* error = nullptr);

/// Compiles MSL source at runtime and returns the function `entry_point`. Thread-safe.
/// AZAHAR_MTL_EXP_FAST_MATH=1 compiles every shader with fastMathEnabled instead of `math`.
[[nodiscard]] ShaderCompileResult CompileMsl(const Instance& instance, std::string_view msl,
                                             std::string_view entry_point = "main0",
                                             MslMath math = MslMath::Precise);

/// Generates and compiles the fragment shader for a PICA fragment configuration (MSL, or GLSL
/// translated with glslang and SPIRV-Cross, see the overview above).
[[nodiscard]] ShaderCompileResult CompileFragmentShader(const Instance& instance,
                                                        const Pica::Shader::FSConfig& config,
                                                        const Pica::Shader::UserConfig& user);

/// Same, with an explicit profile (the pipeline cache passes its own).
[[nodiscard]] ShaderCompileResult CompileFragmentShader(const Instance& instance,
                                                        const Pica::Shader::Profile& profile,
                                                        const Pica::Shader::FSConfig& config,
                                                        const Pica::Shader::UserConfig& user);

/// Source of the programmable vertex shader for a PICA shader setup: MSL, or GLSL with
/// AZAHAR_MTL_EXP_GLSLANG=1. Empty on failure (decompilation failed, geometry shader requested).
[[nodiscard]] std::string GenerateVertexShaderSource(
    const Pica::ShaderSetup& setup, const Pica::Shader::Generator::PicaVSConfig& config,
    const Pica::Shader::Generator::ExtraVSConfig& extra);

/// Compiles a GenerateVertexShaderSource result.
[[nodiscard]] ShaderCompileResult CompileVertexShaderSource(const Instance& instance,
                                                            std::string_view source);

/// Generates and compiles the programmable vertex shader for a PICA shader setup.
/// `extra.use_geometry_shader` must be 0 and `extra.separable_shader` 1 (locations are needed to
/// match the fragment inputs).
[[nodiscard]] ShaderCompileResult CompileVertexShader(
    const Instance& instance, const Pica::ShaderSetup& setup,
    const Pica::Shader::Generator::PicaVSConfig& config,
    const Pica::Shader::Generator::ExtraVSConfig& extra);

/// Compiles the trivial (pass-through) vertex shader used for software vertex processing.
/// Inputs are float attributes at the Pica::Shader::Generator::ATTRIBUTE_* locations.
[[nodiscard]] ShaderCompileResult CompileTrivialVertexShader(const Instance& instance,
                                                             bool use_clip_planes);

/// Steps of shader and pipeline creation timed by CompileTimer (performance investigation).
enum class CompileStep : u32 {
    Glslang,     ///< GLSL to SPIR-V
    SpirvCross,  ///< SPIR-V to MSL
    MslLibrary,  ///< MTLDevice newLibrary (MSL front end, macOS shader cache lookup)
    Pipeline,    ///< MTLDevice newRenderPipelineState
    Count,
};

/// Process-wide totals of a CompileStep: time in nanoseconds, number of calls, slowest call.
struct CompileStepTotals {
    u64 ns;
    u64 count;
    u64 max_ns;
};

[[nodiscard]] CompileStepTotals GetCompileStepTotals(CompileStep step);

/// Adds the lifetime of the object to the totals of `step`.
class CompileTimer {
public:
    explicit CompileTimer(CompileStep step);
    ~CompileTimer();
    CompileTimer(const CompileTimer&) = delete;
    CompileTimer& operator=(const CompileTimer&) = delete;

private:
    CompileStep step;
    u64 start_ns;
};

} // namespace Metal
