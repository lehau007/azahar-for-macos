// Copyright 2023-2026 Citra Emulator Project / Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <string_view>
#include "video_core/shader/generator/pica_fs_config.h"

namespace Pica::Shader::Generator::GLSL {

/// Metal: name of the GLSL helper `float mtl_precise_divide(float mtl_dividend, float
/// mtl_divisor)` defined by fragment shaders that need a correctly rounded division (W-buffer,
/// D16 depth output). Metal fragment shaders are compiled with fast math, where the division
/// operator is approximate; Metal::SpirvToMsl replaces the body of the helper with
/// precise::divide. A shader whose helper does not survive the translation (inlined by the
/// SPIR-V optimizer) is compiled without fast math instead.
constexpr std::string_view MetalPreciseDivide = "mtl_precise_divide";

class FragmentModule {
public:
    /// `msl`: Metal only, write MSL (see msl_prelude.h) instead of GLSL. Not for shadow rendering.
    explicit FragmentModule(const FSConfig& config, const UserConfig& user, const Profile& profile,
                            bool msl = false);
    ~FragmentModule();

    /// Emits GLSL source corresponding to the provided pica fragment configuration
    std::string Generate();

private:
    /// Writes main()
    void WriteMain();

    /// MSL: declares the uniform block, the shader struct with the resources, inputs and outputs
    /// around the generated functions, and the entry point.
    std::string WrapMsl();

    /// Integer remainder `a % b` (MSL: smod, the SPIR-V OpSMod of the GLSL operator).
    std::string IntMod(std::string_view a, std::string_view b) const;

    /// Undos the host perspective transformation and applies the PICA one
    void WriteDepth();

    /// Emits code to emulate the scissor rectangle
    void WriteScissor();

    /// Writes the code to emulate fragment lighting
    void WriteLighting();

    /// Writes the code to emulate fog
    void WriteFog();

    /// Writes the code to emulate gas rendering
    void WriteGas();

    /// Writes the code to emulate shadow-map rendering
    void WriteShadow();

    /// Writes the code to emulate logic ops in the fragment shader
    void WriteLogicOp();

    /// Metal: the whole PICA output merger (alpha blending or logic op) on 8-bit integer channels,
    /// with the destination read through framebuffer fetch, and exact truncation to the color
    /// buffer format, matching the software rasterizer bit for bit.
    void WriteMetalOutputMerger();

    /// Metal: the same with int32 math (AZAHAR_MTL_EXP_INT_MERGE).
    void WriteMetalIntegerOutputMerger();

    /// Metal: writes gl_FragDepth truncated to the depth buffer precision like the PICA.
    void WriteMetalDepthOutput();

    /// Metal: true if the shader defines and calls the MetalPreciseDivide helper.
    bool UsesMetalPreciseDivide() const;

    /// Writes the code to emulate PICA min/max blending factors
    void WriteBlending();

    /// Returns the specified TEV stage source component(s)
    std::string GetSource(Pica::TexturingRegs::TevStageConfig::Source source, u32 tev_index);

    /// Writes the color components to use for the specified TEV stage color modifier
    void AppendColorModifier(Pica::TexturingRegs::TevStageConfig::ColorModifier modifier,
                             Pica::TexturingRegs::TevStageConfig::Source source, u32 tev_index);

    /// Writes the alpha component to use for the specified TEV stage alpha modifier
    void AppendAlphaModifier(Pica::TexturingRegs::TevStageConfig::AlphaModifier modifier,
                             Pica::TexturingRegs::TevStageConfig::Source source, u32 tev_index);

    /// Writes the combiner function for the color components for the specified TEV stage operation
    void AppendColorCombiner(Pica::TexturingRegs::TevStageConfig::Operation operation);

    /// Writes the combiner function for the alpha component for the specified TEV stage operation
    void AppendAlphaCombiner(Pica::TexturingRegs::TevStageConfig::Operation operation);

    /// Writes the if-statement condition used to evaluate alpha testing
    void WriteAlphaTestCondition(Pica::FramebufferRegs::CompareFunc func);

    /// Writes the code to emulate the specified TEV stage
    void WriteTevStage(u32 index);

    void AppendProcTexShiftOffset(std::string_view v, Pica::TexturingRegs::ProcTexShift mode,
                                  Pica::TexturingRegs::ProcTexClamp clamp_mode);

    void AppendProcTexClamp(std::string_view var, Pica::TexturingRegs::ProcTexClamp mode);

    void AppendProcTexCombineAndMap(Pica::TexturingRegs::ProcTexCombiner combiner,
                                    std::string_view offset);

    void DefineExtensions();
    void DefineInterface();
    void DefineBindingsVK();
    void DefineBindingsGL();
    void DefineHelpers();
    void DefineLightingHelpers();
    void DefineShadowHelpers();
    void DefineProcTexSampler();
    void DefineTexUnitSampler(u32 i);

    /// Metal: TEV combiner with the integer math of the PICA over `inputs`_1..3, computed exactly
    /// with integer-valued floats. `type` is vec3 or float.
    void AppendMetalCombiner(Pica::TexturingRegs::TevStageConfig::Operation operation,
                             std::string_view inputs, std::string_view type);

    /// Metal: the same with int32 math (AZAHAR_MTL_EXP_INT_MERGE).
    void AppendMetalIntegerCombiner(Pica::TexturingRegs::TevStageConfig::Operation operation,
                                    std::string_view inputs, std::string_view int_type,
                                    std::string_view float_type);

    /// Metal: writes the border color / wrap mode emulation of a texture unit and returns the
    /// name of the coordinate its 2D lookup has to use.
    std::string WriteMetalTexCoordWrap(u32 texture_unit, const std::string& coord);

private:
    FSConfig config;
    const UserConfig& user;
    const Profile& profile;
    const bool msl;
    std::string out;
    bool use_blend_fallback{};
    bool use_fragment_shader_interlock{};
    bool use_fragment_shader_barycentric{};
    bool use_framebuffer_fetch{}; ///< Metal: `fb_color` subpass input ([[color(0)]])
    bool metal_output_merger{};   ///< Metal: output merger emulated in the shader
    /// Metal: blend configs as requested by the guest (before ApplyProfile, which may disable
    /// min/max emulation and lose the equation).
    BlendConfig metal_rgb_blend{};
    BlendConfig metal_alpha_blend{};
};

/**
 * Generates the GLSL fragment shader program source code for the current Pica state
 * @param config ShaderCacheKey object generated for the current Pica state, used for the shader
 *               configuration (NOTE: Use state in this struct only, not the Pica registers!)
 * @returns String of the shader source code
 */
std::string GenerateFragmentShader(const FSConfig& config, const UserConfig& user,
                                   const Profile& profile);

/**
 * Metal: the same shader written in MSL (see msl_prelude.h), entry point main0. The profile must be
 * a Metal one and the configuration must not be shadow rendering.
 */
std::string GenerateFragmentShaderMSL(const FSConfig& config, const UserConfig& user,
                                      const Profile& profile);

} // namespace Pica::Shader::Generator::GLSL
