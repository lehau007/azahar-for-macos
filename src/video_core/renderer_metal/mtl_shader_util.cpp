// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <exception>
#include <memory>
#include <mutex>
#include <SPIRV/GlslangToSpv.h>
#include <fmt/format.h>
#include <glslang/Include/ResourceLimits.h>
#include <glslang/Public/ShaderLang.h>
#include <spirv_msl.hpp>

#include "common/logging/log.h"
#include "common/settings.h"
#include "video_core/pica/shader_setup.h"
#include "video_core/renderer_metal/mtl_instance.h"
#include "video_core/renderer_metal/mtl_shader_util.h"
#include "video_core/shader/generator/glsl_fs_shader_gen.h"
#include "video_core/shader/generator/glsl_shader_gen.h"
#include "video_core/shader/generator/metal_experiment.h"
#include "video_core/shader/generator/shader_gen.h"

namespace Metal {

namespace {

/// MSL version targeted by SPIRV-Cross and the runtime compiler (macOS 13 supports MSL 3.0).
constexpr u32 MslMajor = 3;
constexpr u32 MslMinor = 0;

/// Body of the GLSL::MetalPreciseDivide helper as SPIRV-Cross emits it, and its replacement.
constexpr std::string_view PreciseDivideBody = "return mtl_dividend / mtl_divisor;";
constexpr std::string_view PreciseDivideCall = "precise::divide(mtl_dividend, mtl_divisor)";

/// Makes the division of the GLSL::MetalPreciseDivide helper correctly rounded in every math
/// mode. Leaves the source unchanged if the helper is not there.
void UsePreciseDivide(std::string& msl) {
    const std::size_t pos = msl.find(PreciseDivideBody);
    if (pos != std::string::npos) {
        msl.replace(pos, PreciseDivideBody.size(), fmt::format("return {};", PreciseDivideCall));
    }
}

/// Default math mode of the generated shaders of a stage.
MslMath StageMath(ShaderStage stage) {
    // Vertex shaders stay precise: positions must be invariant between programs and their
    // snapping to the PICA sub-pixel grid must match the software rasterizer. Fragment shaders
    // use fast math: the exact parts (TEV combiners, output merger, depth) are written so that
    // the optimizations cannot change them, see FragmentModule.
    static const bool precise_fragment =
        Pica::Shader::Generator::MetalExperiment("AZAHAR_MTL_EXP_PRECISE_MATH");
    return stage == ShaderStage::Fragment && !precise_fragment ? MslMath::Fast
                                                                : MslMath::Precise;
}

void SetMathMode(MTL::CompileOptions* options, MslMath math) {
    static const bool fast_everywhere =
        Pica::Shader::Generator::MetalExperiment("AZAHAR_MTL_EXP_FAST_MATH");
    if (fast_everywhere || math == MslMath::Precise) {
        // fastMathEnabled = NO is MTLMathModeSafe with precise math functions.
        options->setFastMathEnabled(fast_everywhere);
        return;
    }
    if (__builtin_available(macOS 15.0, iOS 18.0, *)) {
        // Relaxed is Fast without the assumption that Inf and NaN do not occur (lighting and fog
        // can produce them, and Fast leaves the result of e.g. clamp(NaN) undefined). Division
        // is approximate in both, hence MetalPreciseDivide.
        options->setMathMode(MTL::MathModeRelaxed);
        options->setMathFloatingPointFunctions(MTL::MathFloatingPointFunctionsFast);
    } else {
        options->setFastMathEnabled(true);
    }
}

// Same limits as the Vulkan backend (vk_shader_util.cpp).
constexpr TBuiltInResource DefaultTBuiltInResource = {
    .maxLights = 32,
    .maxClipPlanes = 6,
    .maxTextureUnits = 32,
    .maxTextureCoords = 32,
    .maxVertexAttribs = 64,
    .maxVertexUniformComponents = 4096,
    .maxVaryingFloats = 64,
    .maxVertexTextureImageUnits = 32,
    .maxCombinedTextureImageUnits = 80,
    .maxTextureImageUnits = 32,
    .maxFragmentUniformComponents = 4096,
    .maxDrawBuffers = 32,
    .maxVertexUniformVectors = 128,
    .maxVaryingVectors = 8,
    .maxFragmentUniformVectors = 16,
    .maxVertexOutputVectors = 16,
    .maxFragmentInputVectors = 15,
    .minProgramTexelOffset = -8,
    .maxProgramTexelOffset = 7,
    .maxClipDistances = 8,
    .maxComputeWorkGroupCountX = 65535,
    .maxComputeWorkGroupCountY = 65535,
    .maxComputeWorkGroupCountZ = 65535,
    .maxComputeWorkGroupSizeX = 1024,
    .maxComputeWorkGroupSizeY = 1024,
    .maxComputeWorkGroupSizeZ = 64,
    .maxComputeUniformComponents = 1024,
    .maxComputeTextureImageUnits = 16,
    .maxComputeImageUniforms = 8,
    .maxComputeAtomicCounters = 8,
    .maxComputeAtomicCounterBuffers = 1,
    .maxVaryingComponents = 60,
    .maxVertexOutputComponents = 64,
    .maxGeometryInputComponents = 64,
    .maxGeometryOutputComponents = 128,
    .maxFragmentInputComponents = 128,
    .maxImageUnits = 8,
    .maxCombinedImageUnitsAndFragmentOutputs = 8,
    .maxCombinedShaderOutputResources = 8,
    .maxImageSamples = 0,
    .maxVertexImageUniforms = 0,
    .maxTessControlImageUniforms = 0,
    .maxTessEvaluationImageUniforms = 0,
    .maxGeometryImageUniforms = 0,
    .maxFragmentImageUniforms = 8,
    .maxCombinedImageUniforms = 8,
    .maxGeometryTextureImageUnits = 16,
    .maxGeometryOutputVertices = 256,
    .maxGeometryTotalOutputComponents = 1024,
    .maxGeometryUniformComponents = 1024,
    .maxGeometryVaryingComponents = 64,
    .maxTessControlInputComponents = 128,
    .maxTessControlOutputComponents = 128,
    .maxTessControlTextureImageUnits = 16,
    .maxTessControlUniformComponents = 1024,
    .maxTessControlTotalOutputComponents = 4096,
    .maxTessEvaluationInputComponents = 128,
    .maxTessEvaluationOutputComponents = 128,
    .maxTessEvaluationTextureImageUnits = 16,
    .maxTessEvaluationUniformComponents = 1024,
    .maxTessPatchComponents = 120,
    .maxPatchVertices = 32,
    .maxTessGenLevel = 64,
    .maxViewports = 16,
    .maxVertexAtomicCounters = 0,
    .maxTessControlAtomicCounters = 0,
    .maxTessEvaluationAtomicCounters = 0,
    .maxGeometryAtomicCounters = 0,
    .maxFragmentAtomicCounters = 8,
    .maxCombinedAtomicCounters = 8,
    .maxAtomicCounterBindings = 1,
    .maxVertexAtomicCounterBuffers = 0,
    .maxTessControlAtomicCounterBuffers = 0,
    .maxTessEvaluationAtomicCounterBuffers = 0,
    .maxGeometryAtomicCounterBuffers = 0,
    .maxFragmentAtomicCounterBuffers = 1,
    .maxCombinedAtomicCounterBuffers = 1,
    .maxAtomicCounterBufferSize = 16384,
    .maxTransformFeedbackBuffers = 4,
    .maxTransformFeedbackInterleavedComponents = 64,
    .maxCullDistances = 8,
    .maxCombinedClipAndCullDistances = 8,
    .maxSamples = 4,
    .maxMeshOutputVerticesNV = 256,
    .maxMeshOutputPrimitivesNV = 512,
    .maxMeshWorkGroupSizeX_NV = 32,
    .maxMeshWorkGroupSizeY_NV = 1,
    .maxMeshWorkGroupSizeZ_NV = 1,
    .maxTaskWorkGroupSizeX_NV = 32,
    .maxTaskWorkGroupSizeY_NV = 1,
    .maxTaskWorkGroupSizeZ_NV = 1,
    .maxMeshViewCountNV = 4,
    .maxDualSourceDrawBuffersEXT = 1,
    .limits =
        TLimits{
            .nonInductiveForLoops = 1,
            .whileLoops = 1,
            .doWhileLoops = 1,
            .generalUniformIndexing = 1,
            .generalAttributeMatrixVectorIndexing = 1,
            .generalVaryingIndexing = 1,
            .generalSamplerIndexing = 1,
            .generalVariableIndexing = 1,
            .generalConstantMatrixVectorIndexing = 1,
        },
};

bool InitializeGlslang() {
    static std::once_flag flag;
    static bool initialized = false;
    std::call_once(flag, [] {
        // InitializeProcess is reference counted, so this coexists with the Vulkan backend.
        initialized = glslang::InitializeProcess();
        if (initialized) {
            std::atexit([] { glslang::FinalizeProcess(); });
        }
    });
    return initialized;
}

void SetError(std::string* error, std::string message) {
    if (error) {
        *error = std::move(message);
    }
}

struct BindingDesc {
    u32 set;
    u32 binding;
    u32 count;
    u32 msl_buffer;
    u32 msl_texture;
    u32 msl_sampler;
};

// See the table in mtl_shader_util.h. Bindings not used by a shader are ignored by SPIRV-Cross.
constexpr std::array VertexBindings{
    BindingDesc{0, 0, 1, ShaderBinding::VSPicaUniforms, 0, 0},
    BindingDesc{0, 1, 1, ShaderBinding::VSUniforms, 0, 0},
};

constexpr std::array FragmentBindings{
    BindingDesc{0, 2, 1, ShaderBinding::FSUniforms, 0, 0},
    BindingDesc{0, 3, 1, 0, ShaderBinding::LutLF, 0},
    BindingDesc{0, 4, 1, 0, ShaderBinding::LutRG, 0},
    BindingDesc{0, 5, 1, 0, ShaderBinding::LutRGBA, 0},
    BindingDesc{1, 0, 6, 0, ShaderBinding::Tex0, ShaderBinding::Tex0},
    BindingDesc{1, 1, 1, 0, ShaderBinding::Tex1, ShaderBinding::Tex1},
    BindingDesc{1, 2, 1, 0, ShaderBinding::Tex2, ShaderBinding::Tex2},
    BindingDesc{1, 3, 1, 0, ShaderBinding::TexColor, ShaderBinding::TexColor},
    BindingDesc{2, 0, 1, ShaderBinding::ShadowBufferAtomic, ShaderBinding::ShadowBuffer, 0},
    BindingDesc{2, 1, 1, 0, ShaderBinding::TexNormal, ShaderBinding::TexNormal},
};

std::string NSErrorText(NS::Error* error) {
    if (!error) {
        return "unknown error";
    }
    const NS::String* desc = error->localizedDescription();
    return desc ? std::string{desc->utf8String()} : std::string{"unknown error"};
}

} // Anonymous namespace

Pica::Shader::Profile MakeShaderProfile(const Instance& instance) {
    return Pica::Shader::Profile{
        .enable_accurate_mul = false,
        // Explicit locations are required so stage interfaces match by [[user(locnN)]].
        .has_separable_shaders = true,
        .has_clip_planes = true,
        .has_geometry_shader = false,
        // Metal only has transparent/opaque black and opaque white border colors.
        .has_custom_border_color = false,
        // SPIRV-Cross maps SPV_EXT_fragment_shader_interlock to raster order groups.
        .has_fragment_shader_interlock = instance.SupportsRasterOrderGroups(),
        .has_fragment_shader_barycentric = false,
        // MTLBlendOperationMin/Max ignore the factors, like Vulkan.
        .has_blend_minmax_factor = false,
        .has_minus_one_to_one_range = false,
        .has_logic_op = false,
        .has_gl_ext_framebuffer_fetch = false,
        .has_gl_arm_framebuffer_fetch = false,
        .has_gl_nv_fragment_shader_interlock = false,
        .has_gl_intel_fragment_shader_ordering = false,
        .has_gl_nv_fragment_shader_barycentric = false,
        .vk_disable_spirv_optimizer = Settings::values.disable_spirv_optimizer.GetValue(),
        .vk_use_spirv_generator = Settings::values.spirv_shader_gen.GetValue(),
        .vk_format_traits = {},
        // The GLSL generators must emit the Vulkan dialect (descriptor sets) for glslang.
        .is_vulkan = true,
        .is_metal = true,
    };
}

namespace {

struct AtomicTotals {
    std::atomic<u64> ns{0};
    std::atomic<u64> count{0};
    std::atomic<u64> max_ns{0};
};

std::array<AtomicTotals, static_cast<std::size_t>(CompileStep::Count)> compile_totals;

u64 NowNs() {
    return static_cast<u64>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                std::chrono::steady_clock::now().time_since_epoch())
                                .count());
}

} // Anonymous namespace

CompileStepTotals GetCompileStepTotals(CompileStep step) {
    const AtomicTotals& totals = compile_totals[static_cast<std::size_t>(step)];
    return {totals.ns.load(), totals.count.load(), totals.max_ns.load()};
}

CompileTimer::CompileTimer(CompileStep step_) : step{step_}, start_ns{NowNs()} {}

CompileTimer::~CompileTimer() {
    const u64 elapsed = NowNs() - start_ns;
    AtomicTotals& totals = compile_totals[static_cast<std::size_t>(step)];
    totals.ns += elapsed;
    ++totals.count;
    u64 max = totals.max_ns.load();
    while (elapsed > max && !totals.max_ns.compare_exchange_weak(max, elapsed)) {
    }
}

std::vector<u32> CompileGlslToSpirv(std::string_view glsl, ShaderStage stage, std::string* error) {
    const CompileTimer timer{CompileStep::Glslang};
    if (!InitializeGlslang()) {
        SetError(error, "Failed to initialize glslang");
        return {};
    }

    const EShMessages messages =
        static_cast<EShMessages>(EShMsgDefault | EShMsgSpvRules | EShMsgVulkanRules);
    const EShLanguage lang =
        stage == ShaderStage::Vertex ? EShLanguage::EShLangVertex : EShLanguage::EShLangFragment;
    const char* source = glsl.data();
    const int source_length = static_cast<int>(glsl.size());

    auto shader = std::make_unique<glslang::TShader>(lang);
    shader->setEnvTarget(glslang::EShTargetSpv,
                         glslang::EShTargetLanguageVersion::EShTargetSpv_1_3);
    shader->setStringsWithLengths(&source, &source_length, 1);

    glslang::TShader::ForbidIncluder includer;
    if (!shader->parse(&DefaultTBuiltInResource, 450, ECoreProfile, false, true, messages,
                       includer)) {
        SetError(error, fmt::format("glslang parse failed:\n{}\n{}", shader->getInfoLog(),
                                    shader->getInfoDebugLog()));
        return {};
    }

    auto program = std::make_unique<glslang::TProgram>();
    program->addShader(shader.get());
    if (!program->link(messages)) {
        SetError(error, fmt::format("glslang link failed:\n{}\n{}", program->getInfoLog(),
                                    program->getInfoDebugLog()));
        return {};
    }

    glslang::TIntermediate* intermediate = program->getIntermediate(lang);
    std::vector<u32> spirv;
    spv::SpvBuildLogger logger;
    glslang::SpvOptions options;
    options.disableOptimizer = Settings::values.disable_spirv_optimizer.GetValue();
    options.validate = false;
    options.optimizeSize = true;
    glslang::GlslangToSpv(*intermediate, spirv, &logger, &options);

    const std::string spv_messages = logger.getAllMessages();
    if (!spv_messages.empty()) {
        LOG_DEBUG(Render, "SPIR-V conversion messages: {}", spv_messages);
    }
    if (spirv.empty()) {
        SetError(error, fmt::format("glslang produced no SPIR-V: {}", spv_messages));
    }
    return spirv;
}

std::string SpirvToMsl(std::span<const u32> spirv, ShaderStage stage, std::string* error) {
    const CompileTimer timer{CompileStep::SpirvCross};
    if (spirv.empty()) {
        SetError(error, "Empty SPIR-V module");
        return {};
    }
    try {
        spirv_cross::CompilerMSL compiler{spirv.data(), spirv.size()};

        spirv_cross::CompilerMSL::Options options;
        options.platform = spirv_cross::CompilerMSL::Options::macOS;
        options.set_msl_version(MslMajor, MslMinor);
        options.texture_buffer_native = true;
        options.enable_decoration_binding = false;
        options.argument_buffers = false;
        options.pad_fragment_output_components = true;
        options.enable_point_size_builtin = false;
        // Row alignment (bytes) of the linear r32ui texture backing emulated image atomics.
        // 256 is a multiple of minimumLinearTextureAlignmentForPixelFormat on every Mac GPU.
        options.r32ui_linear_texture_alignment = 256;
        // Subpass inputs (fb_color, Metal-only logic op / min-max blend emulation in the GLSL
        // generator) become programmable blending inputs: [[color(input_attachment_index)]].
        options.use_framebuffer_fetch_subpasses = true;
        compiler.set_msl_options(options);

        spirv_cross::CompilerGLSL::Options common = compiler.get_common_options();
        common.vertex.flip_vert_y = false;
        common.vertex.fixup_clipspace = false;
        compiler.set_common_options(common);

        const spv::ExecutionModel model = stage == ShaderStage::Vertex
                                              ? spv::ExecutionModelVertex
                                              : spv::ExecutionModelFragment;
        const auto entry_points = compiler.get_entry_points_and_stages();
        if (entry_points.empty() || entry_points[0].execution_model != model) {
            SetError(error, "SPIR-V module has no entry point for the requested stage");
            return {};
        }

        const std::span<const BindingDesc> bindings =
            stage == ShaderStage::Vertex ? std::span<const BindingDesc>{VertexBindings}
                                         : std::span<const BindingDesc>{FragmentBindings};
        for (const BindingDesc& desc : bindings) {
            spirv_cross::MSLResourceBinding binding{};
            binding.stage = model;
            binding.desc_set = desc.set;
            binding.binding = desc.binding;
            binding.count = desc.count;
            binding.msl_buffer = desc.msl_buffer;
            binding.msl_texture = desc.msl_texture;
            binding.msl_sampler = desc.msl_sampler;
            compiler.add_msl_resource_binding(binding);
        }

        std::string msl = compiler.compile();
        if (msl.empty()) {
            SetError(error, "SPIRV-Cross produced no MSL");
        }
        UsePreciseDivide(msl);
        return msl;
    } catch (const std::exception& e) {
        SetError(error, fmt::format("SPIRV-Cross failed: {}", e.what()));
        return {};
    }
}

ShaderCompileResult CompileMsl(const Instance& instance, std::string_view msl,
                               std::string_view entry_point, MslMath math) {
    ShaderCompileResult result{.function = {}, .msl = std::string{msl}, .error = {}};
    MTL::Device* device = instance.GetDevice();
    if (!device) {
        result.error = "No Metal device";
        return result;
    }

    AutoreleasePool pool;
    Ref<MTL::CompileOptions> options = Adopt(MTL::CompileOptions::alloc()->init());
    options->setLanguageVersion(MTL::LanguageVersion3_0);
    SetMathMode(options.get(), math);
    // The vertex generators mark gl_Position invariant.
    options->setPreserveInvariance(true);

    const CompileTimer timer{CompileStep::MslLibrary};
    NS::Error* error = nullptr;
    Ref<MTL::Library> library =
        Adopt(device->newLibrary(MakeNSString(msl), options.get(), &error));
    if (!library) {
        result.error = fmt::format("MSL compilation failed: {}", NSErrorText(error));
        return result;
    }

    result.function = Adopt(library->newFunction(MakeNSString(entry_point)));
    if (!result.function) {
        result.error = fmt::format("MSL library has no function named '{}'", entry_point);
    }
    return result;
}

ShaderCompileResult CompileSpirv(const Instance& instance, std::span<const u32> spirv,
                                 ShaderStage stage) {
    std::string error;
    const std::string msl = SpirvToMsl(spirv, stage, &error);
    if (msl.empty()) {
        return {.function = {}, .msl = {}, .error = std::move(error)};
    }
    return CompileMsl(instance, msl, "main0", StageMath(stage));
}

ShaderCompileResult CompileGlsl(const Instance& instance, std::string_view glsl,
                                ShaderStage stage) {
    if (glsl.empty()) {
        return {.function = {}, .msl = {}, .error = "Shader generator returned no code"};
    }
    std::string error;
    const std::vector<u32> spirv = CompileGlslToSpirv(glsl, stage, &error);
    if (spirv.empty()) {
        // Keep the GLSL source for diagnostics.
        return {.function = {}, .msl = std::string{glsl}, .error = std::move(error)};
    }
    const std::string msl = SpirvToMsl(spirv, stage, &error);
    if (msl.empty()) {
        return {.function = {}, .msl = {}, .error = std::move(error)};
    }
    MslMath math = StageMath(stage);
    if (math == MslMath::Fast &&
        glsl.find(Pica::Shader::Generator::GLSL::MetalPreciseDivide) != std::string_view::npos &&
        msl.find(PreciseDivideCall) == std::string::npos) {
        // The helper was inlined (SPIR-V optimizer enabled) or not called: without
        // precise::divide its divisions would be approximate with fast math.
        LOG_DEBUG(Render, "Fragment shader compiled without fast math (no precise::divide)");
        math = MslMath::Precise;
    }
    return CompileMsl(instance, msl, "main0", math);
}

bool UseGlslang() {
    static const bool glslang = Pica::Shader::Generator::MetalExperiment("AZAHAR_MTL_EXP_GLSLANG");
    return glslang;
}

namespace {

/// Compiles MSL written by the generators (entry point main0) with the math mode of the stage.
ShaderCompileResult CompileGeneratedMsl(const Instance& instance, std::string_view msl,
                                        ShaderStage stage) {
    if (msl.empty()) {
        return {.function = {}, .msl = {}, .error = "Shader generator returned no code"};
    }
    return CompileMsl(instance, msl, "main0", StageMath(stage));
}

} // Anonymous namespace

ShaderCompileResult CompileFragmentShader(const Instance& instance,
                                          const Pica::Shader::FSConfig& config,
                                          const Pica::Shader::UserConfig& user) {
    return CompileFragmentShader(instance, MakeShaderProfile(instance), config, user);
}

ShaderCompileResult CompileFragmentShader(const Instance& instance,
                                          const Pica::Shader::Profile& profile,
                                          const Pica::Shader::FSConfig& config,
                                          const Pica::Shader::UserConfig& user) {
    namespace GLSL = Pica::Shader::Generator::GLSL;
    // Every shader goes through the GLSL generator (FragmentModule): the Metal output merger
    // emulation (blending and logic ops through framebuffer fetch, exact truncation to the color
    // and depth formats) and the custom normal maps exist only there, so the sirit SPIR-V
    // generator is not used. Shadow rendering shaders (image atomics / raster order groups on
    // shadow_buffer) keep the GLSL -> SPIR-V -> MSL path; their interface with the vertex shader
    // is the same in both.
    if (!UseGlslang() && !config.framebuffer.shadow_rendering) {
        return CompileGeneratedMsl(instance, GLSL::GenerateFragmentShaderMSL(config, user, profile),
                                   ShaderStage::Fragment);
    }
    return CompileGlsl(instance, GLSL::GenerateFragmentShader(config, user, profile),
                       ShaderStage::Fragment);
}

std::string GenerateVertexShaderSource(const Pica::ShaderSetup& setup,
                                       const Pica::Shader::Generator::PicaVSConfig& config,
                                       const Pica::Shader::Generator::ExtraVSConfig& extra) {
    namespace GLSL = Pica::Shader::Generator::GLSL;
    if (extra.use_geometry_shader) {
        return {};
    }
    return UseGlslang() ? GLSL::GenerateVertexShader(setup, config, extra)
                        : GLSL::GenerateVertexShaderMSL(setup, config, extra);
}

ShaderCompileResult CompileVertexShaderSource(const Instance& instance, std::string_view source) {
    return UseGlslang() ? CompileGlsl(instance, source, ShaderStage::Vertex)
                        : CompileGeneratedMsl(instance, source, ShaderStage::Vertex);
}

ShaderCompileResult CompileVertexShader(const Instance& instance, const Pica::ShaderSetup& setup,
                                        const Pica::Shader::Generator::PicaVSConfig& config,
                                        const Pica::Shader::Generator::ExtraVSConfig& extra) {
    if (extra.use_geometry_shader) {
        return {.function = {}, .msl = {}, .error = "Metal has no geometry shaders"};
    }
    return CompileVertexShaderSource(instance, GenerateVertexShaderSource(setup, config, extra));
}

ShaderCompileResult CompileTrivialVertexShader(const Instance& instance, bool use_clip_planes) {
    namespace GLSL = Pica::Shader::Generator::GLSL;
    if (UseGlslang()) {
        return CompileGlsl(instance,
                           GLSL::GenerateTrivialVertexShader(use_clip_planes, true,
                                                             /*snap_vertices=*/true),
                           ShaderStage::Vertex);
    }
    return CompileGeneratedMsl(instance,
                               GLSL::GenerateTrivialVertexShaderMSL(use_clip_planes,
                                                                    /*snap_vertices=*/true),
                               ShaderStage::Vertex);
}

} // namespace Metal
