// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// T4: shader generation -> MSL -> MTLLibrary (Agent C).
//
// Random fragment configurations are drawn only from valid enum values so the shader generators
// never hit an unreachable path. The seed is fixed: a failure is reproducible by its index.

#include <cstring>
#include <random>
#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>
#include <nihstro/inline_assembly.h>

#include "tests/video_core/metal/harness.h"
#include "video_core/pica/regs_internal.h"
#include "video_core/pica/shader_setup.h"
#include "video_core/renderer_metal/mtl_instance.h"
#include "video_core/renderer_metal/mtl_shader_util.h"
#include "video_core/shader/generator/pica_fs_config.h"
#include "video_core/shader/generator/shader_gen.h"

using namespace MetalTest;
using Pica::FramebufferRegs;
using Pica::LightingRegs;
using Pica::TexturingRegs;

namespace {

class Rng {
public:
    explicit Rng(u32 seed) : engine{seed} {}

    u32 Range(u32 max_inclusive) {
        return std::uniform_int_distribution<u32>{0, max_inclusive}(engine);
    }
    bool Chance(u32 percent) {
        return Range(99) < percent;
    }
    template <typename T, std::size_t N>
    T Pick(const std::array<T, N>& values) {
        return values[Range(N - 1)];
    }

private:
    std::mt19937 engine;
};

void RandomizeTevStage(Rng& rng, TexturingRegs::TevStageConfig& stage) {
    using Stage = TexturingRegs::TevStageConfig;
    constexpr std::array sources{Stage::Source::PrimaryColor,
                                 Stage::Source::PrimaryFragmentColor,
                                 Stage::Source::SecondaryFragmentColor,
                                 Stage::Source::Texture0,
                                 Stage::Source::Texture1,
                                 Stage::Source::Texture2,
                                 Stage::Source::Texture3,
                                 Stage::Source::PreviousBuffer,
                                 Stage::Source::Constant,
                                 Stage::Source::Previous};
    constexpr std::array color_modifiers{
        Stage::ColorModifier::SourceColor,      Stage::ColorModifier::OneMinusSourceColor,
        Stage::ColorModifier::SourceAlpha,      Stage::ColorModifier::OneMinusSourceAlpha,
        Stage::ColorModifier::SourceRed,        Stage::ColorModifier::OneMinusSourceRed,
        Stage::ColorModifier::SourceGreen,      Stage::ColorModifier::OneMinusSourceGreen,
        Stage::ColorModifier::SourceBlue,       Stage::ColorModifier::OneMinusSourceBlue};

    stage.color_source1.Assign(rng.Pick(sources));
    stage.color_source2.Assign(rng.Pick(sources));
    stage.color_source3.Assign(rng.Pick(sources));
    stage.alpha_source1.Assign(rng.Pick(sources));
    stage.alpha_source2.Assign(rng.Pick(sources));
    stage.alpha_source3.Assign(rng.Pick(sources));
    stage.color_modifier1.Assign(rng.Pick(color_modifiers));
    stage.color_modifier2.Assign(rng.Pick(color_modifiers));
    stage.color_modifier3.Assign(rng.Pick(color_modifiers));
    stage.alpha_modifier1.Assign(static_cast<Stage::AlphaModifier>(rng.Range(7)));
    stage.alpha_modifier2.Assign(static_cast<Stage::AlphaModifier>(rng.Range(7)));
    stage.alpha_modifier3.Assign(static_cast<Stage::AlphaModifier>(rng.Range(7)));
    stage.color_op.Assign(static_cast<Stage::Operation>(rng.Range(9)));
    // Dot3_RGBA is only valid as a color operation.
    stage.alpha_op.Assign(static_cast<Stage::Operation>(rng.Range(5)));
    if (rng.Chance(20)) {
        stage.alpha_op.Assign(static_cast<Stage::Operation>(8 + rng.Range(1)));
    }
    stage.color_scale.Assign(rng.Range(2));
    stage.alpha_scale.Assign(rng.Range(2));
    stage.const_color = rng.Range(0xFFFFFFFF);
}

void RandomizeLighting(Rng& rng, LightingRegs& lighting) {
    constexpr std::array configs{LightingRegs::LightingConfig::Config0,
                                 LightingRegs::LightingConfig::Config1,
                                 LightingRegs::LightingConfig::Config2,
                                 LightingRegs::LightingConfig::Config3,
                                 LightingRegs::LightingConfig::Config4,
                                 LightingRegs::LightingConfig::Config5,
                                 LightingRegs::LightingConfig::Config6,
                                 LightingRegs::LightingConfig::Config7};
    constexpr std::array scales{LightingRegs::LightingScale::Scale1, LightingRegs::LightingScale::Scale2,
                                LightingRegs::LightingScale::Scale4, LightingRegs::LightingScale::Scale8,
                                LightingRegs::LightingScale::Scale1_4,
                                LightingRegs::LightingScale::Scale1_2};

    lighting.disable.Assign(0);
    lighting.max_light_index.Assign(rng.Range(7));
    lighting.config0.enable_shadow.Assign(rng.Chance(30));
    lighting.config0.enable_primary_alpha.Assign(rng.Chance(50));
    lighting.config0.enable_secondary_alpha.Assign(rng.Chance(50));
    lighting.config0.config.Assign(rng.Pick(configs));
    lighting.config0.shadow_primary.Assign(rng.Chance(50));
    lighting.config0.shadow_secondary.Assign(rng.Chance(50));
    lighting.config0.shadow_invert.Assign(rng.Chance(50));
    lighting.config0.shadow_alpha.Assign(rng.Chance(50));
    lighting.config0.bump_selector.Assign(rng.Range(2));
    lighting.config0.shadow_selector.Assign(rng.Range(2));
    lighting.config0.clamp_highlights.Assign(rng.Chance(50));
    lighting.config0.bump_mode.Assign(static_cast<LightingRegs::LightingBumpMode>(rng.Range(2)));
    lighting.config0.disable_bump_renorm.Assign(rng.Chance(50));
    lighting.config1.raw = rng.Range(0xFFFFFFFF) & 0xFF7BFFFF; // keep reserved bits clear

    for (u32 i = 0; i < 8; ++i) {
        auto& light = lighting.light[i];
        light.config.directional.Assign(rng.Chance(50));
        light.config.two_sided_diffuse.Assign(rng.Chance(50));
        light.config.geometric_factor_0.Assign(rng.Chance(50));
        light.config.geometric_factor_1.Assign(rng.Chance(50));
    }
    // Light index -> light number mapping (4 bits per entry, 8 entries).
    u32 mapping = 0;
    for (u32 i = 0; i < 8; ++i) {
        mapping |= rng.Range(7) << (i * 4);
    }
    std::memcpy(&lighting.light_enable, &mapping, sizeof(mapping));

    lighting.abs_lut_input.disable_d0.Assign(rng.Chance(50));
    lighting.abs_lut_input.disable_d1.Assign(rng.Chance(50));
    lighting.abs_lut_input.disable_sp.Assign(rng.Chance(50));
    lighting.abs_lut_input.disable_fr.Assign(rng.Chance(50));
    lighting.abs_lut_input.disable_rb.Assign(rng.Chance(50));
    lighting.abs_lut_input.disable_rg.Assign(rng.Chance(50));
    lighting.abs_lut_input.disable_rr.Assign(rng.Chance(50));
    const auto input = [&] { return static_cast<LightingRegs::LightingLutInput>(rng.Range(5)); };
    lighting.lut_input.d0.Assign(input());
    lighting.lut_input.d1.Assign(input());
    lighting.lut_input.sp.Assign(input());
    lighting.lut_input.fr.Assign(input());
    lighting.lut_input.rb.Assign(input());
    lighting.lut_input.rg.Assign(input());
    lighting.lut_input.rr.Assign(input());
    lighting.lut_scale.d0.Assign(rng.Pick(scales));
    lighting.lut_scale.d1.Assign(rng.Pick(scales));
    lighting.lut_scale.sp.Assign(rng.Pick(scales));
    lighting.lut_scale.fr.Assign(rng.Pick(scales));
    lighting.lut_scale.rb.Assign(rng.Pick(scales));
    lighting.lut_scale.rg.Assign(rng.Pick(scales));
    lighting.lut_scale.rr.Assign(rng.Pick(scales));
}

void RandomizeProcTex(Rng& rng, TexturingRegs& tex) {
    tex.main_config.texture3_enable.Assign(1);
    tex.main_config.texture3_coordinates.Assign(rng.Range(2));
    tex.proctex.u_clamp.Assign(static_cast<TexturingRegs::ProcTexClamp>(rng.Range(4)));
    tex.proctex.v_clamp.Assign(static_cast<TexturingRegs::ProcTexClamp>(rng.Range(4)));
    tex.proctex.color_combiner.Assign(static_cast<TexturingRegs::ProcTexCombiner>(rng.Range(9)));
    tex.proctex.alpha_combiner.Assign(static_cast<TexturingRegs::ProcTexCombiner>(rng.Range(9)));
    tex.proctex.separate_alpha.Assign(rng.Chance(50));
    tex.proctex.noise_enable.Assign(rng.Chance(50));
    tex.proctex.u_shift.Assign(static_cast<TexturingRegs::ProcTexShift>(rng.Range(2)));
    tex.proctex.v_shift.Assign(static_cast<TexturingRegs::ProcTexShift>(rng.Range(2)));
    tex.proctex_lut.filter.Assign(static_cast<TexturingRegs::ProcTexFilter>(rng.Range(5)));
    tex.proctex_lut.lod_min.Assign(rng.Range(3));
    tex.proctex_lut.lod_max.Assign(4 + rng.Range(3));
    tex.proctex_lut.width.Assign(8u << rng.Range(5));
    tex.proctex_lut_offset.level0.Assign(rng.Range(255));
}

/// Produces a random but valid set of fragment pipeline registers.
Pica::RegsInternal RandomFragmentRegs(Rng& rng) {
    Pica::RegsInternal regs{};
    SetupDefaultState(regs, FramebufferSetup{});

    auto& om = regs.framebuffer.output_merger;
    regs.rasterizer.scissor_test.mode.Assign(
        rng.Pick(std::array{Pica::RasterizerRegs::ScissorMode::Disabled,
                            Pica::RasterizerRegs::ScissorMode::Exclude,
                            Pica::RasterizerRegs::ScissorMode::Include}));
    regs.rasterizer.depthmap_enable.Assign(
        static_cast<Pica::RasterizerRegs::DepthBuffering>(rng.Range(1)));
    if (rng.Chance(10)) {
        om.fragment_operation_mode.Assign(FramebufferRegs::FragmentOperationMode::Shadow);
    }
    om.alpha_test.enable.Assign(rng.Chance(50));
    om.alpha_test.func.Assign(static_cast<FramebufferRegs::CompareFunc>(rng.Range(7)));
    om.alphablend_enable.Assign(rng.Chance(50));
    om.alpha_blending.blend_equation_rgb.Assign(
        static_cast<FramebufferRegs::BlendEquation>(rng.Range(4)));
    om.alpha_blending.blend_equation_a.Assign(
        static_cast<FramebufferRegs::BlendEquation>(rng.Range(4)));
    om.alpha_blending.factor_source_rgb.Assign(static_cast<FramebufferRegs::BlendFactor>(rng.Range(14)));
    om.alpha_blending.factor_dest_rgb.Assign(static_cast<FramebufferRegs::BlendFactor>(rng.Range(14)));
    om.alpha_blending.factor_source_a.Assign(static_cast<FramebufferRegs::BlendFactor>(rng.Range(14)));
    om.alpha_blending.factor_dest_a.Assign(static_cast<FramebufferRegs::BlendFactor>(rng.Range(14)));
    om.logic_op.Assign(static_cast<FramebufferRegs::LogicOp>(rng.Range(15)));

    auto& tex = regs.texturing;
    tex.main_config.texture0_enable.Assign(rng.Chance(70));
    tex.main_config.texture1_enable.Assign(rng.Chance(50));
    tex.main_config.texture2_enable.Assign(rng.Chance(30));
    tex.main_config.texture2_use_coord1.Assign(rng.Chance(50));
    tex.texture0.type.Assign(static_cast<TexturingRegs::TextureConfig::TextureType>(rng.Range(4)));
    for (auto* config : {&tex.texture0, &tex.texture1, &tex.texture2}) {
        config->wrap_s.Assign(static_cast<TexturingRegs::TextureConfig::WrapMode>(rng.Range(3)));
        config->wrap_t.Assign(static_cast<TexturingRegs::TextureConfig::WrapMode>(rng.Range(3)));
    }
    tex.tev_combiner_buffer_input.update_mask_rgb.Assign(rng.Range(15));
    tex.tev_combiner_buffer_input.update_mask_a.Assign(rng.Range(15));
    tex.fog_mode.Assign(rng.Pick(std::array{TexturingRegs::FogMode::None,
                                            TexturingRegs::FogMode::Fog,
                                            TexturingRegs::FogMode::Gas}));
    tex.fog_flip.Assign(rng.Chance(50));
    tex.shadow.orthographic.Assign(rng.Chance(50));

    for (auto* stage : {&tex.tev_stage0, &tex.tev_stage1, &tex.tev_stage2, &tex.tev_stage3,
                        &tex.tev_stage4, &tex.tev_stage5}) {
        if (rng.Chance(80)) {
            RandomizeTevStage(rng, *stage);
        }
    }
    if (rng.Chance(50)) {
        RandomizeLighting(rng, regs.lighting);
    }
    if (rng.Chance(30)) {
        RandomizeProcTex(rng, tex);
    }
    return regs;
}

std::string Excerpt(const std::string& text, std::size_t max = 600) {
    return text.size() <= max ? text : text.substr(0, max) + "\n...";
}

} // Anonymous namespace

TEST_CASE("CompileMsl compiles valid MSL and reports errors", "[metal][t4]") {
    REQUIRE_METAL_DEVICE();
    Metal::AutoreleasePool pool;
    Metal::Instance instance;
    REQUIRE(instance.IsValid());

    constexpr std::string_view valid = R"(
#include <metal_stdlib>
using namespace metal;
fragment float4 main0() { return float4(1.0, 0.0, 0.0, 1.0); }
)";
    const auto ok = Metal::CompileMsl(instance, valid);
    INFO(ok.error);
    CHECK(static_cast<bool>(ok));
    CHECK(ok.msl == valid);

    const auto bad = Metal::CompileMsl(instance, "this is not metal");
    CHECK_FALSE(static_cast<bool>(bad));
    CHECK_FALSE(bad.error.empty());

    const auto missing = Metal::CompileMsl(instance, valid, "does_not_exist");
    CHECK_FALSE(static_cast<bool>(missing));
    CHECK_FALSE(missing.error.empty());
}

TEST_CASE("Shader profile reflects Metal limitations", "[metal][t4]") {
    REQUIRE_METAL_DEVICE();
    Metal::AutoreleasePool pool;
    Metal::Instance instance;
    REQUIRE(instance.IsValid());
    const auto profile = Metal::MakeShaderProfile(instance);
    // Metal has no geometry shaders and no fixed-function logic ops.
    CHECK(profile.has_geometry_shader == 0);
    CHECK(profile.has_logic_op == 0);
    // Metal supports [[clip_distance]].
    CHECK(profile.has_clip_planes == 1);
}

TEST_CASE("Trivial vertex shader compiles", "[metal][t4]") {
    REQUIRE_METAL_DEVICE();
    Metal::AutoreleasePool pool;
    Metal::Instance instance;
    REQUIRE(instance.IsValid());
    for (const bool clip_planes : {false, true}) {
        const auto result = Metal::CompileTrivialVertexShader(instance, clip_planes);
        INFO("clip planes " << clip_planes << "\n" << result.error << "\n" << Excerpt(result.msl));
        CHECK(static_cast<bool>(result));
        if (result) {
            CHECK(result.function->functionType() == MTL::FunctionTypeVertex);
        }
    }
}

TEST_CASE("Default fragment configuration compiles", "[metal][t4]") {
    REQUIRE_METAL_DEVICE();
    Metal::AutoreleasePool pool;
    Metal::Instance instance;
    REQUIRE(instance.IsValid());

    Pica::RegsInternal regs{};
    SetupDefaultState(regs, FramebufferSetup{});
    const Pica::Shader::FSConfig config{regs};
    const auto result = Metal::CompileFragmentShader(instance, config, {});
    INFO(result.error << "\n" << Excerpt(result.msl));
    REQUIRE(static_cast<bool>(result));
    CHECK(result.function->functionType() == MTL::FunctionTypeFragment);
}

TEST_CASE("Seeded random fragment configurations compile", "[metal][t4]") {
    REQUIRE_METAL_DEVICE();
    Metal::Instance instance;
    REQUIRE(instance.IsValid());

    constexpr u32 count = 500;
    Rng rng{0xC0FFEE};
    u32 failures = 0;
    u32 spirv_incompatible = 0;
    std::string first_failures;

    for (u32 i = 0; i < count; ++i) {
        Metal::AutoreleasePool pool;
        const Pica::RegsInternal regs = RandomFragmentRegs(rng);
        const Pica::Shader::FSConfig config{regs};
        spirv_incompatible += config.UsesSpirvIncompatibleConfig();

        Pica::Shader::UserConfig user{};
        user.use_custom_normal.Assign(i % 7 == 0);
        const auto result = Metal::CompileFragmentShader(instance, config, user);
        if (!result) {
            if (failures < 3) {
                first_failures += fmt::format("--- config #{} ---\n{}\n{}\n", i, result.error,
                                              Excerpt(result.msl));
            }
            ++failures;
        }
    }
    INFO(failures << " of " << count << " failed\n" << first_failures);
    CHECK(failures == 0);
    // Both generator paths (SPIR-V and GLSL->SPIR-V fallback) must have been exercised.
    CHECK(spirv_incompatible > 0);
    CHECK(spirv_incompatible < count);
}

// Also checked by [t4msl]: the vertex generator writes MSL directly (see the test below).
TEST_CASE("Programmable vertex shader compiles", "[metal][t4][t4msl]") {
    REQUIRE_METAL_DEVICE();
    Metal::AutoreleasePool pool;
    Metal::Instance instance;
    REQUIRE(instance.IsValid());

    using nihstro::DestRegister;
    using nihstro::OpCode;
    using nihstro::SourceRegister;
    const auto shbin = nihstro::InlineAsm::CompileToRawBinary({
        {OpCode::Id::MOV, DestRegister::MakeOutput(0), SourceRegister::MakeInput(0)},
        {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(1)},
        {OpCode::Id::MUL, DestRegister::MakeOutput(2), SourceRegister::MakeInput(2),
         SourceRegister::MakeInput(1)},
        {OpCode::Id::END},
    });
    Pica::ShaderSetup setup;
    Pica::ProgramCode program{};
    Pica::SwizzleData swizzle{};
    std::transform(shbin.program.begin(), shbin.program.end(), program.begin(),
                   [](const auto& x) { return x.hex; });
    std::transform(shbin.swizzle_table.begin(), shbin.swizzle_table.end(), swizzle.begin(),
                   [](const auto& x) { return x.hex; });
    setup.UpdateProgramCode(program);
    setup.UpdateSwizzleData(swizzle);

    Pica::RegsInternal regs{};
    SetupDefaultState(regs, FramebufferSetup{});
    regs.vs.output_mask.Assign(0x7);
    regs.vs.main_offset.Assign(0);
    regs.vs.max_input_attribute_index.Assign(2);
    regs.rasterizer.vs_output_total.Assign(3);
    using Semantic = Pica::RasterizerRegs::VSOutputAttributes::Semantic;
    auto map = [&](u32 index, Semantic x, Semantic y, Semantic z, Semantic w) {
        auto& out = regs.rasterizer.vs_output_attributes[index];
        out.map_x.Assign(x);
        out.map_y.Assign(y);
        out.map_z.Assign(z);
        out.map_w.Assign(w);
    };
    map(0, Semantic::POSITION_X, Semantic::POSITION_Y, Semantic::POSITION_Z, Semantic::POSITION_W);
    map(1, Semantic::COLOR_R, Semantic::COLOR_G, Semantic::COLOR_B, Semantic::COLOR_A);
    map(2, Semantic::TEXCOORD0_U, Semantic::TEXCOORD0_V, Semantic::INVALID, Semantic::INVALID);

    const Pica::Shader::Generator::PicaVSConfig config{regs, setup};
    Pica::Shader::Generator::ExtraVSConfig extra{};
    extra.use_clip_planes = 1;
    extra.use_geometry_shader = 0;
    extra.sanitize_mul = 1;
    extra.separable_shader = 1;
    extra.load_flags.fill(Pica::Shader::Generator::AttribLoadFlags::Float);

    const u64 front_end_before = Metal::GetCompileStepTotals(Metal::CompileStep::Glslang).count +
                                 Metal::GetCompileStepTotals(Metal::CompileStep::SpirvCross).count;
    const auto result = Metal::CompileVertexShader(instance, setup, config, extra);
    INFO(result.error << "\n" << Excerpt(result.msl));
    REQUIRE(static_cast<bool>(result));
    CHECK(result.function->functionType() == MTL::FunctionTypeVertex);
    CHECK(Metal::GetCompileStepTotals(Metal::CompileStep::Glslang).count +
              Metal::GetCompileStepTotals(Metal::CompileStep::SpirvCross).count ==
          front_end_before);
}

namespace {

/// Number of glslang and SPIRV-Cross runs so far in the process.
u64 FrontEndRuns() {
    return Metal::GetCompileStepTotals(Metal::CompileStep::Glslang).count +
           Metal::GetCompileStepTotals(Metal::CompileStep::SpirvCross).count;
}

} // Anonymous namespace

// Shader creation stalls the emulation thread: the fragment and vertex generators must write MSL
// for newLibrary directly, without the GLSL -> SPIR-V -> MSL round trip (about 5 ms of front end
// work per shader). Only shadow rendering fragment shaders may still take the GLSL -> glslang ->
// SPIRV-Cross path.
TEST_CASE("Fragment and vertex shaders are generated as MSL", "[metal][t4][t4msl]") {
    REQUIRE_METAL_DEVICE();
    Metal::Instance instance;
    REQUIRE(instance.IsValid());

    SECTION("trivial vertex shader") {
        Metal::AutoreleasePool pool;
        for (const bool clip_planes : {false, true}) {
            const u64 before = FrontEndRuns();
            const auto result = Metal::CompileTrivialVertexShader(instance, clip_planes);
            INFO(result.error << "\n" << Excerpt(result.msl));
            REQUIRE(static_cast<bool>(result));
            CHECK(FrontEndRuns() == before);
        }
    }

    SECTION("random fragment configurations") {
        constexpr u32 count = 200;
        Rng rng{0x5EED5};
        u32 checked = 0;
        u32 front_end = 0;
        std::string first;
        for (u32 i = 0; i < count; ++i) {
            Metal::AutoreleasePool pool;
            const Pica::RegsInternal regs = RandomFragmentRegs(rng);
            const Pica::Shader::FSConfig config{regs};
            if (config.framebuffer.shadow_rendering) {
                continue;
            }
            Pica::Shader::UserConfig user{};
            user.use_custom_normal.Assign(i % 7 == 0);
            const u64 before = FrontEndRuns();
            const auto result = Metal::CompileFragmentShader(instance, config, user);
            INFO("config #" << i << "\n" << result.error << "\n" << Excerpt(result.msl));
            REQUIRE(static_cast<bool>(result));
            ++checked;
            if (FrontEndRuns() != before) {
                if (front_end++ == 0) {
                    first = fmt::format("config #{}", i);
                }
            }
        }
        INFO(front_end << " of " << checked << " used glslang/SPIRV-Cross, first " << first);
        CHECK(checked > count / 2);
        CHECK(front_end == 0);
    }
}
