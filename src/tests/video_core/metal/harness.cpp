// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// THIS DIRECTORY IS OWNED BY THE REVIEWER. Implementation agents must not modify it.

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <catch2/catch_test_macros.hpp>
#include "common/color.h"
#include <fmt/format.h>
#include <lodepng.h>
#include <nihstro/inline_assembly.h>

#include "tests/video_core/metal/harness.h"

#include "video_core/custom_textures/custom_tex_manager.h"
#include "video_core/pica/regs_internal.h"
#include "video_core/renderer_metal/mtl_common.h"
#include "video_core/renderer_metal/mtl_instance.h"
#include "video_core/renderer_metal/mtl_rasterizer.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/renderer_software/sw_blitter.h"
#include "video_core/renderer_software/sw_rasterizer.h"
#include "video_core/texture/texture_decode.h"
#include "video_core/utils.h"

namespace MetalTest {

// ---------------------------------------------------------------------------------------------
// Environment
// ---------------------------------------------------------------------------------------------

bool MetalDeviceAvailable() {
    static const bool available = [] {
        Metal::AutoreleasePool pool;
        MTL::Device* device = MTL::CreateSystemDefaultDevice();
        if (!device) {
            return false;
        }
        device->release();
        return true;
    }();
    return available;
}

ScopedSettings::ScopedSettings(Settings::GraphicsAPI api, u32 resolution_factor)
    : saved_api{Settings::values.graphics_api.GetValue()},
      saved_resolution{Settings::values.resolution_factor.GetValue()},
      saved_filter{Settings::values.texture_filter.GetValue()},
      saved_sampling{Settings::values.texture_sampling.GetValue()},
      saved_hw_shader{Settings::values.use_hw_shader.GetValue()},
      saved_shader_jit{Settings::values.use_shader_jit.GetValue()},
      saved_disk_cache{Settings::values.use_disk_shader_cache.GetValue()},
      saved_async_shaders{Settings::values.async_shader_compilation.GetValue()} {
    Settings::values.graphics_api.SetValue(api);
    Settings::values.resolution_factor.SetValue(resolution_factor);
    Settings::values.texture_filter.SetValue(Settings::TextureFilter::NoFilter);
    Settings::values.texture_sampling.SetValue(Settings::TextureSampling::GameControlled);
    Settings::values.use_hw_shader.SetValue(true);
    Settings::values.use_shader_jit.SetValue(false);
    Settings::values.use_disk_shader_cache.SetValue(false);
    Settings::values.async_shader_compilation.SetValue(false);
}

ScopedSettings::~ScopedSettings() {
    Settings::values.graphics_api.SetValue(saved_api);
    Settings::values.resolution_factor.SetValue(saved_resolution);
    Settings::values.texture_filter.SetValue(saved_filter);
    Settings::values.texture_sampling.SetValue(saved_sampling);
    Settings::values.use_hw_shader.SetValue(saved_hw_shader);
    Settings::values.use_shader_jit.SetValue(saved_shader_jit);
    Settings::values.use_disk_shader_cache.SetValue(saved_disk_cache);
    Settings::values.async_shader_compilation.SetValue(saved_async_shaders);
}

HeadlessWindow::HeadlessWindow() = default;
HeadlessWindow::~HeadlessWindow() = default;

NullRenderer::NullRenderer(Core::System& system, Frontend::EmuWindow& window)
    : VideoCore::RendererBase{system, window, nullptr} {}

EmuEnv::EmuEnv(u64 vram_seed) : system{}, memory{system}, pica{memory, nullptr} {
    SeedVram(vram_seed);
}

EmuEnv::~EmuEnv() = default;

std::span<u8> EmuEnv::Phys(PAddr addr, u32 size) {
    u8* ptr = memory.GetPhysicalPointer(addr);
    REQUIRE(ptr != nullptr);
    return {ptr, size};
}

void EmuEnv::SeedVram(u64 seed) {
    // SplitMix64
    u64 state = seed * 0x9E3779B97F4A7C15ULL + 1;
    auto vram = Phys(Memory::VRAM_PADDR, Memory::VRAM_SIZE);
    for (std::size_t i = 0; i < vram.size(); i += 8) {
        state += 0x9E3779B97F4A7C15ULL;
        u64 z = state;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        std::memcpy(vram.data() + i, &z, std::min<std::size_t>(8, vram.size() - i));
    }
}

// ---------------------------------------------------------------------------------------------
// Backends
// ---------------------------------------------------------------------------------------------

Backend::Backend(EmuEnv& env_) : env{env_} {}

Backend::~Backend() = default;

void Backend::InitBlitter() {
    blitter = std::make_unique<SwRenderer::SwBlitter>(env.memory, &Rasterizer());
}

bool Backend::MemoryFill(const Pica::MemoryFillConfig& config) {
    if (Rasterizer().AccelerateFill(config)) {
        return true;
    }
    blitter->MemoryFill(config);
    return false;
}

bool Backend::DisplayTransfer(const Pica::DisplayTransferConfig& config) {
    if (Rasterizer().AccelerateDisplayTransfer(config)) {
        return true;
    }
    blitter->DisplayTransfer(config);
    return false;
}

bool Backend::TextureCopy(const Pica::DisplayTransferConfig& config) {
    if (Rasterizer().AccelerateTextureCopy(config)) {
        return true;
    }
    blitter->TextureCopy(config);
    return false;
}

void Backend::DrawTriangles(std::span<const Pica::OutputVertex> vertices) {
    REQUIRE(vertices.size() % 3 == 0);
    auto& rasterizer = Rasterizer();
    for (std::size_t i = 0; i < vertices.size(); i += 3) {
        rasterizer.AddTriangle(vertices[i], vertices[i + 1], vertices[i + 2]);
    }
    rasterizer.DrawTriangles();
}

SoftwareBackend::SoftwareBackend(EmuEnv& env_) : Backend{env_} {
    rasterizer = std::make_unique<SwRenderer::RasterizerSoftware>(env.memory, env.pica);
    env.pica.BindRasterizer(rasterizer.get());
    InitBlitter();
}

SoftwareBackend::~SoftwareBackend() = default;

VideoCore::RasterizerInterface& SoftwareBackend::Rasterizer() {
    return *rasterizer;
}

MetalBackend::MetalBackend(EmuEnv& env_) : Backend{env_} {
    instance = std::make_unique<Metal::Instance>();
    REQUIRE(instance->IsValid());
    scheduler = std::make_unique<Metal::Scheduler>(*instance);
    custom_tex_manager = std::make_unique<VideoCore::CustomTexManager>(env.system);
    renderer = std::make_unique<NullRenderer>(env.system, window);
    rasterizer = std::make_unique<Metal::RasterizerMetal>(
        env.memory, env.pica, *custom_tex_manager, *renderer, *instance, *scheduler);
    env.pica.BindRasterizer(rasterizer.get());
    InitBlitter();
}

MetalBackend::~MetalBackend() {
    blitter.reset();
    rasterizer.reset();
}

void MetalBackend::CacheSurface(const VideoCore::SurfaceParams& params, bool gpu_owned) {
    auto& cache = rasterizer->GetResCache();
    const VideoCore::SurfaceId id = cache.GetSurface(params, VideoCore::ScaleMatch::Ignore, true);
    REQUIRE(static_cast<bool>(id));
    if (gpu_owned) {
        cache.InvalidateRegion(params.addr, params.size, id);
    }
}

VideoCore::RasterizerInterface& MetalBackend::Rasterizer() {
    return *rasterizer;
}

void MetalBackend::Finish() {
    rasterizer->FlushAll();
    scheduler->Finish();
}

// ---------------------------------------------------------------------------------------------
// PICA register helpers
// ---------------------------------------------------------------------------------------------

u32 ToF24(float value) {
    if (value == 0.f) {
        return std::signbit(value) ? (1u << 23) : 0u;
    }
    const u32 bits = std::bit_cast<u32>(value);
    const u32 sign = bits >> 31;
    const s32 exponent = static_cast<s32>((bits >> 23) & 0xFF) - 127 + 63;
    const u32 mantissa = (bits & 0x7FFFFF) >> 7;
    if (exponent <= 0) {
        return sign << 23;
    }
    if (exponent >= 0x7F) {
        return (sign << 23) | (0x7Fu << 16);
    }
    return (sign << 23) | (static_cast<u32>(exponent) << 16) | mantissa;
}

namespace {

/// Registers that act as data ports or triggers. RegWriter::Commit refuses to write them.
bool IsPortOrTrigger(u32 id) {
    const auto in_range = [id](std::size_t first, std::size_t count) {
        return id >= first && id < first + count;
    };
    return id == PICA_REG_INDEX(irq_request) || id == PICA_REG_INDEX(pipeline.trigger_draw) ||
           id == PICA_REG_INDEX(pipeline.trigger_draw_indexed) ||
           in_range(PICA_REG_INDEX(pipeline.command_buffer.trigger[0]), 2) ||
           in_range(PICA_REG_INDEX(pipeline.vs_default_attributes_setup.set_value[0]), 3) ||
           in_range(PICA_REG_INDEX(gs.uniform_setup.set_value[0]), 8) ||
           in_range(PICA_REG_INDEX(vs.uniform_setup.set_value[0]), 8) ||
           in_range(PICA_REG_INDEX(gs.program.set_word[0]), 8) ||
           in_range(PICA_REG_INDEX(vs.program.set_word[0]), 8) ||
           in_range(PICA_REG_INDEX(gs.swizzle_patterns.set_word[0]), 8) ||
           in_range(PICA_REG_INDEX(vs.swizzle_patterns.set_word[0]), 8) ||
           in_range(PICA_REG_INDEX(lighting.lut_data[0]), 8) ||
           in_range(PICA_REG_INDEX(texturing.fog_lut_data[0]), 8) ||
           in_range(PICA_REG_INDEX(texturing.proctex_lut_data[0]), 8);
}

} // Anonymous namespace

namespace {

/// Scratch area in FCRAM used for generated command lists.
constexpr PAddr COMMAND_LIST_PADDR = Memory::FCRAM_PADDR + 0x07F00000;
constexpr u32 COMMAND_LIST_CAPACITY = 0x00100000;

/// PICA command header (see CommandHeader in pica_core.cpp).
constexpr u32 MakeHeader(u32 id, u32 extra_words, bool consecutive) {
    return (id & 0xFFFF) | (0xFu << 16) | ((extra_words & 0xFF) << 20) |
           (consecutive ? (1u << 31) : 0u);
}

} // Anonymous namespace

RegWriter::RegWriter(EmuEnv& env)
    : pica{env.pica}, memory{env.memory}, staged{env.pica.regs.internal} {}

void RegWriter::Write(u32 id, u32 value) {
    commands.push_back(value);
    commands.push_back(MakeHeader(id, 0, false));
}

void RegWriter::WriteRepeated(u32 id, std::span<const u32> values) {
    // The same register written values.size() times (data ports).
    while (!values.empty()) {
        const std::size_t count = std::min<std::size_t>(values.size(), 256);
        commands.push_back(values[0]);
        commands.push_back(MakeHeader(id, static_cast<u32>(count - 1), false));
        commands.insert(commands.end(), values.begin() + 1, values.begin() + count);
        if (commands.size() % 2 != 0) {
            commands.push_back(0);
        }
        values = values.subspan(count);
    }
}

void RegWriter::Submit() {
    if (commands.empty()) {
        return;
    }
    const u32 size = static_cast<u32>(commands.size() * sizeof(u32));
    REQUIRE(size <= COMMAND_LIST_CAPACITY);
    u8* dest = memory.GetPhysicalPointer(COMMAND_LIST_PADDR);
    REQUIRE(dest != nullptr);
    std::memcpy(dest, commands.data(), size);
    pica.ProcessCmdList(COMMAND_LIST_PADDR, size, false);
    commands.clear();
}

void RegWriter::Commit() {
    const auto& live = pica.regs.internal;
    for (u32 id = 0; id < Pica::RegsInternal::NUM_REGS; ++id) {
        if (staged.reg_array[id] == live.reg_array[id]) {
            continue;
        }
        INFO(fmt::format("register 0x{:03X} is a port/trigger, use the dedicated helper", id));
        REQUIRE_FALSE(IsPortOrTrigger(id));
        Write(id, staged.reg_array[id]);
    }
    Submit();
    staged = pica.regs.internal;
}

void RegWriter::UploadLightingLut(u32 table, std::span<const u32> entries) {
    staged.lighting.lut_config.type.Assign(table);
    staged.lighting.lut_config.index.Assign(0);
    Commit();
    WriteRepeated(PICA_REG_INDEX(lighting.lut_data[0]), entries);
    Submit();
    staged = pica.regs.internal;
}

void RegWriter::UploadFogLut(std::span<const u32> entries) {
    staged.texturing.fog_lut_offset.Assign(0);
    Commit();
    WriteRepeated(PICA_REG_INDEX(texturing.fog_lut_data[0]), entries);
    Submit();
    staged = pica.regs.internal;
}

void RegWriter::UploadProcTexLut(u32 table, std::span<const u32> entries) {
    staged.texturing.proctex_lut_config.ref_table.Assign(
        static_cast<Pica::TexturingRegs::ProcTexLutTable>(table));
    staged.texturing.proctex_lut_config.index.Assign(0);
    Commit();
    WriteRepeated(PICA_REG_INDEX(texturing.proctex_lut_data[0]), entries);
    Submit();
    staged = pica.regs.internal;
}

void RegWriter::UploadVertexShader(std::span<const u32> program, std::span<const u32> swizzle) {
    staged.vs.program.offset = 0;
    staged.vs.swizzle_patterns.offset = 0;
    Commit();
    WriteRepeated(PICA_REG_INDEX(vs.program.set_word[0]), program);
    WriteRepeated(PICA_REG_INDEX(vs.swizzle_patterns.set_word[0]), swizzle);
    Submit();
    staged = pica.regs.internal;
}

void RegWriter::UploadVertexUniforms(u32 first_index, std::span<const Common::Vec4f> values) {
    staged.vs.uniform_setup.index.Assign(first_index);
    staged.vs.uniform_setup.format.Assign(decltype(staged.vs.uniform_setup)::Format::Float32);
    Commit();
    // Float32 uniforms are written as w, z, y, x.
    std::vector<u32> words;
    for (const auto& v : values) {
        words.push_back(std::bit_cast<u32>(v.w));
        words.push_back(std::bit_cast<u32>(v.z));
        words.push_back(std::bit_cast<u32>(v.y));
        words.push_back(std::bit_cast<u32>(v.x));
    }
    WriteRepeated(PICA_REG_INDEX(vs.uniform_setup.set_value[0]), words);
    Submit();
    staged = pica.regs.internal;
}

void RegWriter::Raw(u32 id, u32 value) {
    Write(id, value);
    Submit();
    staged = pica.regs.internal;
}

u32 FramebufferSetup::ColorSize() const {
    return width * height * Pica::FramebufferRegs::BytesPerColorPixel(color_format);
}

u32 FramebufferSetup::DepthSize() const {
    return width * height * Pica::FramebufferRegs::BytesPerDepthPixel(depth_format);
}

void SetupDefaultState(Pica::RegsInternal& regs, const FramebufferSetup& fb) {
    using Pica::FramebufferRegs;
    using Pica::RasterizerRegs;
    using Pica::TexturingRegs;

    // Framebuffer
    auto& framebuffer = regs.framebuffer.framebuffer;
    framebuffer.allow_color_write.Assign(0xF);
    framebuffer.allow_depth_stencil_write.Assign(0x3);
    framebuffer.color_format.Assign(fb.color_format);
    framebuffer.depth_format.Assign(fb.depth_format);
    framebuffer.color_buffer_address.Assign(fb.color_addr / 8);
    framebuffer.depth_buffer_address.Assign(fb.depth_addr / 8);
    framebuffer.width.Assign(fb.width);
    framebuffer.height.Assign(fb.height - 1);
    // Not flipped (IsFlipped() is !flip). The software rasterizer ignores this bit while the
    // hardware backends mirror the image when it is clear, so the oracle is only valid with 1.
    // The mirrored mode has its own test ("Vertically flipped framebuffer").
    framebuffer.flip.Assign(1);

    // Rasterizer
    auto& rasterizer = regs.rasterizer;
    rasterizer.cull_mode.Assign(RasterizerRegs::CullMode::KeepAll);
    rasterizer.viewport_size_x.Assign(ToF24(static_cast<float>(fb.width) / 2.f));
    rasterizer.viewport_size_y.Assign(ToF24(static_cast<float>(fb.height) / 2.f));
    rasterizer.viewport_size_x_inv.Assign(
        std::bit_cast<u32>(2.f / static_cast<float>(fb.width)) >> 1);
    rasterizer.viewport_size_y_inv.Assign(
        std::bit_cast<u32>(2.f / static_cast<float>(fb.height)) >> 1);
    rasterizer.viewport_corner.x.Assign(0);
    rasterizer.viewport_corner.y.Assign(0);
    rasterizer.clip_enable.Assign(0);
    rasterizer.viewport_depth_range.Assign(ToF24(-1.f));
    rasterizer.viewport_depth_near_plane.Assign(ToF24(0.f));
    rasterizer.depthmap_enable.Assign(RasterizerRegs::DepthBuffering::ZBuffering);
    rasterizer.scissor_test.mode.Assign(RasterizerRegs::ScissorMode::Disabled);

    // Output merger
    auto& om = regs.framebuffer.output_merger;
    om.fragment_operation_mode.Assign(FramebufferRegs::FragmentOperationMode::Default);
    om.alphablend_enable.Assign(0);
    om.logic_op.Assign(FramebufferRegs::LogicOp::Copy);
    om.alpha_blending.blend_equation_rgb.Assign(FramebufferRegs::BlendEquation::Add);
    om.alpha_blending.blend_equation_a.Assign(FramebufferRegs::BlendEquation::Add);
    om.alpha_blending.factor_source_rgb.Assign(FramebufferRegs::BlendFactor::One);
    om.alpha_blending.factor_dest_rgb.Assign(FramebufferRegs::BlendFactor::Zero);
    om.alpha_blending.factor_source_a.Assign(FramebufferRegs::BlendFactor::One);
    om.alpha_blending.factor_dest_a.Assign(FramebufferRegs::BlendFactor::Zero);
    om.blend_const.raw = 0;
    om.alpha_test.enable.Assign(0);
    om.stencil_test.raw_func = 0;
    om.stencil_test.raw_op = 0;
    om.depth_color_mask = 0;
    om.depth_test_func.Assign(FramebufferRegs::CompareFunc::Always);
    om.red_enable.Assign(1);
    om.green_enable.Assign(1);
    om.blue_enable.Assign(1);
    om.alpha_enable.Assign(1);

    // Texturing: all units off, TEV stage 0 = primary color, stages 1-5 = previous.
    auto& tex = regs.texturing;
    tex.main_config.texture0_enable.Assign(0);
    tex.main_config.texture1_enable.Assign(0);
    tex.main_config.texture2_enable.Assign(0);
    tex.main_config.texture3_enable.Assign(0);
    tex.fog_mode.Assign(TexturingRegs::FogMode::None);
    tex.tev_combiner_buffer_input.update_mask_rgb.Assign(0);
    tex.tev_combiner_buffer_input.update_mask_a.Assign(0);
    tex.tev_combiner_buffer_color.raw = 0;

    using Source = TexturingRegs::TevStageConfig::Source;
    using Operation = TexturingRegs::TevStageConfig::Operation;
    // GetTevStages() returns copies, so address the registers directly.
    const std::array<TexturingRegs::TevStageConfig*, 6> stages{
        &tex.tev_stage0, &tex.tev_stage1, &tex.tev_stage2,
        &tex.tev_stage3, &tex.tev_stage4, &tex.tev_stage5};
    for (std::size_t i = 0; i < stages.size(); ++i) {
        auto& stage = *stages[i];
        const Source source = i == 0 ? Source::PrimaryColor : Source::Previous;
        stage.sources_raw = 0;
        stage.color_source1.Assign(source);
        stage.color_source2.Assign(source);
        stage.color_source3.Assign(source);
        stage.alpha_source1.Assign(source);
        stage.alpha_source2.Assign(source);
        stage.alpha_source3.Assign(source);
        stage.modifiers_raw = 0;
        stage.ops_raw = 0;
        stage.color_op.Assign(Operation::Replace);
        stage.alpha_op.Assign(Operation::Replace);
        stage.const_color = 0;
        stage.scales_raw = 0;
    }

    // Lighting off.
    regs.lighting.disable.Assign(1);
}

Pica::OutputVertex MakeVertex(float x, float y, float z, Common::Vec4f color, Common::Vec2f tc0,
                              float w) {
    using Pica::f24;
    Pica::OutputVertex v{};
    v.pos = {f24::FromFloat32(x * w), f24::FromFloat32(y * w), f24::FromFloat32(z * w),
             f24::FromFloat32(w)};
    v.quat = {f24::Zero(), f24::Zero(), f24::Zero(), f24::One()};
    v.color = {f24::FromFloat32(color.r()), f24::FromFloat32(color.g()),
               f24::FromFloat32(color.b()), f24::FromFloat32(color.a())};
    v.tc0 = {f24::FromFloat32(tc0.x), f24::FromFloat32(tc0.y)};
    v.tc1 = v.tc0;
    v.tc2 = v.tc0;
    v.tc0_w = f24::Zero();
    v.view = {f24::Zero(), f24::Zero(), f24::FromFloat32(-1.f)};
    return v;
}

std::vector<Pica::OutputVertex> FullScreenQuad(Common::Vec4f color, float z) {
    const auto a = MakeVertex(-1.f, -1.f, z, color, {0.f, 0.f});
    const auto b = MakeVertex(1.f, -1.f, z, color, {1.f, 0.f});
    const auto c = MakeVertex(1.f, 1.f, z, color, {1.f, 1.f});
    const auto d = MakeVertex(-1.f, 1.f, z, color, {0.f, 1.f});
    return {a, b, c, a, c, d};
}

void SetupTexture0(Pica::RegsInternal& regs, PAddr addr, u32 width, u32 height,
                   Pica::TexturingRegs::TextureFormat format) {
    using Pica::TexturingRegs;
    using Config = TexturingRegs::TextureConfig;
    auto& tex = regs.texturing;
    tex.main_config.texture0_enable.Assign(1);
    tex.texture0.type.Assign(Config::Texture2D);
    tex.texture0.address.Assign(addr / 8);
    tex.texture0.width.Assign(width);
    tex.texture0.height.Assign(height);
    tex.texture0.mag_filter.Assign(Config::Nearest);
    tex.texture0.min_filter.Assign(Config::Nearest);
    tex.texture0.mip_filter.Assign(Config::Nearest);
    tex.texture0.wrap_s.Assign(Config::ClampToEdge);
    tex.texture0.wrap_t.Assign(Config::ClampToEdge);
    tex.texture0.lod.max_level.Assign(0);
    tex.texture0.lod.min_level.Assign(0);
    tex.texture0.lod.bias.Assign(0);
    tex.texture0_format.Assign(format);
    using Source = TexturingRegs::TevStageConfig::Source;
    tex.tev_stage0.color_source1.Assign(Source::Texture0);
    tex.tev_stage0.alpha_source1.Assign(Source::Texture0);
}

void DrawWithDefaultState(EmuEnv& env, Backend& backend, const FramebufferSetup& fb,
                          std::span<const Pica::OutputVertex> vertices, const StateTweak& tweak) {
    RegWriter writer{env};
    SetupDefaultState(writer.Regs(), fb);
    if (tweak) {
        tweak(writer.Regs());
    }
    writer.Commit();
    backend.DrawTriangles(vertices);
}

std::vector<Pica::OutputVertex> PixelRect(const FramebufferSetup& fb, u32 x0, u32 y0, u32 x1,
                                          u32 y1, Common::Vec4f color, float z) {
    const auto nx = [&](u32 x) { return static_cast<float>(x) / fb.width * 2.f - 1.f; };
    const auto ny = [&](u32 y) { return static_cast<float>(y) / fb.height * 2.f - 1.f; };
    const auto a = MakeVertex(nx(x0), ny(y0), z, color, {0.f, 0.f});
    const auto b = MakeVertex(nx(x1), ny(y0), z, color, {1.f, 0.f});
    const auto c = MakeVertex(nx(x1), ny(y1), z, color, {1.f, 1.f});
    const auto d = MakeVertex(nx(x0), ny(y1), z, color, {0.f, 1.f});
    return {a, b, c, a, c, d};
}

// ---------------------------------------------------------------------------------------------
// Full PICA pipeline draws
// ---------------------------------------------------------------------------------------------

namespace {

/// Scratch area in FCRAM for vertex and index data.
constexpr PAddr VERTEX_DATA_PADDR = Memory::FCRAM_PADDR + 0x07000000;

VertexShaderBinary Assemble(std::initializer_list<nihstro::InlineAsm> code) {
    const auto shbin = nihstro::InlineAsm::CompileToRawBinary(code);
    VertexShaderBinary binary;
    for (const auto& instr : shbin.program) {
        binary.program.push_back(instr.hex);
    }
    for (const auto& pattern : shbin.swizzle_table) {
        binary.swizzle.push_back(pattern.hex);
    }
    return binary;
}

} // Anonymous namespace

VertexShaderBinary PassthroughVertexShader(u32 num_attributes) {
    using nihstro::DestRegister;
    using nihstro::OpCode;
    using nihstro::SourceRegister;
    REQUIRE(num_attributes >= 1);
    REQUIRE(num_attributes <= 4);
    const auto mov = [](u32 i) -> nihstro::InlineAsm {
        return {OpCode::Id::MOV, DestRegister::MakeOutput(i), SourceRegister::MakeInput(i)};
    };
    switch (num_attributes) {
    case 1:
        return Assemble({mov(0), {OpCode::Id::END}});
    case 2:
        return Assemble({mov(0), mov(1), {OpCode::Id::END}});
    case 3:
        return Assemble({mov(0), mov(1), mov(2), {OpCode::Id::END}});
    default:
        return Assemble({mov(0), mov(1), mov(2), mov(3), {OpCode::Id::END}});
    }
}

VertexShaderBinary MatrixVertexShader() {
    using nihstro::DestRegister;
    using nihstro::OpCode;
    using nihstro::SourceRegister;
    // Float uniforms can only be addressed by src1 (src2 is a 5-bit input/temporary index).
    return Assemble({
        {OpCode::Id::DP4, DestRegister::MakeOutput(0), "x", SourceRegister::MakeFloat(0), "xyzw",
         SourceRegister::MakeInput(0), "xyzw"},
        {OpCode::Id::DP4, DestRegister::MakeOutput(0), "y", SourceRegister::MakeFloat(1), "xyzw",
         SourceRegister::MakeInput(0), "xyzw"},
        {OpCode::Id::DP4, DestRegister::MakeOutput(0), "z", SourceRegister::MakeFloat(2), "xyzw",
         SourceRegister::MakeInput(0), "xyzw"},
        {OpCode::Id::DP4, DestRegister::MakeOutput(0), "w", SourceRegister::MakeFloat(3), "xyzw",
         SourceRegister::MakeInput(0), "xyzw"},
        {OpCode::Id::MOV, DestRegister::MakeOutput(1), SourceRegister::MakeInput(1)},
        {OpCode::Id::MOV, DestRegister::MakeOutput(2), SourceRegister::MakeInput(2)},
        {OpCode::Id::END},
    });
}

std::vector<OutputMap> DefaultOutputMaps(u32 num_outputs) {
    using S = OutputSemantic;
    const std::array<OutputMap, 4> all{{
        {S::POSITION_X, S::POSITION_Y, S::POSITION_Z, S::POSITION_W},
        {S::COLOR_R, S::COLOR_G, S::COLOR_B, S::COLOR_A},
        {S::TEXCOORD0_U, S::TEXCOORD0_V, S::TEXCOORD0_W, S::INVALID},
        {S::TEXCOORD1_U, S::TEXCOORD1_V, S::TEXCOORD2_U, S::TEXCOORD2_V},
    }};
    REQUIRE(num_outputs <= all.size());
    return {all.begin(), all.begin() + num_outputs};
}

void PushVertex(VertexArrayDraw& draw, Common::Vec4f position, Common::Vec4f color,
                Common::Vec4f texcoord) {
    const std::array<Common::Vec4f, 3> attributes{position, color, texcoord};
    for (u32 i = 0; i < draw.num_attributes; ++i) {
        const auto& a = attributes[std::min<u32>(i, 2)];
        draw.vertices.insert(draw.vertices.end(), {a.x, a.y, a.z, a.w});
    }
}

void DrawVertexArrays(EmuEnv& env, RegWriter& writer, const VertexShaderBinary& shader,
                      const VertexArrayDraw& draw, std::span<const OutputMap> outputs) {
    using Pica::PipelineRegs;
    const u32 num_attributes = draw.num_attributes;
    const u32 stride = num_attributes * 4 * sizeof(float);
    REQUIRE(draw.vertices.size() % (num_attributes * 4) == 0);

    // Vertex data followed by the index buffer.
    const u32 vertex_bytes = static_cast<u32>(draw.vertices.size() * sizeof(float));
    const u32 index_offset = Common::AlignUp(vertex_bytes, 16);
    auto memory = env.Phys(VERTEX_DATA_PADDR, index_offset + 0x10000);
    std::memcpy(memory.data(), draw.vertices.data(), vertex_bytes);
    if (draw.short_indices) {
        std::memcpy(memory.data() + index_offset, draw.indices.data(),
                    draw.indices.size() * sizeof(u16));
    } else {
        for (std::size_t i = 0; i < draw.indices.size(); ++i) {
            memory[index_offset + i] = static_cast<u8>(draw.indices[i]);
        }
    }

    writer.UploadVertexShader(shader.program, shader.swizzle);

    auto& regs = writer.Regs();
    auto& attribs = regs.pipeline.vertex_attributes;
    attribs.base_address.Assign(VERTEX_DATA_PADDR / 16);
    // All attributes are float4.
    attribs.format0.Assign(PipelineRegs::VertexAttributeFormat::FLOAT);
    attribs.size0.Assign(3);
    attribs.format1.Assign(PipelineRegs::VertexAttributeFormat::FLOAT);
    attribs.size1.Assign(3);
    attribs.format2.Assign(PipelineRegs::VertexAttributeFormat::FLOAT);
    attribs.size2.Assign(3);
    attribs.format3.Assign(PipelineRegs::VertexAttributeFormat::FLOAT);
    attribs.size3.Assign(3);
    attribs.attribute_mask.Assign(0);
    attribs.max_attribute_index.Assign(num_attributes - 1);
    for (auto& loader : attribs.attribute_loaders) {
        loader.data_offset.Assign(0);
        loader.component_count.Assign(0);
        loader.byte_count.Assign(0);
    }
    auto& loader = attribs.attribute_loaders[0];
    loader.data_offset.Assign(0);
    loader.comp0.Assign(0);
    loader.comp1.Assign(1);
    loader.comp2.Assign(2);
    loader.comp3.Assign(3);
    loader.component_count.Assign(num_attributes);
    loader.byte_count.Assign(stride);

    regs.pipeline.index_array.offset.Assign(index_offset);
    using IndexArray = decltype(regs.pipeline.index_array);
    regs.pipeline.index_array.format.Assign(draw.short_indices ? IndexArray::SHORT
                                                               : IndexArray::BYTE);
    const u32 num_vertices =
        draw.num_vertices != 0
            ? draw.num_vertices
            : (draw.indices.empty()
                   ? static_cast<u32>(draw.vertices.size() / (num_attributes * 4)) -
                         draw.vertex_offset
                   : static_cast<u32>(draw.indices.size()));
    regs.pipeline.num_vertices = num_vertices;
    regs.pipeline.vertex_offset = draw.vertex_offset;
    regs.pipeline.use_gs.Assign(PipelineRegs::UseGS::No);
    regs.pipeline.gpu_mode = PipelineRegs::GPUMode::Drawing;
    regs.pipeline.max_input_attrib_index.Assign(num_attributes - 1);
    regs.pipeline.vs_outmap_total_minus_1_a.Assign(static_cast<u32>(outputs.size()) - 1);
    regs.pipeline.vs_outmap_total_minus_1_b.Assign(static_cast<u32>(outputs.size()) - 1);
    regs.pipeline.triangle_topology.Assign(draw.topology);

    regs.vs.max_input_attribute_index.Assign(num_attributes - 1);
    regs.vs.shader_mode.Assign(Pica::ShaderRegs::VS);
    regs.vs.main_offset.Assign(0);
    regs.vs.input_attribute_to_register_map_low = 0x76543210;
    regs.vs.input_attribute_to_register_map_high = 0xFEDCBA98;
    regs.vs.output_mask.Assign((1u << outputs.size()) - 1);

    regs.rasterizer.vs_output_total.Assign(static_cast<u32>(outputs.size()));
    for (std::size_t i = 0; i < 7; ++i) {
        auto& out = regs.rasterizer.vs_output_attributes[i];
        if (i < outputs.size()) {
            out.map_x.Assign(outputs[i].x);
            out.map_y.Assign(outputs[i].y);
            out.map_z.Assign(outputs[i].z);
            out.map_w.Assign(outputs[i].w);
        } else {
            out.raw = 0x1F1F1F1F;
        }
    }
    writer.Commit();

    const bool indexed = !draw.indices.empty();
    writer.Raw(indexed ? PICA_REG_INDEX(pipeline.trigger_draw_indexed)
                       : PICA_REG_INDEX(pipeline.trigger_draw),
               1);
    // Restart the primitive assembler so strips/fans do not leak into the next draw.
    writer.Raw(PICA_REG_INDEX(pipeline.restart_primitive), 1);
}

// ---------------------------------------------------------------------------------------------
// Images and comparison
// ---------------------------------------------------------------------------------------------

Common::Vec4<u8> Image::At(u32 x, u32 y) const {
    const std::size_t i = (static_cast<std::size_t>(y) * width + x) * 4;
    return {rgba[i], rgba[i + 1], rgba[i + 2], rgba[i + 3]};
}

VideoCore::PixelFormat ToPixelFormat(Pica::FramebufferRegs::ColorFormat format) {
    return static_cast<VideoCore::PixelFormat>(format);
}

VideoCore::PixelFormat ToPixelFormat(Pica::FramebufferRegs::DepthFormat format) {
    switch (format) {
    case Pica::FramebufferRegs::DepthFormat::D16:
        return VideoCore::PixelFormat::D16;
    case Pica::FramebufferRegs::DepthFormat::D24:
        return VideoCore::PixelFormat::D24;
    case Pica::FramebufferRegs::DepthFormat::D24S8:
        return VideoCore::PixelFormat::D24S8;
    }
    return VideoCore::PixelFormat::Invalid;
}

namespace {

u32 DepthBytes(VideoCore::PixelFormat format) {
    switch (format) {
    case VideoCore::PixelFormat::D16:
        return 2;
    case VideoCore::PixelFormat::D24:
        return 3;
    case VideoCore::PixelFormat::D24S8:
        return 4;
    default:
        FAIL("not a depth format");
        return 0;
    }
}

struct DepthStencil {
    u32 depth;
    u8 stencil;
};

DepthStencil ReadDepth(std::span<const u8> data, u32 x, u32 y, u32 width,
                       VideoCore::PixelFormat format) {
    const u32 bpp = DepthBytes(format);
    // Rows of 8x8 tiles; GetMortonOffset covers the position inside a tile row.
    const u32 offset = (y / 8) * width * 8 * bpp + VideoCore::GetMortonOffset(x, y, bpp);
    const u8* p = data.data() + offset;
    switch (format) {
    case VideoCore::PixelFormat::D16:
        return {static_cast<u32>(p[0] | (p[1] << 8)), 0};
    case VideoCore::PixelFormat::D24:
        return {static_cast<u32>(p[0] | (p[1] << 8) | (p[2] << 16)), 0};
    default:
        return {static_cast<u32>(p[0] | (p[1] << 8) | (p[2] << 16)), p[3]};
    }
}

} // Anonymous namespace

Image DecodeColorBuffer(std::span<const u8> data, u32 width, u32 height,
                        VideoCore::PixelFormat format) {
    Pica::Texture::TextureInfo info{};
    info.physical_address = 0;
    info.width = width;
    info.height = height;
    info.format = static_cast<Pica::TexturingRegs::TextureFormat>(format);
    info.is_shadow_source = false;
    info.SetDefaultStride();
    REQUIRE(data.size() >= static_cast<std::size_t>(info.stride) * (height / 8));

    Image image{width, height, std::vector<u8>(static_cast<std::size_t>(width) * height * 4)};
    for (u32 y = 0; y < height; ++y) {
        for (u32 x = 0; x < width; ++x) {
            const auto texel = Pica::Texture::LookupTexture(data.data(), x, y, info);
            std::memcpy(&image.rgba[(static_cast<std::size_t>(y) * width + x) * 4], texel.AsArray(),
                        4);
        }
    }
    return image;
}

Image DecodeLinear(std::span<const u8> data, u32 width, u32 height, Pica::PixelFormat format) {
    const u32 bpp = Pica::BytesPerPixel(format);
    REQUIRE(data.size() >= static_cast<std::size_t>(width) * height * bpp);
    Image image{width, height, std::vector<u8>(static_cast<std::size_t>(width) * height * 4)};
    for (u32 y = 0; y < height; ++y) {
        for (u32 x = 0; x < width; ++x) {
            const u8* p = data.data() + (static_cast<std::size_t>(y) * width + x) * bpp;
            Common::Vec4<u8> c{};
            switch (format) {
            case Pica::PixelFormat::RGBA8:
                c = Common::Color::DecodeRGBA8(p);
                break;
            case Pica::PixelFormat::RGB8:
                c = Common::Color::DecodeRGB8(p);
                break;
            case Pica::PixelFormat::RGB565:
                c = Common::Color::DecodeRGB565(p);
                break;
            case Pica::PixelFormat::RGB5A1:
                c = Common::Color::DecodeRGB5A1(p);
                break;
            case Pica::PixelFormat::RGBA4:
                c = Common::Color::DecodeRGBA4(p);
                break;
            }
            std::memcpy(&image.rgba[(static_cast<std::size_t>(y) * width + x) * 4], c.AsArray(), 4);
        }
    }
    return image;
}

VideoCore::SurfaceParams MakeSurfaceParams(PAddr addr, u32 width, u32 height,
                                           VideoCore::PixelFormat format, bool tiled,
                                           u32 res_scale) {
    VideoCore::SurfaceParams params;
    params.addr = addr;
    params.width = width;
    params.height = height;
    params.stride = width;
    params.is_tiled = tiled;
    params.pixel_format = format;
    params.res_scale = res_scale;
    params.levels = 1;
    params.UpdateParams();
    return params;
}

Image DecodeDepthBuffer(std::span<const u8> data, u32 width, u32 height,
                        VideoCore::PixelFormat format) {
    Image image{width, height, std::vector<u8>(static_cast<std::size_t>(width) * height * 4)};
    const u32 shift = format == VideoCore::PixelFormat::D16 ? 8 : 16;
    for (u32 y = 0; y < height; ++y) {
        for (u32 x = 0; x < width; ++x) {
            const auto ds = ReadDepth(data, x, y, width, format);
            u8* out = &image.rgba[(static_cast<std::size_t>(y) * width + x) * 4];
            out[0] = out[1] = out[2] = static_cast<u8>(ds.depth >> shift);
            out[3] = format == VideoCore::PixelFormat::D24S8 ? ds.stencil : 0xFF;
        }
    }
    return image;
}

bool CompareResult::Passed(const Tolerance& tolerance) const {
    if (total_pixels == 0) {
        return false;
    }
    return static_cast<double>(mismatched_pixels) <=
           tolerance.max_mismatch_fraction * static_cast<double>(total_pixels);
}

std::string CompareResult::Describe() const {
    return fmt::format("{}/{} pixels ({:.3f}%) exceed tolerance, worst delta {}, first at ({}, {})",
                       mismatched_pixels, total_pixels,
                       total_pixels ? 100.0 * mismatched_pixels / total_pixels : 0.0, worst_delta,
                       first_x, first_y);
}

CompareResult CompareImages(const Image& expected, const Image& actual, u32 max_channel_delta) {
    REQUIRE(expected.width == actual.width);
    REQUIRE(expected.height == actual.height);
    CompareResult result{};
    result.total_pixels = expected.width * expected.height;
    for (u32 y = 0; y < expected.height; ++y) {
        for (u32 x = 0; x < expected.width; ++x) {
            const auto e = expected.At(x, y);
            const auto a = actual.At(x, y);
            u32 delta = 0;
            for (u32 c = 0; c < 4; ++c) {
                delta = std::max<u32>(delta, static_cast<u32>(std::abs(int(e[c]) - int(a[c]))));
            }
            result.worst_delta = std::max(result.worst_delta, delta);
            if (delta > max_channel_delta) {
                if (result.mismatched_pixels == 0) {
                    result.first_x = x;
                    result.first_y = y;
                }
                ++result.mismatched_pixels;
            }
        }
    }
    return result;
}

CompareResult CompareDepthBuffers(std::span<const u8> expected, std::span<const u8> actual,
                                  u32 width, u32 height, VideoCore::PixelFormat format,
                                  u32 max_depth_delta) {
    REQUIRE(expected.size() == actual.size());
    CompareResult result{};
    result.total_pixels = width * height;
    for (u32 y = 0; y < height; ++y) {
        for (u32 x = 0; x < width; ++x) {
            const auto e = ReadDepth(expected, x, y, width, format);
            const auto a = ReadDepth(actual, x, y, width, format);
            const u32 delta = static_cast<u32>(std::abs(s64(e.depth) - s64(a.depth)));
            result.worst_delta = std::max(result.worst_delta, delta);
            if (delta > max_depth_delta || e.stencil != a.stencil) {
                if (result.mismatched_pixels == 0) {
                    result.first_x = x;
                    result.first_y = y;
                }
                ++result.mismatched_pixels;
            }
        }
    }
    return result;
}

namespace {

std::filesystem::path ArtifactDir(std::string_view name) {
    const char* env = std::getenv("METAL_TEST_ARTIFACTS");
    std::filesystem::path root = env ? env : "test-artifacts";
    return root / std::string{name};
}

void WritePng(const std::filesystem::path& path, const Image& image) {
    const unsigned error =
        lodepng::encode(path.string(), image.rgba, image.width, image.height, LCT_RGBA, 8);
    if (error) {
        WARN(fmt::format("failed to write {}: {}", path.string(), lodepng_error_text(error)));
    }
}

} // Anonymous namespace

void DumpImages(std::string_view name, const Image& expected, const Image& actual) {
    const auto dir = ArtifactDir(name);
    std::error_code ec;
    std::filesystem::create_directories(dir, ec);
    WritePng(dir / "expected.png", expected);
    WritePng(dir / "actual.png", actual);

    Image diff{expected.width, expected.height, std::vector<u8>(expected.rgba.size())};
    for (std::size_t i = 0; i < diff.rgba.size(); i += 4) {
        u32 delta = 0;
        for (u32 c = 0; c < 4; ++c) {
            delta = std::max<u32>(delta, std::abs(int(expected.rgba[i + c]) - int(actual.rgba[i + c])));
        }
        const u8 v = static_cast<u8>(std::min<u32>(255, delta * 8));
        diff.rgba[i] = v;
        diff.rgba[i + 1] = 0;
        diff.rgba[i + 2] = delta ? 0 : 40;
        diff.rgba[i + 3] = 255;
    }
    WritePng(dir / "diff.png", diff);
    UNSCOPED_INFO("images written to " << dir.string());
}

// ---------------------------------------------------------------------------------------------
// Differential runs
// ---------------------------------------------------------------------------------------------

namespace {

std::vector<std::vector<u8>> Snapshot(EmuEnv& env, std::span<const Region> regions) {
    std::vector<std::vector<u8>> out;
    out.reserve(regions.size());
    for (const auto& region : regions) {
        const auto bytes = env.Phys(region.addr, region.size);
        out.emplace_back(bytes.begin(), bytes.end());
    }
    return out;
}

template <typename BackendT>
std::vector<std::vector<u8>> RunOnce(const Scenario& scenario, std::span<const Region> regions,
                                     u64 vram_seed) {
    Metal::AutoreleasePool pool;
    auto env = std::make_unique<EmuEnv>(vram_seed);
    BackendT backend{*env};
    scenario(*env, backend);
    backend.Finish();
    return Snapshot(*env, regions);
}

} // Anonymous namespace

bool OracleOnly() {
    const char* value = std::getenv("METAL_TEST_ORACLE_ONLY");
    return value != nullptr && value[0] != '\0' && value[0] != '0';
}

DualResult RunBoth(const Scenario& scenario, std::span<const Region> regions, u64 vram_seed,
                   u32 metal_resolution_factor) {
    if (OracleOnly()) {
        return RunSoftwareTwice(scenario, regions, vram_seed);
    }
    DualResult result;
    {
        ScopedSettings settings{Settings::GraphicsAPI::Software};
        result.software = RunOnce<SoftwareBackend>(scenario, regions, vram_seed);
    }
    {
        ScopedSettings settings{Settings::GraphicsAPI::Metal, metal_resolution_factor};
        result.metal = RunOnce<MetalBackend>(scenario, regions, vram_seed);
    }
    return result;
}

DualResult RunSoftwareTwice(const Scenario& scenario, std::span<const Region> regions,
                            u64 vram_seed) {
    ScopedSettings settings{Settings::GraphicsAPI::Software};
    DualResult result;
    result.software = RunOnce<SoftwareBackend>(scenario, regions, vram_seed);
    result.metal = RunOnce<SoftwareBackend>(scenario, regions, vram_seed);
    return result;
}

void CheckFramebufferScenario(std::string_view name, const FramebufferSetup& fb,
                              const Scenario& scenario, const Tolerance& color_tolerance,
                              const Tolerance* depth_tolerance, u64 vram_seed) {
    std::vector<Region> regions{{fb.color_addr, fb.ColorSize()}};
    if (depth_tolerance) {
        regions.push_back({fb.depth_addr, fb.DepthSize()});
    }

    const auto wrapped = [&](EmuEnv& env, Backend& backend) {
        RegWriter writer{env};
        SetupDefaultState(writer.Regs(), fb);
        writer.Commit();
        scenario(env, backend);
    };
    const auto result = RunBoth(wrapped, regions, vram_seed);

    const auto color_format = ToPixelFormat(fb.color_format);
    const Image expected = DecodeColorBuffer(result.software[0], fb.width, fb.height, color_format);
    const Image actual = DecodeColorBuffer(result.metal[0], fb.width, fb.height, color_format);
    const auto color = CompareImages(expected, actual, color_tolerance.max_channel_delta);
    const bool color_ok = color.Passed(color_tolerance);
    if (OracleOnly()) {
        DumpImages(fmt::format("{}/oracle_color", name), expected, actual);
        if (depth_tolerance) {
            const auto depth_format = ToPixelFormat(fb.depth_format);
            const Image depth =
                DecodeDepthBuffer(result.software[1], fb.width, fb.height, depth_format);
            DumpImages(fmt::format("{}/oracle_depth", name), depth, depth);
        }
    }
    if (!color_ok) {
        DumpImages(fmt::format("{}/color", name), expected, actual);
    }
    INFO("color: " << color.Describe());
    CHECK(color_ok);

    if (depth_tolerance) {
        const auto depth_format = ToPixelFormat(fb.depth_format);
        const auto depth = CompareDepthBuffers(result.software[1], result.metal[1], fb.width,
                                               fb.height, depth_format,
                                               depth_tolerance->max_channel_delta);
        const bool depth_ok = depth.Passed(*depth_tolerance);
        if (!depth_ok) {
            DumpImages(fmt::format("{}/depth", name),
                       DecodeDepthBuffer(result.software[1], fb.width, fb.height, depth_format),
                       DecodeDepthBuffer(result.metal[1], fb.width, fb.height, depth_format));
        }
        INFO("depth: " << depth.Describe());
        CHECK(depth_ok);
    }
}

std::string DescribeByteDiff(std::span<const u8> a, std::span<const u8> b) {
    if (a.size() != b.size()) {
        return fmt::format("sizes differ: {} vs {}", a.size(), b.size());
    }
    std::size_t count = 0;
    std::size_t first = 0;
    for (std::size_t i = 0; i < a.size(); ++i) {
        if (a[i] != b[i]) {
            if (count++ == 0) {
                first = i;
            }
        }
    }
    if (count == 0) {
        return "identical";
    }
    return fmt::format("{} of {} bytes differ, first at offset 0x{:X} ({:02X} vs {:02X})", count,
                       a.size(), first, a[first], b[first]);
}

std::string DescribeByteDiff(const std::vector<std::vector<u8>>& a,
                             const std::vector<std::vector<u8>>& b) {
    if (a.size() != b.size()) {
        return fmt::format("region counts differ: {} vs {}", a.size(), b.size());
    }
    std::string out;
    for (std::size_t i = 0; i < a.size(); ++i) {
        out += fmt::format("region {}: {}; ", i, DescribeByteDiff(a[i], b[i]));
    }
    return out;
}

std::string CurrentTestName() {
    std::string name = Catch::getResultCapture().getCurrentTestName();
    for (char& c : name) {
        if (!std::isalnum(static_cast<unsigned char>(c)) && c != '-' && c != '_') {
            c = '_';
        }
    }
    return name;
}

} // namespace MetalTest
