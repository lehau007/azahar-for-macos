// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <thread>
#include <fmt/format.h>

#include "common/alignment.h"
#include "common/logging/log.h"
#include "video_core/pica/regs_internal.h"
#include "video_core/pica/shader_setup.h"
#include "video_core/renderer_metal/mtl_instance.h"
#include "video_core/renderer_metal/mtl_pipeline_cache.h"
#include "video_core/shader/generator/glsl_fs_shader_gen.h"
#include "video_core/shader/generator/glsl_shader_gen.h"
#include "video_core/shader/generator/metal_experiment.h"
#include "video_core/shader/generator/pica_fs_config.h"

namespace Metal {

using Pica::FramebufferRegs;
using Pica::Shader::Generator::AttribLoadFlags;
using Pica::Shader::Generator::ExtraVSConfig;
using Pica::Shader::Generator::PicaVSConfig;

namespace {

/// Hash id of the trivial vertex shader (never collides with a real config hash in practice).
constexpr u64 TrivialVertexShaderId = 0x5452495649414CULL;

MTL::BlendFactor MakeBlendFactor(FramebufferRegs::BlendFactor factor) {
    static constexpr std::array<MTL::BlendFactor, 15> table{
        MTL::BlendFactorZero,                     // Zero
        MTL::BlendFactorOne,                      // One
        MTL::BlendFactorSourceColor,              // SourceColor
        MTL::BlendFactorOneMinusSourceColor,      // OneMinusSourceColor
        MTL::BlendFactorDestinationColor,         // DestColor
        MTL::BlendFactorOneMinusDestinationColor, // OneMinusDestColor
        MTL::BlendFactorSourceAlpha,              // SourceAlpha
        MTL::BlendFactorOneMinusSourceAlpha,      // OneMinusSourceAlpha
        MTL::BlendFactorDestinationAlpha,         // DestAlpha
        MTL::BlendFactorOneMinusDestinationAlpha, // OneMinusDestAlpha
        MTL::BlendFactorBlendColor,               // ConstantColor
        MTL::BlendFactorOneMinusBlendColor,       // OneMinusConstantColor
        MTL::BlendFactorBlendAlpha,               // ConstantAlpha
        MTL::BlendFactorOneMinusBlendAlpha,       // OneMinusConstantAlpha
        MTL::BlendFactorSourceAlphaSaturated,     // SourceAlphaSaturate
    };
    const auto index = static_cast<std::size_t>(factor);
    if (index >= table.size()) {
        LOG_CRITICAL(Render, "Unknown blend factor {}", index);
        return MTL::BlendFactorOne;
    }
    return table[index];
}

MTL::BlendOperation MakeBlendOperation(FramebufferRegs::BlendEquation equation) {
    static constexpr std::array<MTL::BlendOperation, 5> table{
        MTL::BlendOperationAdd,
        MTL::BlendOperationSubtract,
        MTL::BlendOperationReverseSubtract,
        MTL::BlendOperationMin,
        MTL::BlendOperationMax,
    };
    const auto index = static_cast<std::size_t>(equation);
    if (index >= table.size()) {
        // Same hardware-tested fallback as the Vulkan backend.
        LOG_CRITICAL(Render, "Unknown blend equation {}", index);
        return MTL::BlendOperationAdd;
    }
    return table[index];
}

MTL::CompareFunction MakeCompareFunction(FramebufferRegs::CompareFunc func) {
    static constexpr std::array<MTL::CompareFunction, 8> table{
        MTL::CompareFunctionNever,        MTL::CompareFunctionAlways,
        MTL::CompareFunctionEqual,        MTL::CompareFunctionNotEqual,
        MTL::CompareFunctionLess,         MTL::CompareFunctionLessEqual,
        MTL::CompareFunctionGreater,      MTL::CompareFunctionGreaterEqual,
    };
    const auto index = static_cast<std::size_t>(func);
    return index < table.size() ? table[index] : MTL::CompareFunctionAlways;
}

MTL::StencilOperation MakeStencilOperation(FramebufferRegs::StencilAction action) {
    static constexpr std::array<MTL::StencilOperation, 8> table{
        MTL::StencilOperationKeep,           MTL::StencilOperationZero,
        MTL::StencilOperationReplace,        MTL::StencilOperationIncrementClamp,
        MTL::StencilOperationDecrementClamp, MTL::StencilOperationInvert,
        MTL::StencilOperationIncrementWrap,  MTL::StencilOperationDecrementWrap,
    };
    const auto index = static_cast<std::size_t>(action);
    return index < table.size() ? table[index] : MTL::StencilOperationKeep;
}

MTL::ColorWriteMask MakeColorWriteMask(u16 pica_mask) {
    u64 mask = MTL::ColorWriteMaskNone;
    if (pica_mask & 1) {
        mask |= MTL::ColorWriteMaskRed;
    }
    if (pica_mask & 2) {
        mask |= MTL::ColorWriteMaskGreen;
    }
    if (pica_mask & 4) {
        mask |= MTL::ColorWriteMaskBlue;
    }
    if (pica_mask & 8) {
        mask |= MTL::ColorWriteMaskAlpha;
    }
    return static_cast<MTL::ColorWriteMask>(mask);
}

MTL::VertexFormat MakeVertexFormat(Pica::PipelineRegs::VertexAttributeFormat type, u32 size) {
    using Format = Pica::PipelineRegs::VertexAttributeFormat;
    static constexpr std::array<std::array<MTL::VertexFormat, 4>, 4> table{{
        // BYTE
        {MTL::VertexFormatChar, MTL::VertexFormatChar2, MTL::VertexFormatChar3,
         MTL::VertexFormatChar4},
        // UBYTE
        {MTL::VertexFormatUChar, MTL::VertexFormatUChar2, MTL::VertexFormatUChar3,
         MTL::VertexFormatUChar4},
        // SHORT
        {MTL::VertexFormatShort, MTL::VertexFormatShort2, MTL::VertexFormatShort3,
         MTL::VertexFormatShort4},
        // FLOAT
        {MTL::VertexFormatFloat, MTL::VertexFormatFloat2, MTL::VertexFormatFloat3,
         MTL::VertexFormatFloat4},
    }};
    const auto index = static_cast<std::size_t>(type);
    if (index >= table.size() || size == 0 || size > 4) {
        LOG_ERROR(Render, "Invalid vertex attribute type {} size {}", index, size);
        return MTL::VertexFormatFloat4;
    }
    static_assert(static_cast<u32>(Format::FLOAT) == 3);
    return table[index][size - 1];
}

std::string NSErrorText(NS::Error* error) {
    if (!error) {
        return "unknown error";
    }
    const NS::String* desc = error->localizedDescription();
    return desc ? std::string{desc->utf8String()} : std::string{"unknown error"};
}

/// Reads AZAHAR_MTL_TEST_COMPILE_DELAY_MS (milliseconds added to every shader compilation).
u32 ReadCompileDelay() {
    const char* value = std::getenv("AZAHAR_MTL_TEST_COMPILE_DELAY_MS");
    if (!value || value[0] == '\0') {
        return 0;
    }
    return static_cast<u32>(std::strtoul(value, nullptr, 10));
}

/// Threads per worker pool, as in the Vulkan backend.
std::size_t NumWorkerThreads() {
    return std::max(std::thread::hardware_concurrency(), 2U) / 2;
}

} // Anonymous namespace

MTL::CullMode MakeCullMode(Pica::RasterizerRegs::CullMode mode, bool flip_viewport) {
    switch (mode) {
    case Pica::RasterizerRegs::CullMode::KeepClockWise:
    case Pica::RasterizerRegs::CullMode::KeepCounterClockWise:
        return flip_viewport ? MTL::CullModeFront : MTL::CullModeBack;
    case Pica::RasterizerRegs::CullMode::KeepAll:
    case Pica::RasterizerRegs::CullMode::KeepAll2:
    default:
        return MTL::CullModeNone;
    }
}

MTL::Winding MakeWinding(Pica::RasterizerRegs::CullMode mode) {
    // Same as PicaToVK::FrontFace; the rasterizer must account for any y flip it applies with the
    // viewport (a negative viewport height mirrors the winding, like in Vulkan).
    return mode == Pica::RasterizerRegs::CullMode::KeepCounterClockWise
               ? MTL::WindingClockwise
               : MTL::WindingCounterClockwise;
}

PipelineCache::PipelineCache(const Instance& instance_, Scheduler& scheduler_)
    : instance{instance_}, scheduler{scheduler_}, compile_delay_ms{ReadCompileDelay()},
      async_compile{!Pica::Shader::Generator::MetalExperiment("AZAHAR_MTL_EXP_SYNC_RECORD")} {
    if (!instance.IsValid()) {
        return;
    }
    profile = MakeShaderProfile(instance);
    if (async_compile) {
        shader_workers =
            std::make_unique<Common::ThreadWorker>(NumWorkerThreads(), "MetalShaderWorker");
        pipeline_workers =
            std::make_unique<Common::ThreadWorker>(NumWorkerThreads(), "MetalPipelineWorker");
    }
    trivial_vertex_shader = std::make_unique<Shader>();
    trivial_vertex_shader->id = TrivialVertexShaderId;
    QueueShader(trivial_vertex_shader.get(), "trivial vertex shader",
                [this] { return CompileTrivialVertexShader(instance, true); });
}

PipelineCache::~PipelineCache() {
    // Queued jobs skip their work from now on. Pipeline jobs wait for their shaders, which the
    // shader workers complete (or skip) meanwhile, so the pipeline workers are joined first.
    shutting_down = true;
    pipeline_workers.reset();
    shader_workers.reset();
    // Objects whose job was dropped with the queues: release any waiter (there should be none,
    // the rasterizer drains the scheduler before the cache is destroyed).
    const auto release = [](AsyncHandle* object) {
        if (object && !object->IsDone()) {
            object->MarkDone();
        }
    };
    release(trivial_vertex_shader.get());
    for (auto& [id, shader] : programmable_vertex_cache) {
        release(shader.get());
    }
    for (auto& [id, shader] : fragment_shaders) {
        release(shader.get());
    }
    for (auto& [key, pipeline] : render_pipelines) {
        release(pipeline.get());
    }

    AutoreleasePool pool;
    render_pipelines.clear();
    depth_stencil_states.clear();
    fragment_shaders.clear();
    programmable_vertex_map.clear();
    programmable_vertex_cache.clear();
    trivial_vertex_shader.reset();
}

void PipelineCache::CompileDelay() const {
    if (compile_delay_ms != 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds{compile_delay_ms});
    }
}

void PipelineCache::CompleteShader(Shader& shader, ShaderCompileResult&& result,
                                   std::string_view what) const {
    shader.function = std::move(result.function);
    if (!shader.function) {
        shader.error = std::move(result.error);
        LOG_ERROR(Render, "Failed to compile {} {:016X}: {}", what, shader.id, shader.error);
    }
    shader.MarkDone();
}

template <typename Func>
void PipelineCache::QueueShader(Shader* shader, std::string_view what, Func&& compile) {
    auto job = [this, shader, what, compile = std::forward<Func>(compile)]() mutable {
        if (shutting_down.load(std::memory_order_relaxed)) {
            shader->error = "Pipeline cache destroyed before compilation";
            shader->MarkDone();
            return;
        }
        AutoreleasePool pool;
        CompileDelay();
        CompleteShader(*shader, compile(), what);
    };
    if (shader_workers) {
        shader_workers->QueueWork(std::move(job));
    } else {
        job();
    }
}

ExtraVSConfig PipelineCache::CalcExtraConfig(const PicaVSConfig& config) const {
    ExtraVSConfig extra{};
    extra.use_clip_planes = profile.has_clip_planes;
    extra.use_geometry_shader = false;
    extra.sanitize_mul = profile.enable_accurate_mul;
    extra.separable_shader = true;
    extra.snap_vertices = true;
    extra.load_flags.fill(AttribLoadFlags::Float);

    // Metal has no "scaled" vertex formats: integer attributes are read as int/uint vectors and
    // converted to float by the generated code.
    using Format = Pica::PipelineRegs::VertexAttributeFormat;
    for (u32 i = 0; i < config.state.used_input_vertex_attributes; i++) {
        const auto& attr = config.state.input_vertex_attributes[i];
        if (attr.location >= extra.load_flags.size()) {
            continue;
        }
        switch (static_cast<Format>(attr.type)) {
        case Format::BYTE:
        case Format::SHORT:
            extra.load_flags[attr.location] = AttribLoadFlags::Sint;
            break;
        case Format::UBYTE:
            extra.load_flags[attr.location] = AttribLoadFlags::Uint;
            break;
        case Format::FLOAT:
        default:
            break;
        }
    }
    return extra;
}

const Shader* PipelineCache::GetProgrammableVertexShader(const Pica::RegsInternal& regs,
                                                         Pica::ShaderSetup& setup,
                                                         const VertexLayout& layout) {
    PicaVSConfig config{regs, setup};
    config.state.used_input_vertex_attributes = layout.attribute_count;
    for (u32 i = 0; i < layout.attribute_count && i < MAX_VERTEX_ATTRIBUTES; i++) {
        auto& dst = config.state.input_vertex_attributes[i];
        const auto& src = layout.attributes[i];
        dst.location = static_cast<u8>(src.location.Value());
        dst.type = static_cast<u8>(src.type.Value());
        dst.size = static_cast<u8>(src.size.Value());
    }
    const u64 config_hash = Common::HashCombine(config.Hash(), profile.enable_accurate_mul);

    {
        std::scoped_lock lock{shader_mutex};
        if (const auto it = programmable_vertex_map.find(config_hash);
            it != programmable_vertex_map.end()) {
            return it->second && !it->second->Failed() ? it->second : nullptr;
        }
    }

    // Decompiled here: whether it succeeds decides between the hardware and software paths.
    const ExtraVSConfig extra = CalcExtraConfig(config);
    std::string source = GenerateVertexShaderSource(setup, config, extra);
    if (source.empty()) {
        LOG_ERROR(Render, "Failed to decompile vertex shader {:016X}", config_hash);
        std::scoped_lock lock{shader_mutex};
        programmable_vertex_map.emplace(config_hash, nullptr);
        return nullptr;
    }
    const u64 program_hash = Common::ComputeHash64(source.data(), source.size());

    Shader* shader = nullptr;
    bool is_new = false;
    {
        std::scoped_lock lock{shader_mutex};
        auto [it, inserted] = programmable_vertex_cache.try_emplace(program_hash);
        if (inserted) {
            it->second = std::make_unique<Shader>();
            it->second->id = program_hash;
        }
        shader = it->second.get();
        is_new = inserted;
        programmable_vertex_map.emplace(config_hash, shader);
    }
    if (is_new) {
        QueueShader(shader, "vertex shader", [this, source = std::move(source)] {
            return CompileVertexShaderSource(instance, source);
        });
    }
    return shader->Failed() ? nullptr : shader;
}

const Shader* PipelineCache::GetTrivialVertexShader() const noexcept {
    return trivial_vertex_shader && !trivial_vertex_shader->Failed() ? trivial_vertex_shader.get()
                                                                      : nullptr;
}

const Shader* PipelineCache::GetFragmentShader(const Pica::RegsInternal& regs,
                                               const Pica::Shader::UserConfig& user) {
    return GetFragmentShader(Pica::Shader::FSConfig{regs}, user);
}

const Shader* PipelineCache::GetFragmentShader(const Pica::Shader::FSConfig& config,
                                               const Pica::Shader::UserConfig& user) {
    const u64 id = Common::HashCombine(config.Hash(), static_cast<u64>(user.raw));
    Shader* shader = nullptr;
    {
        std::scoped_lock lock{shader_mutex};
        auto [it, inserted] = fragment_shaders.try_emplace(id);
        if (!inserted) {
            return it->second->Failed() ? nullptr : it->second.get();
        }
        it->second = std::make_unique<Shader>();
        it->second->id = id;
        shader = it->second.get();
    }
    // The MSL is generated in the job, like the Vulkan shader workers generate GLSL. The profile
    // is copied: SetAccurateMul may change it meanwhile.
    QueueShader(shader, "fragment shader", [this, config, user, job_profile = profile] {
        return CompileFragmentShader(instance, job_profile, config, user);
    });
    return shader->Failed() ? nullptr : shader;
}

const Pipeline* PipelineCache::GetRenderPipeline(const Shader& vs, const Shader& fs,
                                                 const PipelineInfo& info) {
    const u64 key = Common::HashCombine(Common::HashCombine(vs.id, fs.id), info.Hash());
    Pipeline* pipeline = nullptr;
    {
        std::scoped_lock lock{pipeline_mutex};
        auto [it, inserted] = render_pipelines.try_emplace(key);
        if (!inserted) {
            // Failures are cached so they are not rebuilt (and re-logged) every draw.
            return it->second->Failed() ? nullptr : it->second.get();
        }
        it->second = std::make_unique<Pipeline>();
        pipeline = it->second.get();
    }
    auto job = [this, pipeline, vs = &vs, fs = &fs, state = info.state] {
        vs->Wait();
        fs->Wait();
        if (!shutting_down.load(std::memory_order_relaxed)) {
            AutoreleasePool pool;
            pipeline->state = BuildRenderPipeline(*vs, *fs, state);
        }
        pipeline->MarkDone();
    };
    if (pipeline_workers) {
        pipeline_workers->QueueWork(std::move(job));
    } else {
        job();
    }
    return pipeline->Failed() ? nullptr : pipeline;
}

MTL::DepthStencilState* PipelineCache::GetDepthStencilState(DepthStencilState state) {
    const u64 key = state.value;
    {
        std::scoped_lock lock{depth_stencil_mutex};
        if (const auto it = depth_stencil_states.find(key); it != depth_stencil_states.end()) {
            return it->second.get();
        }
    }
    Ref<MTL::DepthStencilState> object = BuildDepthStencilState(state);
    std::scoped_lock lock{depth_stencil_mutex};
    return depth_stencil_states.try_emplace(key, std::move(object)).first->second.get();
}

void PipelineCache::QueryBlendEmulation(const Pica::RegsInternal& regs, bool& rgb_emulation,
                                        bool& alpha_emulation) const {
    Pica::Shader::FramebufferConfig framebuffer_config{regs};
    framebuffer_config.ApplyProfile(profile);
    rgb_emulation = framebuffer_config.requested_rgb_blend.RequiresMinMaxEmulation();
    alpha_emulation = framebuffer_config.requested_alpha_blend.RequiresMinMaxEmulation();
}

u16 PipelineCache::GetFinalColorWriteMask(const BlendingState& blending) noexcept {
    // Logic ops are always emulated (Metal has none). NoOp keeps the destination color but must
    // still allow depth writes, so it is implemented with the write mask.
    if (!blending.blend_enable && blending.logic_op == FramebufferRegs::LogicOp::NoOp) {
        return 0;
    }
    return blending.color_write_mask;
}

std::size_t PipelineCache::NumRenderPipelines() const {
    std::scoped_lock lock{pipeline_mutex};
    return render_pipelines.size();
}

std::size_t PipelineCache::NumShaders() const {
    std::scoped_lock lock{shader_mutex};
    return programmable_vertex_cache.size() + fragment_shaders.size() +
           (trivial_vertex_shader ? 1 : 0);
}

Ref<MTL::RenderPipelineState> PipelineCache::BuildRenderPipeline(const Shader& vs,
                                                                 const Shader& fs,
                                                                 const PipelineState& state) const {
    if (!vs.function || !fs.function) {
        LOG_ERROR(Render, "Cannot build a render pipeline from a failed shader");
        return {};
    }

    AutoreleasePool pool;
    Ref<MTL::RenderPipelineDescriptor> desc =
        Adopt(MTL::RenderPipelineDescriptor::alloc()->init());
    desc->setVertexFunction(vs.function.get());
    desc->setFragmentFunction(fs.function.get());
    desc->setInputPrimitiveTopology(MTL::PrimitiveTopologyClassTriangle);
    desc->setRasterSampleCount(std::max<u32>(state.attachments.sample_count, 1));
    desc->setLabel(MakeNSString(fmt::format("VS {:016X} FS {:016X}", vs.id, fs.id)));

    // Color attachment and blending.
    const BlendingState& blending = state.blending;
    MTL::RenderPipelineColorAttachmentDescriptor* color = desc->colorAttachments()->object(0);
    color->setPixelFormat(static_cast<MTL::PixelFormat>(state.attachments.color));
    if (state.attachments.color != MTL::PixelFormatInvalid) {
        auto src_color = MakeBlendFactor(blending.src_color_blend_factor);
        auto dst_color = MakeBlendFactor(blending.dst_color_blend_factor);
        auto color_op = MakeBlendOperation(blending.color_blend_eq);
        auto src_alpha = MakeBlendFactor(blending.src_alpha_blend_factor);
        auto dst_alpha = MakeBlendFactor(blending.dst_alpha_blend_factor);
        auto alpha_op = MakeBlendOperation(blending.alpha_blend_eq);
        // Min/max with factors is emulated in the fragment shader: pass its output through.
        if (blending.rgb_blend_emulation) {
            src_color = MTL::BlendFactorOne;
            dst_color = MTL::BlendFactorZero;
            color_op = MTL::BlendOperationAdd;
        }
        if (blending.alpha_blend_emulation) {
            src_alpha = MTL::BlendFactorOne;
            dst_alpha = MTL::BlendFactorZero;
            alpha_op = MTL::BlendOperationAdd;
        }
        // Without blending the logic op is emulated in the shader (or by programmable blending
        // later), so fixed-function blending stays off.
        color->setBlendingEnabled(blending.blend_enable != 0);
        color->setSourceRGBBlendFactor(src_color);
        color->setDestinationRGBBlendFactor(dst_color);
        color->setRgbBlendOperation(color_op);
        color->setSourceAlphaBlendFactor(src_alpha);
        color->setDestinationAlphaBlendFactor(dst_alpha);
        color->setAlphaBlendOperation(alpha_op);
        color->setWriteMask(MakeColorWriteMask(GetFinalColorWriteMask(blending)));
    }
    desc->setDepthAttachmentPixelFormat(static_cast<MTL::PixelFormat>(state.attachments.depth));
    desc->setStencilAttachmentPixelFormat(
        static_cast<MTL::PixelFormat>(state.attachments.stencil));

    // Vertex input.
    const VertexLayout& layout = state.vertex_layout;
    MTL::VertexDescriptor* vertex_desc = desc->vertexDescriptor();
    for (u32 i = 0; i < layout.binding_count && i < MAX_VERTEX_BINDINGS; i++) {
        const VertexBinding& binding = layout.bindings[i];
        MTL::VertexBufferLayoutDescriptor* buffer_layout =
            vertex_desc->layouts()->object(ShaderBinding::VertexBufferBase + binding.binding);
        const u32 stride = std::max<u32>(Common::AlignUp<u32>(binding.byte_count, 4), 4);
        buffer_layout->setStride(stride);
        if (binding.fixed) {
            buffer_layout->setStepFunction(MTL::VertexStepFunctionConstant);
            buffer_layout->setStepRate(0);
        } else {
            buffer_layout->setStepFunction(MTL::VertexStepFunctionPerVertex);
            buffer_layout->setStepRate(1);
        }
    }
    for (u32 i = 0; i < layout.attribute_count && i < MAX_VERTEX_ATTRIBUTES; i++) {
        const VertexAttribute& attr = layout.attributes[i];
        MTL::VertexAttributeDescriptor* attribute =
            vertex_desc->attributes()->object(attr.location);
        attribute->setFormat(MakeVertexFormat(attr.type, attr.size));
        attribute->setOffset(attr.offset);
        attribute->setBufferIndex(ShaderBinding::VertexBufferBase + attr.binding);
    }

    const CompileTimer timer{CompileStep::Pipeline};
    NS::Error* error = nullptr;
    Ref<MTL::RenderPipelineState> pipeline =
        Adopt(instance.GetDevice()->newRenderPipelineState(desc.get(), &error));
    if (!pipeline) {
        LOG_ERROR(Render, "Failed to create render pipeline (VS {:016X}, FS {:016X}): {}", vs.id,
                  fs.id, NSErrorText(error));
    }
    return pipeline;
}

Ref<MTL::DepthStencilState> PipelineCache::BuildDepthStencilState(DepthStencilState state) const {
    AutoreleasePool pool;
    Ref<MTL::DepthStencilDescriptor> desc = Adopt(MTL::DepthStencilDescriptor::alloc()->init());
    if (state.depth_test_enable) {
        desc->setDepthCompareFunction(MakeCompareFunction(state.depth_compare_op));
        desc->setDepthWriteEnabled(state.depth_write_enable != 0);
    } else {
        // Disabled depth test: always pass, never write (Vulkan semantics).
        desc->setDepthCompareFunction(MTL::CompareFunctionAlways);
        desc->setDepthWriteEnabled(false);
    }

    if (state.stencil_test_enable) {
        Ref<MTL::StencilDescriptor> stencil = Adopt(MTL::StencilDescriptor::alloc()->init());
        stencil->setStencilCompareFunction(MakeCompareFunction(state.stencil_compare_op));
        stencil->setStencilFailureOperation(MakeStencilOperation(state.stencil_fail_op));
        stencil->setDepthFailureOperation(MakeStencilOperation(state.stencil_depth_fail_op));
        stencil->setDepthStencilPassOperation(MakeStencilOperation(state.stencil_pass_op));
        stencil->setReadMask(static_cast<u32>(state.stencil_compare_mask.Value()));
        stencil->setWriteMask(static_cast<u32>(state.stencil_write_mask.Value()));
        desc->setFrontFaceStencil(stencil.get());
        desc->setBackFaceStencil(stencil.get());
    }

    Ref<MTL::DepthStencilState> object =
        Adopt(instance.GetDevice()->newDepthStencilState(desc.get()));
    if (!object) {
        LOG_ERROR(Render, "Failed to create depth-stencil state {:016X}", state.value);
    }
    return object;
}

} // namespace Metal
