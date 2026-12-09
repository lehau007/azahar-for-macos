// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// Owner: Agent D (core draw path), Agents E/F (feature sections, see the hooks at the end).

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstring>
#include "common/alignment.h"
#include "common/literals.h"
#include "common/logging/log.h"
#include "common/microprofile.h"
#include "common/settings.h"
#include "core/memory.h"
#include "video_core/pica/pica_core.h"
#include "video_core/renderer_metal/mtl_instance.h"
#include "video_core/renderer_metal/mtl_rasterizer.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/shader/generator/metal_experiment.h"
#include "video_core/shader/generator/pica_fs_config.h"
#include "video_core/texture/texture_decode.h"

namespace Metal {

namespace {

MICROPROFILE_DEFINE(Metal_VS, "Metal", "Vertex Shader Setup", MP_RGB(192, 128, 128));
MICROPROFILE_DEFINE(Metal_Drawing, "Metal", "Drawing", MP_RGB(128, 128, 192));

using namespace Common::Literals;
using TriangleTopology = Pica::PipelineRegs::TriangleTopology;
using VideoCore::SurfaceType;

constexpr u64 STREAM_BUFFER_SIZE = 64_MiB;
constexpr u64 TEXTURE_BUFFER_SIZE = 2_MiB;

/// Alignment of every vertex/index range written into the stream buffer.
constexpr u64 VERTEX_DATA_ALIGNMENT = 16;

bool HasStencil(MTL::PixelFormat format) {
    return format == MTL::PixelFormatDepth32Float_Stencil8 ||
           format == MTL::PixelFormatDepth24Unorm_Stencil8 ||
           format == MTL::PixelFormatX32_Stencil8 || format == MTL::PixelFormatStencil8;
}

/// Creates a texture buffer view over a whole stream buffer (like Vulkan's buffer views).
Ref<MTL::Texture> MakeTextureBufferView(StreamBuffer& buffer, MTL::PixelFormat format, u32 bpp) {
    const NS::UInteger width = buffer.Size() / bpp;
    MTL::TextureDescriptor* desc = MTL::TextureDescriptor::textureBufferDescriptor(
        format, width, MTL::ResourceStorageModeShared, MTL::TextureUsageShaderRead);
    Ref<MTL::Texture> view = Adopt(buffer.Handle()->newTexture(desc, 0, width * bpp));
    ASSERT_MSG(view, "Unable to create a texture buffer view");
    return view;
}

} // Anonymous namespace

RasterizerMetal::RasterizerMetal(Memory::MemorySystem& memory, Pica::PicaCore& pica,
                                 VideoCore::CustomTexManager& custom_tex_manager,
                                 VideoCore::RendererBase& renderer, const Instance& instance_,
                                 Scheduler& scheduler_)
    : RasterizerAccelerated{memory, pica}, instance{instance_}, scheduler{scheduler_},
      pipeline_cache{instance, scheduler}, runtime{instance, scheduler},
      res_cache{memory, custom_tex_manager, runtime, regs, renderer},
      stream_buffer{instance, scheduler, STREAM_BUFFER_SIZE},
      texture_lf_buffer{instance, scheduler, TEXTURE_BUFFER_SIZE},
      texture_buffer{instance, scheduler, TEXTURE_BUFFER_SIZE} {
    AutoreleasePool pool;
    MakeSoftwareVertexLayout();

    texture_lf_view = MakeTextureBufferView(texture_lf_buffer, MTL::PixelFormatRG32Float, 8);
    texture_rg_view = MakeTextureBufferView(texture_buffer, MTL::PixelFormatRG32Float, 8);
    texture_rgba_view = MakeTextureBufferView(texture_buffer, MTL::PixelFormatRGBA32Float, 16);

    // 1x1 r32uint texture for the usampler2D (shadow) and shadow image slots when unused.
    MTL::TextureDescriptor* desc = MTL::TextureDescriptor::texture2DDescriptor(
        MTL::PixelFormatR32Uint, 1, 1, false);
    desc->setStorageMode(MTL::StorageModeShared);
    desc->setUsage(MTL::TextureUsageShaderRead | MTL::TextureUsageShaderWrite);
    dummy_uint_texture = Adopt(instance.GetDevice()->newTexture(desc));
    ASSERT_MSG(dummy_uint_texture, "Unable to create the dummy r32uint texture");
    const u32 zero = 0;
    dummy_uint_texture->replaceRegion(MTL::Region::Make2D(0, 0, 1, 1), 0, &zero, sizeof(zero));
    dummy_uint_texture->setLabel(MakeNSString("Dummy r32uint"));
}

RasterizerMetal::~RasterizerMetal() {
    // Recorded draws reference pipeline cache entries and stream buffers: execute them all
    // before those are destroyed.
    scheduler.Finish();
}

void RasterizerMetal::TickFrame() {
    res_cache.TickFrame();
}

// ---------------------------------------------------------------------------------------------
// Draw entry points
// ---------------------------------------------------------------------------------------------

void RasterizerMetal::DrawTriangles() {
    if (vertex_batch.empty()) {
        return;
    }
    pipeline_info.state.vertex_layout = software_layout;
    Draw(false, false);
}

bool RasterizerMetal::AccelerateDrawBatch(bool is_indexed) {
    // Metal has no geometry shaders: GS draws use the software vertex/geometry path.
    if (regs.pipeline.use_gs != Pica::PipelineRegs::UseGS::No) {
        return false;
    }

    MICROPROFILE_SCOPE(Metal_VS);
    vertex_info = AnalyzeVertexArray(is_indexed, 4);
    if (vertex_info.Invalid()) {
        // Nothing can be drawn from an invalid vertex array (same as the Vulkan backend).
        ++accelerated_draw_count;
        return true;
    }

    // Only the layout is built here: the vertex data is written right before the draw is
    // recorded (see Draw), so that no stream buffer range is committed to an older tick.
    SetupVertexLayout();
    pipeline_cache.SetAccurateMul(accurate_mul);
    vertex_shader = pipeline_cache.GetProgrammableVertexShader(regs, pica.vs_setup,
                                                               pipeline_info.state.vertex_layout);
    if (!vertex_shader) {
        return false;
    }

    Draw(true, is_indexed);
    ++accelerated_draw_count;
    return true;
}

void RasterizerMetal::Draw(bool accelerate, bool is_indexed) {
    MICROPROFILE_SCOPE(Metal_Drawing);
    AutoreleasePool pool;
    SyncDrawState();

    // 1. Framebuffer (rasterizer cache: may upload, blit or end the current encoder).
    const bool shadow_rendering = regs.framebuffer.IsShadowRendering();
    const bool has_stencil = regs.framebuffer.HasStencil();
    const bool write_color_fb =
        shadow_rendering || PipelineCache::GetFinalColorWriteMask(pipeline_info.state.blending);
    const bool write_depth_fb =
        (depth_stencil.depth_test_enable && depth_stencil.depth_write_enable) ||
        (has_stencil && depth_stencil.stencil_test_enable && depth_stencil.stencil_write_mask);
    const bool using_color_fb =
        regs.framebuffer.framebuffer.GetColorBufferPhysicalAddress() != 0 && write_color_fb;
    const bool using_depth_fb =
        !shadow_rendering && regs.framebuffer.framebuffer.GetDepthBufferPhysicalAddress() != 0 &&
        (write_depth_fb || regs.framebuffer.output_merger.depth_test_enable != 0 ||
         (has_stencil && depth_stencil.stencil_test_enable));

    const auto fb_helper = res_cache.GetFramebufferSurfaces(using_color_fb, using_depth_fb);
    const Framebuffer& framebuffer = *fb_helper.Framebuffer();
    MTL::Texture* color_texture =
        shadow_rendering ? nullptr : framebuffer.Attachment(SurfaceType::Color);
    MTL::Texture* depth_texture = framebuffer.Attachment(SurfaceType::DepthStencil);
    const auto draw_rect = fb_helper.DrawRect();
    if ((!color_texture && !depth_texture && !shadow_rendering) || draw_rect.GetArea() == 0 ||
        (shadow_rendering && !framebuffer.Attachment(SurfaceType::Color))) {
        vertex_batch.clear();
        return;
    }

    // Render target size (attachments are bound at the framebuffer's mip level).
    u32 target_width = std::numeric_limits<u32>::max();
    u32 target_height = std::numeric_limits<u32>::max();
    const auto level_extent = [&](MTL::Texture* texture, u32 level) {
        target_width = std::min<u32>(target_width, std::max<u32>(texture->width() >> level, 1));
        target_height = std::min<u32>(target_height, std::max<u32>(texture->height() >> level, 1));
    };
    if (shadow_rendering) {
        level_extent(framebuffer.Attachment(SurfaceType::Color), 0);
    }
    if (color_texture) {
        level_extent(color_texture, framebuffer.color_level);
    }
    if (depth_texture) {
        level_extent(depth_texture, framebuffer.depth_level);
    }
    // The generated fragment shaders always write depth, which Metal only accepts with a depth
    // attachment: draws without a depth buffer get a scratch one (never stored).
    const bool dummy_depth = !depth_texture;
    if (dummy_depth) {
        depth_texture = GetScratchDepthTexture(target_width, target_height);
    }
    const u32 depth_level = dummy_depth ? 0 : framebuffer.depth_level;
    if (framebuffer.Samples() > 1) {
        LOG_WARNING(Render, "Multisampled rendering is not implemented, drawing single sampled");
    }

    // PICA scissor test (done in the fragment shader).
    const auto [scissor_x1, scissor_y2, scissor_x2, scissor_y1] = fb_helper.Scissor();
    fs_data.scissor_x1 = scissor_x1;
    fs_data.scissor_x2 = scissor_x2;
    fs_data.scissor_y1 = scissor_y1;
    fs_data.scissor_y2 = scissor_y2;

    // 2. Fragment resources (rasterizer cache as well).
    fragment_resources = {};
    const MTL::Texture* null_texture = res_cache.GetSurface(VideoCore::NULL_SURFACE_ID).Texture();
    MTL::SamplerState* null_sampler = res_cache.GetSampler(VideoCore::NULL_SAMPLER_ID).Handle();
    fragment_resources.textures.fill(const_cast<MTL::Texture*>(null_texture));
    fragment_resources.samplers.fill(null_sampler);
    fragment_resources.textures[ShaderBinding::ShadowBuffer] = dummy_uint_texture.get();
    fragment_resources.textures[ShaderBinding::LutLF] = texture_lf_view.get();
    fragment_resources.textures[ShaderBinding::LutRG] = texture_rg_view.get();
    fragment_resources.textures[ShaderBinding::LutRGBA] = texture_rgba_view.get();
    SyncTextureUnits(framebuffer);
    SyncUtilityTextures(framebuffer);

    // 3. Shaders and pipeline state objects (CPU only).
    // The fragment shader emulates the output merger exactly (blending and logic ops with
    // framebuffer fetch, truncation to the color and depth formats), see
    // FragmentModule::WriteMetalOutputMerger / WriteMetalDepthOutput.
    Pica::Shader::FSConfig fs_config{regs};
    if (!dummy_depth) {
        fs_config.framebuffer.depth_format.Assign(regs.framebuffer.framebuffer.depth_format);
    }
    if (color_texture) {
        fs_config.framebuffer.color_format.Assign(regs.framebuffer.framebuffer.color_format);
    } else {
        // No color attachment to read or write: nothing to emulate (avoids framebuffer fetch).
        fs_config.framebuffer.alphablend_enable.Assign(0);
        fs_config.framebuffer.requested_logic_op = Pica::FramebufferRegs::LogicOp::Copy;
        fs_config.framebuffer.requested_rgb_blend.SetMinMaxEmulationDisabled();
        fs_config.framebuffer.requested_alpha_blend.SetMinMaxEmulationDisabled();
    }
    const Shader* fragment_shader = pipeline_cache.GetFragmentShader(fs_config, user_config);
    const Shader* vs = accelerate ? vertex_shader : pipeline_cache.GetTrivialVertexShader();
    if (!fragment_shader || !vs) {
        vertex_batch.clear();
        return;
    }

    const MTL::PixelFormat depth_format = depth_texture->pixelFormat();
    const bool depth_has_stencil = HasStencil(depth_format);
    auto& attachments = pipeline_info.state.attachments;
    attachments.color = color_texture ? color_texture->pixelFormat() : MTL::PixelFormatInvalid;
    attachments.depth = depth_format;
    attachments.stencil = depth_has_stencil ? depth_format : MTL::PixelFormatInvalid;
    attachments.sample_count = 1;
    if (!accelerate) {
        pipeline_info.state.vertex_layout = software_layout;
    }
    // A future: created on a pipeline worker, waited for on the recording thread.
    const Pipeline* pipeline =
        pipeline_cache.GetRenderPipeline(*vs, *fragment_shader, pipeline_info);
    if (!pipeline) {
        vertex_batch.clear();
        return;
    }

    if (dummy_depth) {
        depth_stencil.value = 0;
    } else if (!depth_has_stencil) {
        depth_stencil.stencil_test_enable.Assign(0);
    }
    MTL::DepthStencilState* depth_stencil_state =
        pipeline_cache.GetDepthStencilState(depth_stencil);

    // 4. Stream buffer uploads. Every range the draw reads must be committed in the tick the
    //    draw is recorded in: a committed range is only guarded by the tick it was committed
    //    in. A Map() that wraps a ring waits for the ranges of its previous lap and submits the
    //    current tick if one of them belongs to it. The vertex data (vertex arrays, fixed
    //    attributes and indices, or the software vertices) is therefore uploaded with a single
    //    mapping, made after the LUTs; if that mapping submitted the tick, the LUTs are
    //    uploaded again in the new tick. Nothing after that can submit the command buffer
    //    before the draw is recorded.
    SyncLightingLuts();
    SyncProcTexLuts();
    if (accelerate && pica.vs_setup.uniforms_dirty) {
        vs_pica_data.SetFromRegs(pica.vs_setup);
        pica.vs_setup.uniforms_dirty = false;
    }

    const u64 lut_tick = scheduler.CurrentTick();
    u32 index_count = 0;
    u32 index_offset = 0;
    if (accelerate) {
        index_count = UploadVertexData(is_indexed, index_offset);
    } else {
        const u32 vertex_size = static_cast<u32>(vertex_batch.size() * sizeof(HardwareVertex));
        auto [buffer, offset, _] = stream_buffer.Map(vertex_size, VERTEX_DATA_ALIGNMENT);
        std::memcpy(buffer, vertex_batch.data(), vertex_size);
        stream_buffer.Commit(vertex_size);
        binding_offsets[0] = offset;
    }

    const u64 draw_tick = scheduler.CurrentTick();
    if (draw_tick != lut_tick) {
        // The vertex data was committed after the submission, in draw_tick. The LUT syncs see
        // that their tables were uploaded in an older tick and upload them again. They cannot
        // submit draw_tick: their rings committed nothing in it yet, so every range they may
        // wait for belongs to an already submitted tick.
        SyncLightingLuts();
        SyncProcTexLuts();
        ASSERT_MSG(scheduler.CurrentTick() == draw_tick,
                   "LUT upload submitted the tick of the draw's vertex data");
    }

    // 5. Record the draw: everything is captured by value, the textures that the rasterizer
    //    cache may destroy before the closure runs are retained.
    DrawCommand command{};
    if (color_texture) {
        command.pass.color = RenderAttachment{
            .texture = Retain(color_texture),
            .level = framebuffer.color_level,
            .slice = 0,
            .load = MTL::LoadActionLoad,
            .store = MTL::StoreActionStore,
        };
    }
    // The scratch depth buffer is loaded (its contents are irrelevant) rather than cleared so
    // that consecutive draws can share one render encoder; it is never stored.
    const MTL::StoreAction depth_store =
        dummy_depth ? MTL::StoreActionDontCare : MTL::StoreActionStore;
    command.pass.depth = RenderAttachment{
        .texture = Retain(depth_texture),
        .level = depth_level,
        .slice = 0,
        .load = MTL::LoadActionLoad,
        .store = depth_store,
    };
    if (depth_has_stencil) {
        command.pass.stencil = command.pass.depth;
    }
    command.pipeline = pipeline;
    command.depth_stencil = depth_stencil_state;

    // Vulkan-style viewport (y down in framebuffer space): flip with a negative height.
    const auto viewport = fb_helper.Viewport();
    command.viewport = MTL::Viewport{
        .originX = static_cast<double>(viewport.x),
        .originY = static_cast<double>(viewport.y + viewport.height),
        .width = static_cast<double>(viewport.width),
        .height = -static_cast<double>(viewport.height),
        .znear = 0.0,
        .zfar = 1.0,
    };
    const u32 scissor_left = std::min<u32>(draw_rect.left, target_width);
    const u32 scissor_bottom = std::min<u32>(draw_rect.bottom, target_height);
    command.scissor = MTL::ScissorRect{
        .x = scissor_left,
        .y = scissor_bottom,
        .width = std::min<u32>(draw_rect.right, target_width) - scissor_left,
        .height = std::min<u32>(draw_rect.top, target_height) - scissor_bottom,
    };
    FillDrawState(command, accelerate);

    if (accelerate) {
        command.primitive = regs.pipeline.triangle_topology == TriangleTopology::Strip
                                ? MTL::PrimitiveTypeTriangleStrip
                                : MTL::PrimitiveTypeTriangle;
        command.index_count = index_count;
        command.index_offset = index_offset;
        command.vertex_count = index_count == 0 &&
                                       regs.pipeline.triangle_topology != TriangleTopology::Fan
                                   ? regs.pipeline.num_vertices
                                   : 0;
    } else {
        command.primitive = MTL::PrimitiveTypeTriangle;
        command.vertex_count = static_cast<u32>(vertex_batch.size());
    }

    scheduler.Record([command = std::move(command)](CommandContext& ctx) {
        command.Encode(ctx);
    });

    vertex_batch.clear();
    vs_data_dirty = false;
    fs_data_dirty = false;
}

void RasterizerMetal::DrawCommand::Encode(CommandContext& ctx) const {
    // The pipeline may still be compiling: wait here, on the recording thread.
    pipeline->Wait();
    if (!pipeline->state) {
        return; // Creation failed (logged by the pipeline cache): skip the draw.
    }
    MTL::RenderCommandEncoder* encoder = ctx.RenderEncoder(pass);
    encoder->setRenderPipelineState(pipeline->state.get());
    encoder->setDepthStencilState(depth_stencil);
    encoder->setViewport(viewport);
    encoder->setScissorRect(scissor);
    encoder->setCullMode(cull_mode);
    encoder->setFrontFacingWinding(front_face);
    encoder->setStencilReferenceValue(stencil_reference);
    encoder->setBlendColor(blend_color[0], blend_color[1], blend_color[2], blend_color[3]);

    // Uniform blocks (all well below the 4 KiB setBytes limit).
    encoder->setVertexBytes(&vs_pica_data, sizeof(vs_pica_data), ShaderBinding::VSPicaUniforms);
    encoder->setVertexBytes(vs_bytes.data(), vs_bytes.size(), ShaderBinding::VSUniforms);
    encoder->setFragmentBytes(&fs_data, sizeof(fs_data), ShaderBinding::FSUniforms);

    for (u32 i = 0; i < binding_count; ++i) {
        encoder->setVertexBuffer(vertex_buffer, binding_offsets[i],
                                 ShaderBinding::VertexBufferBase + i);
    }
    encoder->setFragmentTextures(textures.data(), NS::Range::Make(0, textures.size()));
    encoder->setFragmentSamplerStates(samplers.data(), NS::Range::Make(0, samplers.size()));

    if (index_count > 0) {
        encoder->drawIndexedPrimitives(primitive, index_count, MTL::IndexTypeUInt32, vertex_buffer,
                                       index_offset);
    } else if (vertex_count > 0) {
        encoder->drawPrimitives(primitive, NS::UInteger{0}, vertex_count);
    }
}

// ---------------------------------------------------------------------------------------------
// Fixed-function state
// ---------------------------------------------------------------------------------------------

void RasterizerMetal::SyncDrawState() {
    SyncDrawUniforms();

    const auto& framebuffer_regs = regs.framebuffer.framebuffer;
    const auto& output_merger = regs.framebuffer.output_merger;

    // Culling: not part of Metal pipelines.
    const bool is_flipped = framebuffer_regs.IsFlipped();
    cull_mode = MakeCullMode(regs.rasterizer.cull_mode, is_flipped);
    front_face = MakeWinding(regs.rasterizer.cull_mode);

    // Blending and logic ops are done by the fragment shader (programmable blending, see
    // Draw()), so fixed-function blending stays disabled. The fields are still filled for the
    // pipeline key; NoOp only matters without blending (it selects a zero write mask).
    BlendingState& blending = pipeline_info.state.blending;
    blending.blend_enable = false;
    blending.color_blend_eq.Assign(output_merger.alpha_blending.blend_equation_rgb);
    blending.alpha_blend_eq.Assign(output_merger.alpha_blending.blend_equation_a);
    blending.src_color_blend_factor.Assign(output_merger.alpha_blending.factor_source_rgb);
    blending.dst_color_blend_factor.Assign(output_merger.alpha_blending.factor_dest_rgb);
    blending.src_alpha_blend_factor.Assign(output_merger.alpha_blending.factor_source_a);
    blending.dst_alpha_blend_factor.Assign(output_merger.alpha_blending.factor_dest_a);
    blending.logic_op = output_merger.alphablend_enable ? Pica::FramebufferRegs::LogicOp::Copy
                                                        : output_merger.logic_op.Value();
    blending.color_write_mask = framebuffer_regs.allow_color_write != 0
                                    ? (output_merger.depth_color_mask >> 8) & 0xF
                                    : 0;
    blending.rgb_blend_emulation.Assign(0);
    blending.alpha_blend_emulation.Assign(0);
    static const bool fixed_merger =
        Pica::Shader::Generator::MetalExperiment("AZAHAR_MTL_EXP_FIXED_MERGER");
    if (fixed_merger) {
        // Experiment: fixed-function blending like the Vulkan backend.
        blending.blend_enable = output_merger.alphablend_enable;
        bool rgb_emulation = false;
        bool alpha_emulation = false;
        pipeline_cache.QueryBlendEmulation(regs, rgb_emulation, alpha_emulation);
        blending.rgb_blend_emulation.Assign(rgb_emulation);
        blending.alpha_blend_emulation.Assign(alpha_emulation);
    }

    const auto& blend_const = output_merger.blend_const;
    blend_color = {blend_const.r / 255.f, blend_const.g / 255.f, blend_const.b / 255.f,
                   blend_const.a / 255.f};

    // Stencil.
    const auto& stencil_test = output_merger.stencil_test;
    depth_stencil.value = 0;
    depth_stencil.stencil_test_enable.Assign(stencil_test.enable && regs.framebuffer.HasStencil());
    depth_stencil.stencil_fail_op.Assign(stencil_test.action_stencil_fail);
    depth_stencil.stencil_pass_op.Assign(stencil_test.action_depth_pass);
    depth_stencil.stencil_depth_fail_op.Assign(stencil_test.action_depth_fail);
    depth_stencil.stencil_compare_op.Assign(stencil_test.func);
    depth_stencil.stencil_compare_mask.Assign(stencil_test.input_mask);
    depth_stencil.stencil_write_mask.Assign(
        framebuffer_regs.allow_depth_stencil_write != 0 ? stencil_test.write_mask.Value() : 0);
    stencil_reference = stencil_test.reference_value;

    // Depth (Vulkan semantics: the test is enabled when testing or writing).
    const bool depth_test = output_merger.depth_test_enable == 1;
    depth_stencil.depth_test_enable.Assign(depth_test || output_merger.depth_write_enable == 1);
    depth_stencil.depth_compare_op.Assign(depth_test ? output_merger.depth_test_func.Value()
                                                     : Pica::FramebufferRegs::CompareFunc::Always);
    depth_stencil.depth_write_enable.Assign(framebuffer_regs.allow_depth_stencil_write != 0 &&
                                            output_merger.depth_write_enable);
}

MTL::Texture* RasterizerMetal::GetScratchDepthTexture(u32 width, u32 height) {
    const u64 key = (u64{width} << 32) | height;
    auto& texture = scratch_depth_textures[key];
    if (!texture) {
        MTL::TextureDescriptor* desc = MTL::TextureDescriptor::texture2DDescriptor(
            MTL::PixelFormatDepth16Unorm, width, height, false);
        desc->setStorageMode(MTL::StorageModePrivate);
        desc->setUsage(MTL::TextureUsageRenderTarget);
        texture = Adopt(instance.GetDevice()->newTexture(desc));
        ASSERT_MSG(texture, "Unable to create a {}x{} scratch depth texture", width, height);
        texture->setLabel(MakeNSString("Scratch depth"));
    }
    return texture.get();
}

void RasterizerMetal::FillDrawState(DrawCommand& command, bool accelerate) {
    command.cull_mode = cull_mode;
    command.front_face = front_face;
    command.stencil_reference = stencil_reference;
    command.blend_color = blend_color;

    command.vs_pica_data = vs_pica_data;
    // vs_data with the PICA viewport half size in the std140 padding after flip_viewport, read
    // by the Metal vertex shaders to snap positions to the 1/16 pixel grid (GetVSUniformBlock).
    using VSUniformData = Pica::Shader::Generator::VSUniformData;
    static_assert(offsetof(VSUniformData, clip_coef) == 16);
    constexpr std::size_t ViewportHalfOffset = 8;
    std::memcpy(command.vs_bytes.data(), &vs_data, sizeof(vs_data));
    const std::array<float, 2> viewport_half{
        Pica::f24::FromRaw(regs.rasterizer.viewport_size_x).ToFloat32(),
        Pica::f24::FromRaw(regs.rasterizer.viewport_size_y).ToFloat32()};
    std::memcpy(command.vs_bytes.data() + ViewportHalfOffset, viewport_half.data(),
                sizeof(viewport_half));
    command.fs_data = fs_data;

    // Vertex buffers.
    const VertexLayout& layout =
        accelerate ? pipeline_info.state.vertex_layout : software_layout;
    command.vertex_buffer = stream_buffer.Handle();
    command.binding_count = layout.binding_count;
    command.binding_offsets = binding_offsets;

    // Fragment resources. Textures owned by the rasterizer (and the null surfaces of the cache,
    // which live as long as it) are referenced raw; the others (surfaces, their copies and
    // views) are retained by the command.
    command.textures = fragment_resources.textures;
    command.samplers = fragment_resources.samplers;
    const MTL::Texture* null_texture = res_cache.GetSurface(VideoCore::NULL_SURFACE_ID).Texture();
    const MTL::Texture* null_cube = res_cache.GetSurface(VideoCore::NULL_SURFACE_CUBE_ID).Texture();
    for (std::size_t i = 0; i < command.textures.size(); ++i) {
        MTL::Texture* texture = command.textures[i];
        if (texture && texture != null_texture && texture != null_cube &&
            texture != dummy_uint_texture.get() && texture != texture_lf_view.get() &&
            texture != texture_rg_view.get() && texture != texture_rgba_view.get()) {
            command.keep_alive[i] = Retain(texture);
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Vertex input
// ---------------------------------------------------------------------------------------------

void RasterizerMetal::SetupVertexLayout() {
    const auto& vertex_attributes = regs.pipeline.vertex_attributes;
    const PAddr base_address = vertex_attributes.GetPhysicalBaseAddress();
    const u32 vertex_num = vertex_info.vs_input_index_max - vertex_info.vs_input_index_min + 1;

    // Start from a zeroed layout so that equal layouts hash equally.
    VertexLayout& layout = pipeline_info.state.vertex_layout;
    layout = VertexLayout{};
    layout.attribute_count = 16;
    enable_attributes.fill(false);
    loader_uploads.clear();

    /**
     * The 3DS has 12 attribute loaders, the equivalent of vertex buffer bindings. Each one
     * interleaves a list of attributes (or padding). Metal wants 4-byte aligned strides and
     * attribute offsets, so loaders with unaligned attributes are repacked on upload.
     **/
    for (const auto& loader : vertex_attributes.attribute_loaders) {
        if (loader.component_count == 0 || loader.byte_count == 0) {
            continue;
        }
        if (layout.binding_count + 1 >= MAX_VERTEX_BINDINGS) {
            LOG_ERROR(Render, "Too many vertex attribute loaders");
            break;
        }

        struct Attribute {
            u32 input_reg;
            Pica::PipelineRegs::VertexAttributeFormat format;
            u32 size;
            u32 src_offset;
            u32 bytes;
        };
        std::array<Attribute, 12> attributes{};
        u32 num_attributes = 0;
        bool aligned = true;
        u32 offset = 0;
        for (u32 comp = 0; comp < loader.component_count && comp < 12; comp++) {
            const u32 attribute_index = loader.GetComponent(comp);
            if (attribute_index >= 12) {
                // Attribute ids 12 to 15 signify 4, 8, 12 and 16-byte paddings respectively.
                offset = Common::AlignUp(offset, 4);
                offset += (attribute_index - 11) * 4;
                continue;
            }
            const u32 size = vertex_attributes.GetNumElements(attribute_index);
            if (size == 0) {
                continue;
            }
            offset =
                Common::AlignUp(offset, vertex_attributes.GetElementSizeInBytes(attribute_index));
            const u32 bytes = vertex_attributes.GetStride(attribute_index);
            attributes[num_attributes++] = Attribute{
                .input_reg = regs.vs.GetRegisterForAttribute(attribute_index),
                .format = vertex_attributes.GetFormat(attribute_index),
                .size = size,
                .src_offset = offset,
                .bytes = bytes,
            };
            aligned &= offset % 4 == 0 && offset + bytes <= loader.byte_count;
            offset += bytes;
        }

        LoaderUpload upload{};
        upload.src_addr =
            base_address + loader.data_offset + vertex_info.vs_input_index_min * loader.byte_count;
        upload.src_stride = loader.byte_count;
        upload.num_attributes = num_attributes;
        upload.repack = !aligned;
        u32 dst_offset = 0;
        for (u32 i = 0; i < num_attributes; ++i) {
            const Attribute& attr = attributes[i];
            if (upload.repack) {
                dst_offset = Common::AlignUp(dst_offset, 4);
            } else {
                dst_offset = attr.src_offset;
            }
            upload.src_offsets[i] = static_cast<u8>(attr.src_offset);
            upload.dst_offsets[i] = static_cast<u8>(dst_offset);
            upload.sizes[i] = static_cast<u8>(attr.bytes);

            if (attr.input_reg < enable_attributes.size()) {
                VertexAttribute& attribute = layout.attributes[attr.input_reg];
                attribute.binding.Assign(layout.binding_count);
                attribute.location.Assign(attr.input_reg);
                attribute.offset.Assign(dst_offset);
                attribute.type.Assign(attr.format);
                attribute.size.Assign(attr.size);
                enable_attributes[attr.input_reg] = true;
            }
            dst_offset += attr.bytes;
        }
        upload.dst_stride = upload.repack ? Common::AlignUp(std::max(dst_offset, 1u), 4)
                                          : Common::AlignUp(static_cast<u32>(loader.byte_count), 4);
        loader_uploads.push_back(upload);

        // The vertex data may have been written by the GPU.
        res_cache.FlushRegion(upload.src_addr, loader.byte_count * vertex_num);

        VertexBinding& binding = layout.bindings[layout.binding_count];
        binding.binding.Assign(layout.binding_count);
        binding.fixed.Assign(0);
        binding.byte_count.Assign(upload.dst_stride);
        ++layout.binding_count;
    }

    // The last binding holds the default attribute (offset 0) and the fixed attributes.
    static constexpr Common::Vec4f default_attrib{0.f, 0.f, 0.f, 1.f};
    fixed_attributes[0] = default_attrib;
    u32 fixed_count = 1;
    for (u32 i = 0; i < 16; i++) {
        if (!vertex_attributes.IsDefaultAttribute(i)) {
            continue;
        }
        const u32 reg = regs.vs.GetRegisterForAttribute(i);
        if (reg >= enable_attributes.size() || enable_attributes[reg]) {
            continue;
        }
        const auto& attr = pica.input_default_attributes[i];
        fixed_attributes[fixed_count] = {attr.x.ToFloat32(), attr.y.ToFloat32(),
                                         attr.z.ToFloat32(), attr.w.ToFloat32()};
        VertexAttribute& attribute = layout.attributes[reg];
        attribute.binding.Assign(layout.binding_count);
        attribute.location.Assign(reg);
        attribute.offset.Assign(fixed_count * sizeof(Common::Vec4f));
        attribute.type.Assign(Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
        attribute.size.Assign(4);
        enable_attributes[reg] = true;
        ++fixed_count;
    }
    // Unused attributes read the default attribute, in case the shader uses them anyway.
    for (u32 i = 0; i < 16; i++) {
        if (enable_attributes[i]) {
            continue;
        }
        VertexAttribute& attribute = layout.attributes[i];
        attribute.binding.Assign(layout.binding_count);
        attribute.location.Assign(i);
        attribute.offset.Assign(0);
        attribute.type.Assign(Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
        attribute.size.Assign(4);
    }
    fixed_attribute_bytes = fixed_count * sizeof(Common::Vec4f);

    VertexBinding& binding = layout.bindings[layout.binding_count];
    binding.binding.Assign(layout.binding_count);
    binding.fixed.Assign(1);
    binding.byte_count.Assign(fixed_attribute_bytes);
    ++layout.binding_count;
}

u32 RasterizerMetal::UploadVertexData(bool is_indexed, u32& index_offset) {
    const u32 vertex_num = vertex_info.vs_input_index_max - vertex_info.vs_input_index_min + 1;

    // Layout of the single mapping: vertex arrays, fixed attributes, indices, each sub-range
    // aligned to VERTEX_DATA_ALIGNMENT (relative to the mapping, which is aligned as well).
    u32 arrays_size = 0;
    for (const LoaderUpload& upload : loader_uploads) {
        arrays_size += Common::AlignUp<u32>(upload.dst_stride * vertex_num, VERTEX_DATA_ALIGNMENT);
    }
    const u32 fixed_offset = arrays_size;
    const u32 indices_offset =
        Common::AlignUp<u32>(fixed_offset + fixed_attribute_bytes, VERTEX_DATA_ALIGNMENT);
    const u32 index_count = IndexCount(is_indexed);
    const u32 total_size = indices_offset + index_count * static_cast<u32>(sizeof(u32));

    auto [ptr, offset, _] = stream_buffer.Map(total_size, VERTEX_DATA_ALIGNMENT);
    WriteVertexArrays(ptr, offset, vertex_num);
    std::memcpy(ptr + fixed_offset, fixed_attributes.data(), fixed_attribute_bytes);
    binding_offsets[loader_uploads.size()] = offset + fixed_offset;
    if (index_count > 0) {
        WriteIndices(is_indexed, reinterpret_cast<u32*>(ptr + indices_offset));
        index_offset = offset + indices_offset;
    }
    stream_buffer.Commit(total_size);
    return index_count;
}

void RasterizerMetal::WriteVertexArrays(u8* dst, u32 dst_offset, u32 vertex_num) {
    u32 buffer_offset = 0;
    for (std::size_t binding = 0; binding < loader_uploads.size(); ++binding) {
        const LoaderUpload& upload = loader_uploads[binding];
        u8* dst_ptr = dst + buffer_offset;
        const u32 data_size = upload.src_stride * vertex_num;

        const MemoryRef src_ref = memory.GetPhysicalRef(upload.src_addr);
        const u8* src_ptr = src_ref.GetPtr();
        u32 available = src_ptr ? static_cast<u32>(std::min<u64>(src_ref.GetSize(), data_size)) : 0;
        if (available < data_size) {
            LOG_ERROR(Render,
                      "Vertex buffer size {} exceeds available space {} at address {:#010X}",
                      data_size, available, upload.src_addr);
            std::memset(dst_ptr, 0, upload.dst_stride * vertex_num);
        }
        const u32 available_vertices = available / upload.src_stride;

        if (!upload.repack && upload.dst_stride == upload.src_stride) {
            std::memcpy(dst_ptr, src_ptr, available_vertices * upload.src_stride);
        } else if (!upload.repack) {
            for (u32 vertex = 0; vertex < available_vertices; vertex++) {
                std::memcpy(dst_ptr + vertex * upload.dst_stride,
                            src_ptr + vertex * upload.src_stride, upload.src_stride);
            }
        } else {
            for (u32 vertex = 0; vertex < available_vertices; vertex++) {
                const u8* src_vertex = src_ptr + vertex * upload.src_stride;
                u8* dst_vertex = dst_ptr + vertex * upload.dst_stride;
                for (u32 i = 0; i < upload.num_attributes; ++i) {
                    const u32 size = std::min<u32>(
                        upload.sizes[i], upload.src_stride - std::min<u32>(upload.src_offsets[i],
                                                                           upload.src_stride));
                    std::memcpy(dst_vertex + upload.dst_offsets[i],
                                src_vertex + upload.src_offsets[i], size);
                }
            }
        }

        binding_offsets[binding] = dst_offset + buffer_offset;
        buffer_offset +=
            Common::AlignUp<u32>(upload.dst_stride * vertex_num, VERTEX_DATA_ALIGNMENT);
    }
}

u32 RasterizerMetal::IndexCount(bool is_indexed) const {
    const bool is_fan = regs.pipeline.triangle_topology == TriangleTopology::Fan;
    if (!is_indexed && !is_fan) {
        return 0;
    }
    const u32 count = regs.pipeline.num_vertices;
    return is_fan ? (count >= 3 ? (count - 2) * 3 : 0) : count;
}

void RasterizerMetal::WriteIndices(bool is_indexed, u32* indices) {
    const bool is_fan = regs.pipeline.triangle_topology == TriangleTopology::Fan;
    const u32 count = regs.pipeline.num_vertices;
    const u32 base = vertex_info.vs_input_index_min;
    const bool index_u16 = regs.pipeline.index_array.format != 0;
    const u8* index_data =
        is_indexed
            ? memory.GetPhysicalPointer(regs.pipeline.vertex_attributes.GetPhysicalBaseAddress() +
                                        regs.pipeline.index_array.offset)
            : nullptr;
    // Indices are rebased to the uploaded vertex range and widened to u32 (Metal has no u8
    // indices, and u32 keeps 0xFFFF from acting as a strip restart index).
    const auto fetch = [&](u32 i) -> u32 {
        if (!is_indexed) {
            return i;
        }
        u32 index;
        if (index_u16) {
            u16 value;
            std::memcpy(&value, index_data + i * 2, sizeof(value));
            index = value;
        } else {
            index = index_data[i];
        }
        return index - base;
    };

    if (is_fan) {
        // Fan (v0, v1, v2), (v0, v2, v3), ... as a list, same winding as the PICA assembler.
        const u32 first = fetch(0);
        for (u32 i = 0; i + 2 < count; ++i) {
            indices[i * 3 + 0] = first;
            indices[i * 3 + 1] = fetch(i + 1);
            indices[i * 3 + 2] = fetch(i + 2);
        }
    } else {
        for (u32 i = 0; i < count; ++i) {
            indices[i] = fetch(i);
        }
    }
}

void RasterizerMetal::MakeSoftwareVertexLayout() {
    // Matches HardwareVertex and the ATTRIBUTE_* locations of the trivial vertex shader.
    constexpr std::array<u32, 8> sizes = {4, 4, 2, 2, 2, 1, 4, 3};
    static_assert(sizeof(HardwareVertex) % 4 == 0);

    software_layout = VertexLayout{};
    software_layout.binding_count = 1;
    software_layout.attribute_count = 8;

    VertexBinding& binding = software_layout.bindings[0];
    binding.binding.Assign(0);
    binding.fixed.Assign(0);
    binding.byte_count.Assign(sizeof(HardwareVertex));

    u32 offset = 0;
    for (u32 i = 0; i < sizes.size(); i++) {
        VertexAttribute& attribute = software_layout.attributes[i];
        attribute.binding.Assign(0);
        attribute.location.Assign(i);
        attribute.offset.Assign(offset);
        attribute.type.Assign(Pica::PipelineRegs::VertexAttributeFormat::FLOAT);
        attribute.size.Assign(sizes[i]);
        offset += sizes[i] * sizeof(float);
    }
}

// ---------------------------------------------------------------------------------------------
// Feature hooks: textures (Agent E), shadow / LUTs (Agent F)
// ---------------------------------------------------------------------------------------------

namespace {

/// Metal samples the packed 5/6-bit host formats as c / (2^n - 1) while the PICA expands them by
/// bit replication: tells the shader to do the latter. Only for point sampling, filtered texels
/// cannot be mapped back (they stay within one LSB).
Pica::Shader::UserConfig::TexelExpansion GetTexelExpansion(
    const MTL::Texture* texture, const Pica::TexturingRegs::TextureConfig& config) {
    using Expansion = Pica::Shader::UserConfig::TexelExpansion;
    using TextureFilter = Pica::TexturingRegs::TextureConfig::TextureFilter;
    // Same override as RasterizerCache::GetSampler.
    const auto sampling = Settings::values.texture_sampling.GetValue();
    const bool point_sampled =
        sampling == Settings::TextureSampling::NearestNeighbor ||
        (sampling != Settings::TextureSampling::Linear &&
         config.mag_filter == TextureFilter::Nearest &&
         config.min_filter == TextureFilter::Nearest &&
         (config.mip_filter == TextureFilter::Nearest || config.lod.max_level == 0));
    if (!point_sampled) {
        return Expansion::None;
    }
    switch (texture->pixelFormat()) {
    case MTL::PixelFormatB5G6R5Unorm:
        return Expansion::RGB565;
    case MTL::PixelFormatA1BGR5Unorm:
        return Expansion::RGB5A1;
    default:
        return Expansion::None;
    }
}

} // Anonymous namespace

void RasterizerMetal::SyncTextureUnits(const Framebuffer& framebuffer) {
    using TextureType = Pica::TexturingRegs::TextureConfig::TextureType;
    // Rebuilt by the binding helpers (texel expansion, custom normal map).
    user_config = {};

    // Null when there is no color attachment (or it is the shadow buffer).
    const MTL::Texture* color_attachment = regs.framebuffer.IsShadowRendering()
                                               ? nullptr
                                               : framebuffer.Attachment(SurfaceType::Color);

    const auto pica_textures = regs.texturing.GetTextures();
    for (u32 texture_index = 0; texture_index < pica_textures.size(); ++texture_index) {
        const auto& texture = pica_textures[texture_index];
        // Only unit 0 has a type: it decides which texture type the shader declares, even when
        // the unit is disabled.
        const TextureType type =
            texture_index == 0 ? texture.config.type.Value() : TextureType::Texture2D;

        switch (type) {
        case TextureType::Shadow2D:
        case TextureType::ShadowCube:
            SyncShadowTextureUnit0();
            break;
        case TextureType::TextureCube:
            BindTextureCube(texture);
            break;
        default:
            // Disabled units keep the null texture.
            if (texture.enabled && type != TextureType::Disabled) {
                BindTextureUnit(texture, texture_index, color_attachment);
            }
            break;
        }
    }

    // tex_color is only declared by the blend fallback of hosts without framebuffer fetch; the
    // Metal shaders read the color attachment directly, so no copy of it is ever needed.
}

void RasterizerMetal::BindTextureUnit(const Pica::TexturingRegs::FullTextureConfig& texture,
                                      u32 unit, const MTL::Texture* color_attachment) {
    static constexpr std::array<u32, 3> slots{ShaderBinding::Tex0, ShaderBinding::Tex1,
                                              ShaderBinding::Tex2};
    const u32 slot = slots[unit];

    // The surface reference is only valid until the next rasterizer cache surface lookup.
    Surface& surface = res_cache.GetTextureSurface(texture);
    MTL::SamplerState* sampler = res_cache.GetSampler(texture.config).Handle();
    if (!surface.Texture()) {
        return;
    }

    // Feedback loop: Metal cannot sample a render target of the current pass, sample a copy.
    fragment_resources.textures[slot] =
        surface.Texture() == color_attachment ? surface.CopyTexture() : surface.Texture();
    fragment_resources.samplers[slot] = sampler;
    user_config.SetTexelExpansion(unit, GetTexelExpansion(surface.Texture(), texture.config));

    if (surface.IsCustom() && surface.HasNormalMap()) {
        if (regs.lighting.disable) {
            LOG_WARNING(Render, "Custom normal map used but scene has no light enabled");
        }
        fragment_resources.textures[ShaderBinding::TexNormal] = surface.Texture(Type::Custom);
        fragment_resources.samplers[ShaderBinding::TexNormal] = sampler;
        user_config.use_custom_normal.Assign(1);
    }
}

void RasterizerMetal::BindTextureCube(const Pica::TexturingRegs::FullTextureConfig& texture) {
    using CubeFace = Pica::TexturingRegs::CubeFace;
    if (!texture.enabled) {
        fragment_resources.textures[ShaderBinding::Tex0] =
            res_cache.GetSurface(VideoCore::NULL_SURFACE_CUBE_ID).Texture();
        return;
    }

    const VideoCore::TextureCubeConfig config = {
        .px = regs.texturing.GetCubePhysicalAddress(CubeFace::PositiveX),
        .nx = regs.texturing.GetCubePhysicalAddress(CubeFace::NegativeX),
        .py = regs.texturing.GetCubePhysicalAddress(CubeFace::PositiveY),
        .ny = regs.texturing.GetCubePhysicalAddress(CubeFace::NegativeY),
        .pz = regs.texturing.GetCubePhysicalAddress(CubeFace::PositiveZ),
        .nz = regs.texturing.GetCubePhysicalAddress(CubeFace::NegativeZ),
        .width = texture.config.width,
        .levels = texture.config.lod.max_level + 1,
        .format = texture.format,
    };

    // The cube is a surface of its own (the faces are copied into it), so it cannot form a
    // feedback loop with the framebuffer.
    Surface& surface = res_cache.GetTextureCube(config);
    if (!surface.Texture()) {
        return;
    }
    fragment_resources.textures[ShaderBinding::Tex0] = surface.Texture();
    fragment_resources.samplers[ShaderBinding::Tex0] =
        res_cache.GetSampler(texture.config).Handle();
    user_config.SetTexelExpansion(0, GetTexelExpansion(surface.Texture(), texture.config));
}

void RasterizerMetal::SyncShadowTextureUnit0() {
    using TextureType = Pica::TexturingRegs::TextureConfig::TextureType;
    using CubeFace = Pica::TexturingRegs::CubeFace;

    const auto texture = regs.texturing.GetTextures()[0];
    const bool is_cube = texture.config.type.Value() == TextureType::ShadowCube;

    // The fragment shader declares tex0 as usampler2D (ShadowCube: six of them) and only does
    // texel fetches, so the samplers stay the null sampler.
    const u32 num_faces = is_cube ? 6 : 1;
    for (u32 face = 0; face < num_faces; ++face) {
        fragment_resources.textures[ShaderBinding::Tex0 + face] = dummy_uint_texture.get();
    }
    if (!texture.enabled) {
        return;
    }

    // Binds the r32uint view of a surface. The view stays valid for the draw even if later
    // lookups reallocate the surface slots, as it is a separate Metal object.
    const auto bind = [this](u32 index, Surface& surface) {
        surface.flags |= VideoCore::SurfaceFlagBits::ShadowSource;
        if (MTL::Texture* view = surface.StorageView()) {
            fragment_resources.textures[ShaderBinding::Tex0 + index] = view;
        } else {
            LOG_ERROR(Render, "Shadow texture has no r32uint view");
        }
    };

    if (!is_cube) {
        bind(0, res_cache.GetTextureSurface(texture));
        return;
    }

    auto info = Pica::Texture::TextureInfo::FromPicaRegister(texture.config, texture.format);
    constexpr std::array faces = {
        CubeFace::PositiveX, CubeFace::NegativeX, CubeFace::PositiveY,
        CubeFace::NegativeY, CubeFace::PositiveZ, CubeFace::NegativeZ,
    };
    for (const CubeFace face : faces) {
        info.physical_address = regs.texturing.GetCubePhysicalAddress(face);
        const VideoCore::SurfaceId surface_id = res_cache.GetTextureSurface(info);
        bind(static_cast<u32>(face), res_cache.GetSurface(surface_id));
    }
}

void RasterizerMetal::SyncUtilityTextures(const Framebuffer& framebuffer) {
    // Shadow reading goes through the texture units (see SyncShadowTextureUnit0): the generated
    // shaders only declare shadow_buffer for shadow rendering, where it is the r32uint view of
    // the color buffer (framebuffer attachment 0).
    if (!regs.framebuffer.IsShadowRendering()) {
        return;
    }
    // Without raster order groups the shader would use emulated atomics on a linear texture,
    // which is not implemented (every Apple GPU has raster order groups).
    if (!instance.SupportsRasterOrderGroups()) {
        LOG_ERROR(Render, "Shadow rendering requires raster order groups");
    }
    if (MTL::Texture* view = framebuffer.Attachment(SurfaceType::Color)) {
        fragment_resources.textures[ShaderBinding::ShadowBuffer] = view;
    }
}

void RasterizerMetal::SyncLightingLuts() {
    const bool uses_lighting = !regs.lighting.disable;
    const bool uses_fog = regs.texturing.fog_mode == Pica::TexturingRegs::FogMode::Fog;
    if (!uses_lighting && !uses_fog) {
        // The dirty bits are kept: the first draw that needs the tables uploads them.
        return;
    }
    // A committed stream buffer range is only guaranteed to stay intact for the tick it was
    // committed in, so everything is uploaded again in a new tick.
    if (lf_lut_tick == scheduler.CurrentTick() && !pica.lighting.lut_dirty && !pica.fog.lut_dirty) {
        return;
    }

    constexpr u32 max_size = sizeof(Common::Vec2f) * 256 * Pica::LightingRegs::NumLightingSampler +
                             sizeof(Common::Vec2f) * 128; // fog
    auto [buffer, offset, invalidate] = texture_lf_buffer.Map(max_size, sizeof(Common::Vec4f));

    // Map() may have submitted the command buffer, so the tick is checked after it.
    if (invalidate || lf_lut_tick != scheduler.CurrentTick()) {
        pica.lighting.lut_dirty = pica.lighting.LutAllDirty;
        pica.fog.lut_dirty = true;
    }

    u32 bytes_used = 0;
    const auto upload = [&, buffer = buffer, offset = offset](const auto& lut) {
        auto* data = reinterpret_cast<Common::Vec2f*>(buffer + bytes_used);
        for (std::size_t i = 0; i < lut.size(); i++) {
            data[i] = {lut[i].ToFloat(), lut[i].DiffToFloat()};
        }
        const int lut_offset = static_cast<int>((offset + bytes_used) / sizeof(Common::Vec2f));
        bytes_used += static_cast<u32>(lut.size() * sizeof(Common::Vec2f));
        fs_data_dirty = true;
        return lut_offset;
    };

    while (pica.lighting.lut_dirty) {
        const u32 index = std::countr_zero(pica.lighting.lut_dirty);
        pica.lighting.lut_dirty &= ~(1u << index);
        fs_data.lighting_lut_offset[index / 4][index % 4] = upload(pica.lighting.luts[index]);
    }
    if (pica.fog.lut_dirty) {
        fs_data.fog_lut_offset = upload(pica.fog.lut);
        pica.fog.lut_dirty = false;
    }

    texture_lf_buffer.Commit(bytes_used);
    lf_lut_tick = scheduler.CurrentTick();
}

void RasterizerMetal::SyncProcTexLuts() {
    if (!regs.texturing.main_config.texture3_enable) {
        return;
    }
    auto& proctex = pica.proctex;
    // See SyncLightingLuts about ticks.
    if (proctex_lut_tick == scheduler.CurrentTick() && !proctex.table_dirty) {
        return;
    }

    constexpr u32 max_size = sizeof(Common::Vec2f) * 128 * 3 + // noise, color map, alpha map
                             sizeof(Common::Vec4f) * 256 +     // color
                             sizeof(Common::Vec4f) * 256;      // color difference
    auto [buffer, offset, invalidate] = texture_buffer.Map(max_size, sizeof(Common::Vec4f));

    if (invalidate || proctex_lut_tick != scheduler.CurrentTick()) {
        proctex.table_dirty = proctex.TableAllDirty;
    }

    u32 bytes_used = 0;
    // Noise, color map and alpha map tables (RG32Float texels).
    const auto upload_values = [&, buffer = buffer, offset = offset](const auto& lut,
                                                                     int& lut_offset) {
        auto* data = reinterpret_cast<Common::Vec2f*>(buffer + bytes_used);
        for (std::size_t i = 0; i < lut.size(); i++) {
            data[i] = {lut[i].ToFloat(), lut[i].DiffToFloat()};
        }
        lut_offset = static_cast<int>((offset + bytes_used) / sizeof(Common::Vec2f));
        bytes_used += static_cast<u32>(lut.size() * sizeof(Common::Vec2f));
        fs_data_dirty = true;
    };
    // Color and color difference tables (RGBA32Float texels).
    const auto upload_colors = [&, buffer = buffer, offset = offset](const auto& lut,
                                                                     int& lut_offset) {
        bytes_used = Common::AlignUp<u32>(bytes_used, sizeof(Common::Vec4f));
        auto* data = reinterpret_cast<Common::Vec4f*>(buffer + bytes_used);
        for (std::size_t i = 0; i < lut.size(); i++) {
            data[i] = lut[i].ToVector() / 255.0f;
        }
        lut_offset = static_cast<int>((offset + bytes_used) / sizeof(Common::Vec4f));
        bytes_used += static_cast<u32>(lut.size() * sizeof(Common::Vec4f));
        fs_data_dirty = true;
    };

    if (proctex.noise_lut_dirty) {
        upload_values(proctex.noise_table, fs_data.proctex_noise_lut_offset);
    }
    if (proctex.color_map_dirty) {
        upload_values(proctex.color_map_table, fs_data.proctex_color_map_offset);
    }
    if (proctex.alpha_map_dirty) {
        upload_values(proctex.alpha_map_table, fs_data.proctex_alpha_map_offset);
    }
    if (proctex.color_lut_dirty) {
        upload_colors(proctex.color_table, fs_data.proctex_lut_offset);
    }
    if (proctex.color_diff_lut_dirty) {
        upload_colors(proctex.color_diff_table, fs_data.proctex_diff_lut_offset);
    }
    proctex.table_dirty = 0;

    texture_buffer.Commit(bytes_used);
    proctex_lut_tick = scheduler.CurrentTick();

    // Mapping this buffer may have submitted the command buffer after the lighting tables were
    // committed: upload those again in the tick of the draw.
    if (lf_lut_tick != proctex_lut_tick) {
        SyncLightingLuts();
    }
}

// ---------------------------------------------------------------------------------------------
// Rasterizer cache forwarding
// ---------------------------------------------------------------------------------------------

void RasterizerMetal::FlushAll() {
    res_cache.FlushAll();
}

void RasterizerMetal::FlushRegion(PAddr addr, u32 size) {
    res_cache.FlushRegion(addr, size);
}

void RasterizerMetal::InvalidateRegion(PAddr addr, u32 size) {
    res_cache.InvalidateRegion(addr, size);
}

void RasterizerMetal::FlushAndInvalidateRegion(PAddr addr, u32 size) {
    res_cache.FlushRegion(addr, size);
    res_cache.InvalidateRegion(addr, size);
}

void RasterizerMetal::ClearAll(bool flush) {
    res_cache.ClearAll(flush);
}

bool RasterizerMetal::AccelerateDisplayTransfer(const Pica::DisplayTransferConfig& config) {
    return res_cache.AccelerateDisplayTransfer(config);
}

bool RasterizerMetal::AccelerateTextureCopy(const Pica::DisplayTransferConfig& config) {
    return res_cache.AccelerateTextureCopy(config);
}

bool RasterizerMetal::AccelerateFill(const Pica::MemoryFillConfig& config) {
    return res_cache.AccelerateFill(config);
}

} // namespace Metal
