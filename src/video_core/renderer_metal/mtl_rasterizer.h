// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <unordered_map>
#include <vector>
#include "video_core/rasterizer_accelerated.h"
#include "video_core/renderer_metal/mtl_pipeline_cache.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/renderer_metal/mtl_stream_buffer.h"
#include "video_core/renderer_metal/mtl_texture_runtime.h"
#include "video_core/shader/generator/shader_uniforms.h"

namespace VideoCore {
class CustomTexManager;
class RendererBase;
} // namespace VideoCore

namespace Pica {
struct DisplayTransferConfig;
struct MemoryFillConfig;
struct FramebufferConfig;
} // namespace Pica

namespace Metal {

class Instance;
class Scheduler;

/// Information about a guest framebuffer resolved to a host texture, used by the presenter.
struct ScreenInfo {
    MTL::Texture* texture{}; ///< Non-owning; valid until the next rasterizer call.
    Common::Rectangle<f32> texcoords{0.f, 0.f, 1.f, 1.f};
};

/// Hardware rasterizer. The constructor signature and the RasterizerInterface overrides are
/// the contract used by the tests; everything else is up to the owner.
/// Owner: Agent D (core), Agents E/F (feature sections).
///
/// Draw flow (see Draw()): every step that may touch the rasterizer cache or a stream buffer
/// (both can record work or submit the command buffer) runs first; the draw is recorded last as
/// a closure (Scheduler::Record) that captures ALL its encoder state, waits for its pipeline on
/// the recording thread and binds everything again, so nothing is cached across encoder changes.
class RasterizerMetal : public VideoCore::RasterizerAccelerated {
public:
    explicit RasterizerMetal(Memory::MemorySystem& memory, Pica::PicaCore& pica,
                             VideoCore::CustomTexManager& custom_tex_manager,
                             VideoCore::RendererBase& renderer, const Instance& instance,
                             Scheduler& scheduler);
    ~RasterizerMetal() override;

    void TickFrame();

    void DrawTriangles() override;
    void FlushAll() override;
    void FlushRegion(PAddr addr, u32 size) override;
    void InvalidateRegion(PAddr addr, u32 size) override;
    void FlushAndInvalidateRegion(PAddr addr, u32 size) override;
    void ClearAll(bool flush) override;
    bool AccelerateDisplayTransfer(const Pica::DisplayTransferConfig& config) override;
    bool AccelerateTextureCopy(const Pica::DisplayTransferConfig& config) override;
    bool AccelerateFill(const Pica::MemoryFillConfig& config) override;
    bool AccelerateDrawBatch(bool is_indexed) override;

    /// Resolves a guest framebuffer to a cached host texture for presentation.
    bool AccelerateDisplay(const Pica::FramebufferConfig& config, PAddr framebuffer_addr,
                           u32 pixel_stride, ScreenInfo& screen_info);

    /// Test hook: direct access to the surface cache.
    [[nodiscard]] RasterizerCache& GetResCache() noexcept {
        return res_cache;
    }

    /// Test hook: number of AccelerateDrawBatch calls that returned true (hardware vertex
    /// shader path). Must be maintained by the implementation.
    [[nodiscard]] u64 GetAcceleratedDrawCount() const noexcept {
        return accelerated_draw_count;
    }

    /// Test hooks: the vertex/index stream buffer and the lighting/fog LUT buffer, so that tests
    /// can position the rings and force a wrap in the middle of a draw.
    [[nodiscard]] StreamBuffer& GetStreamBufferForTest() noexcept {
        return stream_buffer;
    }
    [[nodiscard]] StreamBuffer& GetLightingFogLutBufferForTest() noexcept {
        return texture_lf_buffer;
    }

private:
    /// Fragment-stage resources bound for a draw. Filled by the Sync* hooks before the encoder
    /// is acquired, bound by BindFragmentResources(). Every slot the generated fragment shaders
    /// may declare (ShaderBinding) always holds a valid object (dummies when unused).
    struct FragmentResources {
        static constexpr u32 NumTextures = ShaderBinding::LutRGBA + 1;
        std::array<MTL::Texture*, NumTextures> textures{};
        std::array<MTL::SamplerState*, NumTextures> samplers{};
    };

    /// Where the vertex data of one PICA attribute loader comes from and goes to.
    struct LoaderUpload {
        PAddr src_addr;
        u32 src_stride; ///< loader.byte_count
        u32 dst_stride; ///< 4-byte aligned host stride
        u32 num_attributes;
        std::array<u8, 12> src_offsets; ///< attribute offsets inside the PICA vertex
        std::array<u8, 12> dst_offsets; ///< attribute offsets inside the host vertex
        std::array<u8, 12> sizes;       ///< attribute sizes in bytes
        bool repack;                    ///< false: rows can be copied as a whole
    };

    // ---- Core draw path (Agent D) ----

    /// Common draw path of the software (vertex_batch) and the hardware vertex shader path.
    void Draw(bool accelerate, bool is_indexed);

    /// Translates the fixed-function PICA state into the pipeline / depth-stencil keys and the
    /// dynamic encoder state.
    void SyncDrawState();

    /// Builds the vertex layout of the PICA attribute loaders (no memory is written yet).
    void SetupVertexLayout();

    /// Copies the vertex arrays, the fixed attributes and the index buffer of a hardware draw
    /// into the stream buffer with a single mapping, so that a wrap of the ring cannot submit
    /// the tick between them. Returns the number of indices; 0 when the draw needs no index
    /// buffer.
    u32 UploadVertexData(bool is_indexed, u32& index_offset);

    /// Copies the vertex arrays into `dst`, the stream buffer memory at `dst_offset`.
    void WriteVertexArrays(u8* dst, u32 dst_offset, u32 vertex_num);

    /// Number of indices of a hardware draw; 0 when the draw needs no index buffer.
    [[nodiscard]] u32 IndexCount(bool is_indexed) const;

    /// Writes the index buffer of a hardware draw (rebased, u32, fans converted to lists).
    void WriteIndices(bool is_indexed, u32* indices);

    /// Layout of the vertices produced by the software vertex shader (HardwareVertex).
    void MakeSoftwareVertexLayout();

    /// Depth attachment for draws without a depth buffer (the generated fragment shaders always
    /// write depth, which Metal rejects without a depth attachment). One per size, never stored.
    MTL::Texture* GetScratchDepthTexture(u32 width, u32 height);

    /// Everything a recorded draw encodes, captured by value (see Draw()).
    struct DrawCommand {
        RenderPass pass;
        const Pipeline* pipeline{};
        MTL::DepthStencilState* depth_stencil{};
        MTL::Viewport viewport{};
        MTL::ScissorRect scissor{};
        MTL::CullMode cull_mode{MTL::CullModeNone};
        MTL::Winding front_face{MTL::WindingCounterClockwise};
        u32 stencil_reference{};
        std::array<float, 4> blend_color{};
        MTL::Buffer* vertex_buffer{};
        u32 binding_count{};
        std::array<u32, MAX_VERTEX_BINDINGS> binding_offsets{};
        MTL::PrimitiveType primitive{MTL::PrimitiveTypeTriangle};
        u32 index_count{};
        u32 index_offset{};
        u32 vertex_count{};
        std::array<MTL::Texture*, FragmentResources::NumTextures> textures{};
        std::array<MTL::SamplerState*, FragmentResources::NumTextures> samplers{};
        /// References to the textures above that the rasterizer cache may release.
        std::array<Ref<MTL::Texture>, FragmentResources::NumTextures> keep_alive{};
        Pica::Shader::Generator::VSPicaUniformData vs_pica_data{};
        std::array<u8, sizeof(Pica::Shader::Generator::VSUniformData)> vs_bytes{};
        Pica::Shader::Generator::FSUniformData fs_data{};

        /// Recording thread: waits for the pipeline and encodes the draw.
        void Encode(CommandContext& ctx) const;
    };

    /// Copies the encoder state of the draw (uniforms, vertex buffers, fragment resources).
    void FillDrawState(DrawCommand& command, bool accelerate);

    // ---- Feature hooks (fill in, keep small) ----

    /// Agent E: texture units 0-2 (2D, cube, shadow) and custom normal maps, with
    /// feedback-loop handling (texture == color attachment: a copy is sampled). Slots of
    /// disabled units hold dummies matching the texture types the fragment shader declares.
    void SyncTextureUnits(const Framebuffer& framebuffer);

    /// SyncTextureUnits helpers: one 2D unit, and the cube map of unit 0.
    void BindTextureUnit(const Pica::TexturingRegs::FullTextureConfig& texture, u32 unit,
                         const MTL::Texture* color_attachment);
    void BindTextureCube(const Pica::TexturingRegs::FullTextureConfig& texture);

    /// Agent F: Shadow2D / ShadowCube textures on unit 0 (r32uint views of the surfaces).
    /// Called by SyncTextureUnits.
    void SyncShadowTextureUnit0();

    /// Agent F: shadow_buffer, the r32uint view of the color buffer when shadow rendering.
    void SyncUtilityTextures(const Framebuffer& framebuffer);

    /// Agent F: lighting + fog LUTs (texture_buffer_lut_lf) and proctex LUTs
    /// (texture_buffer_lut_rg / _rgba). Update the fs_data offsets.
    void SyncLightingLuts();
    void SyncProcTexLuts();

    /// Agent F: scheduler tick of the last LUT upload into texture_lf_buffer / texture_buffer.
    u64 lf_lut_tick{~u64{0}};
    u64 proctex_lut_tick{~u64{0}};

private:
    const Instance& instance;
    Scheduler& scheduler;
    PipelineCache pipeline_cache;
    TextureRuntime runtime;
    RasterizerCache res_cache;
    u64 accelerated_draw_count{};

    StreamBuffer stream_buffer;      ///< vertices and indices
    StreamBuffer texture_lf_buffer;  ///< lighting + fog LUTs (RG32Float)
    StreamBuffer texture_buffer;     ///< proctex LUTs (RG32Float / RGBA32Float)
    Ref<MTL::Texture> texture_lf_view;
    Ref<MTL::Texture> texture_rg_view;
    Ref<MTL::Texture> texture_rgba_view;
    Ref<MTL::Texture> dummy_uint_texture; ///< r32uint, for usampler2D / shadow image slots
    std::unordered_map<u64, Ref<MTL::Texture>> scratch_depth_textures; ///< key: width << 32 | height

    // Per-draw state (rebuilt every draw).
    PipelineInfo pipeline_info{};
    DepthStencilState depth_stencil{};
    VertexLayout software_layout{};
    const Shader* vertex_shader{};
    FragmentResources fragment_resources{};
    u32 stencil_reference{};
    std::array<float, 4> blend_color{};
    MTL::CullMode cull_mode{MTL::CullModeNone};
    MTL::Winding front_face{MTL::WindingCounterClockwise};

    // Hardware vertex path.
    VertexArrayInfo vertex_info{};
    std::array<bool, 16> enable_attributes{};
    std::array<u32, MAX_VERTEX_BINDINGS> binding_offsets{};
    std::vector<LoaderUpload> loader_uploads;
    std::array<Common::Vec4f, 17> fixed_attributes{}; ///< default attribute + 16 fixed ones
    u32 fixed_attribute_bytes{};

    Pica::Shader::Generator::VSPicaUniformData vs_pica_data{};
};

} // namespace Metal
