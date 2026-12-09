// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include "common/bit_field.h"
#include "common/common_types.h"
#include "common/hash.h"
#include "common/thread_worker.h"
#include "video_core/pica/regs_framebuffer.h"
#include "video_core/pica/regs_pipeline.h"
#include "video_core/pica/regs_rasterizer.h"
#include "video_core/renderer_metal/mtl_common.h"
#include "video_core/renderer_metal/mtl_shader_util.h"
#include "video_core/shader/generator/profile.h"
#include "video_core/shader/generator/shader_gen.h"

namespace Pica {
struct RegsInternal;
struct ShaderSetup;
} // namespace Pica

namespace Pica::Shader {
struct FSConfig;
union UserConfig;
} // namespace Pica::Shader

namespace Metal {

class Instance;
class Scheduler;

/*
 * How a draw uses the pipeline cache (Agent D)
 * --------------------------------------------
 *  1. Vertex input: fill a VertexLayout exactly like RasterizerVulkan::SetupVertexArray /
 *     SetupFixedAttribs (one binding per PICA attribute loader + a last `fixed` binding holding
 *     the default/fixed attributes). Bind each binding's data with
 *     encoder->setVertexBuffer(buf, offset, ShaderBinding::VertexBufferBase + binding).
 *     Metal requires vertex strides to be multiples of 4 (the cache rounds byte_count up, so
 *     the data must be laid out with Common::AlignUp(byte_count, 4) strides, like Vulkan with
 *     GetMinVertexStrideAlignment() == 4) and 4-byte aligned attribute offsets are recommended.
 *     Software VS path: the trivial VS takes Float attributes at ATTRIBUTE_* locations.
 *  2. Shaders (futures, see "Asynchronous creation" below):
 *       const Shader* vs = cache.GetProgrammableVertexShader(regs, setup, layout);
 *       if (!vs) -> fall back to the software VS (AccelerateDrawBatch returns false);
 *       or     vs = cache.GetTrivialVertexShader();
 *       const Shader* fs = cache.GetFragmentShader(regs, user);   // null = cannot draw
 *     The programmable VS uses integer inputs for BYTE/UBYTE/SHORT attributes (Metal has no
 *     "scaled" vertex formats; the generator converts with AttribLoadFlags), so the VertexLayout
 *     passed here must be the one used for the pipeline.
 *  3. Pipeline: fill a PipelineInfo (zeroed by its constructor) with blending (PICA enums, same
 *     fields as Vulkan's BlendingState, color_write_mask in PICA bit order R=1 G=2 B=4 A=8),
 *     the Metal pixel formats of the bound attachments and the vertex layout, then
 *       const Pipeline* pipeline = cache.GetRenderPipeline(*vs, *fs, info); // null = cannot draw
 *     and, in the recorded closure (recording thread):
 *       pipeline->Wait(); if (!pipeline->state) skip the draw (the failure was logged);
 *       encoder->setRenderPipelineState(pipeline->state.get());
 *     Use PipelineCache::QueryBlendEmulation to fill rgb/alpha_blend_emulation (min/max with
 *     non-trivial factors is done in the fragment shader, the pipeline then blends One/Zero).
 *     Logic op: Metal has none. When blending is disabled the fragment shader emulates
 *     Clear/Set/Copy and NoOp is mapped to a zero write mask (GetFinalColorWriteMask). The other
 *     ops are the hook for programmable blending (framebuffer fetch, [[color(0)]] input): they
 *     will be added to the fragment shader; the pipeline already disables fixed-function blending
 *     in that case, and `logic_op` is part of the pipeline key.
 *  4. Depth/stencil: Metal keeps it in a separate object:
 *       encoder->setDepthStencilState(cache.GetDepthStencilState(ds));
 *     The DepthStencilState key includes the stencil read/write masks (static in Metal).
 *  5. Encoder state that is NOT part of either object, set by the rasterizer per draw:
 *     setCullMode(MakeCullMode(...)), setFrontFacingWinding(MakeWinding(...)), setViewport,
 *     setScissorRect, setStencilReferenceValue, setBlendColor, setDepthBias (unused by PICA),
 *     resources at the ShaderBinding indices (mtl_shader_util.h).
 *  6. Topology: Metal has no triangle fans: convert fans to lists (or indexed lists) before
 *     drawing. Pipelines are created for the triangle topology class.
 *
 * Returned raw pointers (Shader*, Pipeline*, MTL::DepthStencilState*) stay valid for the lifetime
 * of the PipelineCache. All lookups are thread-safe (internal mutexes, no global state).
 *
 * Asynchronous creation (like the Vulkan pipeline cache)
 * -----------------------------------------------------
 * Shaders and render pipelines are futures: lookups return them immediately and newLibrary /
 * newRenderPipelineState run on two worker pools (shader and pipeline workers, each
 * max(hardware_concurrency, 2) / 2 threads, as in Vulkan). The draw waits for its pipeline on the
 * scheduler's recording thread, so the emulation thread never waits for a compilation and the
 * shaders of a frame compile concurrently. Generated source:
 *  - vertex shaders: the PICA program is decompiled to MSL on the calling thread (cheap, and its
 *    success decides between the hardware and the software vertex shader path; the source hash
 *    also identifies programs shared by several configurations);
 *  - fragment shaders: generated in the compilation job (like Vulkan's shader workers).
 * A Metal compilation failure is only known once the job ran: it is logged and the draws that
 * use the shader are skipped (later lookups of a known failure return null as before).
 * AZAHAR_MTL_TEST_COMPILE_DELAY_MS (read at construction) adds that many milliseconds to every
 * shader compilation job (stand-in for a cold macOS shader cache in tests).
 * AZAHAR_MTL_EXP_SYNC_RECORD=1 (read at construction) compiles synchronously in the lookups.
 */

constexpr u32 MAX_VERTEX_ATTRIBUTES = 16;
constexpr u32 MAX_VERTEX_BINDINGS = 13;
static_assert(MAX_VERTEX_BINDINGS <= ShaderBinding::MaxVertexBuffers);

union VertexBinding {
    u16 value;
    BitField<0, 4, u16> binding;
    BitField<4, 1, u16> fixed; ///< Constant step function (same data for every vertex)
    BitField<5, 11, u16> byte_count;
};
static_assert(std::is_trivial_v<VertexBinding>);

union VertexAttribute {
    u32 value;
    BitField<0, 4, u32> binding;
    BitField<4, 4, u32> location;
    BitField<8, 3, Pica::PipelineRegs::VertexAttributeFormat> type;
    BitField<11, 3, u32> size; ///< Component count, 1-4
    BitField<14, 11, u32> offset;
};
static_assert(std::is_trivial_v<VertexAttribute>);

struct VertexLayout {
    u8 binding_count;
    u8 attribute_count;
    std::array<VertexBinding, MAX_VERTEX_BINDINGS> bindings;
    std::array<VertexAttribute, MAX_VERTEX_ATTRIBUTES> attributes;
};
static_assert(std::is_trivial_v<VertexLayout>);

struct BlendingState {
    u16 blend_enable;
    u16 color_write_mask; ///< PICA/Vulkan bit order: R=1, G=2, B=4, A=8
    Pica::FramebufferRegs::LogicOp logic_op;
    union {
        u32 value;
        BitField<0, 4, Pica::FramebufferRegs::BlendFactor> src_color_blend_factor;
        BitField<4, 4, Pica::FramebufferRegs::BlendFactor> dst_color_blend_factor;
        BitField<8, 3, Pica::FramebufferRegs::BlendEquation> color_blend_eq;
        BitField<11, 4, Pica::FramebufferRegs::BlendFactor> src_alpha_blend_factor;
        BitField<15, 4, Pica::FramebufferRegs::BlendFactor> dst_alpha_blend_factor;
        BitField<19, 3, Pica::FramebufferRegs::BlendEquation> alpha_blend_eq;
        BitField<22, 1, u32> rgb_blend_emulation;
        BitField<23, 1, u32> alpha_blend_emulation;
    };
};
static_assert(std::is_trivial_v<BlendingState>);

/// Metal pixel formats of the render pass attachments (MTL::PixelFormat values, Invalid = 0 when
/// the attachment is absent). For packed depth-stencil formats set both depth and stencil.
struct AttachmentFormats {
    u32 color;
    u32 depth;
    u32 stencil;
    u32 sample_count; ///< 0 or 1 = single sampled
};
static_assert(std::is_trivial_v<AttachmentFormats>);

/// Static state baked into an MTLRenderPipelineState (besides the two shaders).
struct PipelineState {
    BlendingState blending;
    AttachmentFormats attachments;
    VertexLayout vertex_layout;
};
static_assert(std::is_trivial_v<PipelineState>);

/// Zero-initialized (padding included) so it hashes deterministically. Access fields via .state.
using PipelineInfo = Common::HashableStruct<PipelineState>;

/// Key of an MTLDepthStencilState. Semantics follow Vulkan's DepthStencilState: when
/// depth_test_enable is 0 the depth test is disabled and nothing is written (the rasterizer sets
/// depth_test_enable = test || write, with compare Always when only writing, like Vulkan).
union DepthStencilState {
    u64 value{};
    BitField<0, 1, u64> depth_test_enable;
    BitField<1, 1, u64> depth_write_enable;
    BitField<2, 3, Pica::FramebufferRegs::CompareFunc> depth_compare_op;
    BitField<5, 1, u64> stencil_test_enable;
    BitField<6, 3, Pica::FramebufferRegs::StencilAction> stencil_fail_op;
    BitField<9, 3, Pica::FramebufferRegs::StencilAction> stencil_pass_op;
    BitField<12, 3, Pica::FramebufferRegs::StencilAction> stencil_depth_fail_op;
    BitField<15, 3, Pica::FramebufferRegs::CompareFunc> stencil_compare_op;
    BitField<18, 8, u64> stencil_compare_mask; ///< read mask
    BitField<26, 8, u64> stencil_write_mask;
};
static_assert(sizeof(DepthStencilState) == sizeof(u64));

/// Completion flag of an object created asynchronously. Its other fields may only be read once
/// IsDone() returned true or Wait() returned.
class AsyncHandle {
public:
    [[nodiscard]] bool IsDone() const noexcept {
        return done.load(std::memory_order_acquire);
    }

    void Wait() const {
        if (IsDone()) {
            return;
        }
        std::unique_lock lock{mutex};
        condvar.wait(lock, [this] { return done.load(std::memory_order_acquire); });
    }

    void MarkDone() {
        {
            std::scoped_lock lock{mutex};
            done.store(true, std::memory_order_release);
        }
        condvar.notify_all();
    }

private:
    mutable std::mutex mutex;
    mutable std::condition_variable condvar;
    std::atomic_bool done{false};
};

/// A shader (future). `id` is known immediately; once done, `function` is null when compilation
/// failed (`error` says why). Failed shaders are cached too (so a failing config is not
/// recompiled every draw).
struct Shader : AsyncHandle {
    u64 id{};
    Ref<MTL::Function> function;
    std::string error;

    /// True once the shader is known to have failed.
    [[nodiscard]] bool Failed() const noexcept {
        return IsDone() && !function;
    }
};

/// A render pipeline state (future). Once done, `state` is null when creation failed (logged).
struct Pipeline : AsyncHandle {
    Ref<MTL::RenderPipelineState> state;

    [[nodiscard]] bool Failed() const noexcept {
        return IsDone() && !state;
    }
};

/// Encoder state helpers (cull mode and winding are not part of Metal pipelines).
[[nodiscard]] MTL::CullMode MakeCullMode(Pica::RasterizerRegs::CullMode mode, bool flip_viewport);
[[nodiscard]] MTL::Winding MakeWinding(Pica::RasterizerRegs::CullMode mode);

/// Caches compiled shaders (MTL::Function), render pipeline states and depth-stencil states.
/// Owner: Agent C. Consumed by the rasterizer (Agent D), see the usage notes above.
class PipelineCache {
public:
    explicit PipelineCache(const Instance& instance, Scheduler& scheduler);
    ~PipelineCache();

    PipelineCache(const PipelineCache&) = delete;
    PipelineCache& operator=(const PipelineCache&) = delete;

    [[nodiscard]] const Pica::Shader::Profile& GetProfile() const noexcept {
        return profile;
    }

    /// Toggles accurate multiplication in generated vertex shaders (part of the VS key).
    void SetAccurateMul(bool accurate_mul) noexcept {
        profile.enable_accurate_mul = accurate_mul;
    }

    /// Extra generator options for a programmable VS (integer attribute loads, clip planes).
    [[nodiscard]] Pica::Shader::Generator::ExtraVSConfig CalcExtraConfig(
        const Pica::Shader::Generator::PicaVSConfig& config) const;

    /// Returns the programmable VS for the current PICA program, queueing its compilation on a
    /// miss. `layout` provides the attribute formats (they select the shader input types).
    /// Returns null if the program cannot be translated or is known to have failed to compile
    /// (use the software VS path).
    [[nodiscard]] const Shader* GetProgrammableVertexShader(const Pica::RegsInternal& regs,
                                                            Pica::ShaderSetup& setup,
                                                            const VertexLayout& layout);

    /// Pass-through VS for software-processed vertices (queued at construction). Null if it
    /// failed to compile.
    [[nodiscard]] const Shader* GetTrivialVertexShader() const noexcept;

    /// Returns the fragment shader for the current PICA state, queueing its compilation on a
    /// miss. Null if it is known to have failed to compile.
    [[nodiscard]] const Shader* GetFragmentShader(const Pica::RegsInternal& regs,
                                                  const Pica::Shader::UserConfig& user);
    [[nodiscard]] const Shader* GetFragmentShader(const Pica::Shader::FSConfig& config,
                                                  const Pica::Shader::UserConfig& user);

    /// Returns the render pipeline for a shader pair and static state, queueing its creation on
    /// a miss (it waits for the shaders on a pipeline worker). Null if it is known to have
    /// failed (logged).
    [[nodiscard]] const Pipeline* GetRenderPipeline(const Shader& vs, const Shader& fs,
                                                    const PipelineInfo& info);

    /// Returns (creating on a miss) the depth-stencil state object.
    [[nodiscard]] MTL::DepthStencilState* GetDepthStencilState(DepthStencilState state);

    /// Which blend channels need min/max emulation in the fragment shader (as in Vulkan).
    void QueryBlendEmulation(const Pica::RegsInternal& regs, bool& rgb_emulation,
                             bool& alpha_emulation) const;

    /// Color write mask actually applied (PICA bit order): zero when the emulated logic op is
    /// NoOp, otherwise blending.color_write_mask.
    [[nodiscard]] static u16 GetFinalColorWriteMask(const BlendingState& blending) noexcept;

    /// Number of cached objects (diagnostics / tests).
    [[nodiscard]] std::size_t NumRenderPipelines() const;
    [[nodiscard]] std::size_t NumShaders() const;

private:
    /// Runs a shader compilation job: on a shader worker, or inline in synchronous mode.
    /// `compile` returns the ShaderCompileResult; the job marks `shader` done.
    template <typename Func>
    void QueueShader(Shader* shader, std::string_view what, Func&& compile);

    /// Stores a compilation result into a shader and marks it done.
    void CompleteShader(Shader& shader, ShaderCompileResult&& result, std::string_view what) const;

    /// Sleeps for the test compile delay, if any.
    void CompileDelay() const;

    Ref<MTL::RenderPipelineState> BuildRenderPipeline(const Shader& vs, const Shader& fs,
                                                      const PipelineState& state) const;
    Ref<MTL::DepthStencilState> BuildDepthStencilState(DepthStencilState state) const;

private:
    const Instance& instance;
    Scheduler& scheduler;
    Pica::Shader::Profile profile{};
    u32 compile_delay_ms{};
    bool async_compile{};
    std::atomic_bool shutting_down{false};

    std::unique_ptr<Shader> trivial_vertex_shader;

    mutable std::mutex shader_mutex;
    /// VS config hash -> shader (several configs may share one program).
    std::unordered_map<u64, Shader*> programmable_vertex_map;
    /// GLSL source hash -> shader.
    std::unordered_map<u64, std::unique_ptr<Shader>> programmable_vertex_cache;
    /// FS config hash (FSConfig + UserConfig) -> shader.
    std::unordered_map<u64, std::unique_ptr<Shader>> fragment_shaders;

    mutable std::mutex pipeline_mutex;
    std::unordered_map<u64, std::unique_ptr<Pipeline>> render_pipelines;

    mutable std::mutex depth_stencil_mutex;
    std::unordered_map<u64, Ref<MTL::DepthStencilState>> depth_stencil_states;

    /// Declared last: destroyed (joined) first, while everything the jobs use still exists.
    std::unique_ptr<Common::ThreadWorker> shader_workers;
    std::unique_ptr<Common::ThreadWorker> pipeline_workers;
};

} // namespace Metal
