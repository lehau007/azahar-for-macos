// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// Differential test harness for the Metal renderer.
//
// A scenario is run twice on fresh, identically seeded emulator state: once with the software
// rasterizer (the oracle) and once with the Metal rasterizer. Both must leave their output in
// emulated VRAM in PICA pixel format; the harness compares those bytes.
//
// THIS DIRECTORY IS OWNED BY THE REVIEWER. Implementation agents must not modify it.

#pragma once

#include <functional>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "common/common_types.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/frontend/emu_window.h"
#include "core/memory.h"
#include "video_core/pica/output_vertex.h"
#include "video_core/pica/pica_core.h"
#include "video_core/pica/regs_external.h"
#include "video_core/rasterizer_cache/pixel_format.h"
#include "video_core/rasterizer_cache/surface_params.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/renderer_base.h"

namespace VideoCore {
class CustomTexManager;
}

namespace SwRenderer {
class SwBlitter;
}

namespace Metal {
class Instance;
class Scheduler;
class RasterizerMetal;
} // namespace Metal

namespace MetalTest {

// ---------------------------------------------------------------------------------------------
// Environment
// ---------------------------------------------------------------------------------------------

/// True if this machine has a Metal device. Queried directly from Metal, independent of
/// Metal::Instance, so a stub Instance cannot turn failures into skips.
bool MetalDeviceAvailable();

#define REQUIRE_METAL_DEVICE()                                                                   \
    do {                                                                                         \
        if (!::MetalTest::MetalDeviceAvailable()) {                                              \
            SKIP("No Metal device available");                                                   \
        }                                                                                        \
    } while (0)

/// Sets graphics settings for the duration of a test and restores them afterwards.
class ScopedSettings {
public:
    explicit ScopedSettings(Settings::GraphicsAPI api, u32 resolution_factor = 1);
    ~ScopedSettings();

private:
    Settings::GraphicsAPI saved_api;
    u32 saved_resolution;
    Settings::TextureFilter saved_filter;
    Settings::TextureSampling saved_sampling;
    bool saved_hw_shader;
    bool saved_shader_jit;
    bool saved_disk_cache;
    bool saved_async_shaders;
};

/// EmuWindow without a surface (WindowSystemInfo::render_surface == nullptr).
class HeadlessWindow final : public Frontend::EmuWindow {
public:
    HeadlessWindow();
    ~HeadlessWindow() override;
    void PollEvents() override {}
};

/// RendererBase that only exists to satisfy RasterizerCache's dependency.
class NullRenderer final : public VideoCore::RendererBase {
public:
    NullRenderer(Core::System& system, Frontend::EmuWindow& window);
    VideoCore::RasterizerInterface* Rasterizer() override {
        return nullptr;
    }
    void SwapBuffers() override {}
    void TryPresent(int, bool) override {}
};

/// Emulated memory + PICA core. VRAM is seeded deterministically on construction.
class EmuEnv {
public:
    explicit EmuEnv(u64 vram_seed = 0);
    ~EmuEnv();

    Core::System system;
    Memory::MemorySystem memory;
    Pica::PicaCore pica;

    /// Direct access to emulated physical memory. Writes do NOT notify any rasterizer.
    [[nodiscard]] std::span<u8> Phys(PAddr addr, u32 size);

    /// Fills VRAM with a deterministic pseudo random pattern.
    void SeedVram(u64 seed);
};

// ---------------------------------------------------------------------------------------------
// Backends
// ---------------------------------------------------------------------------------------------

class Backend {
public:
    virtual ~Backend();

    [[nodiscard]] virtual VideoCore::RasterizerInterface& Rasterizer() = 0;
    [[nodiscard]] virtual bool IsMetal() const = 0;

    /// Writes every GPU-side result back to emulated memory and waits for the GPU.
    virtual void Finish() = 0;

    /// Mirrors GPU::MemoryFill / MemoryTransfer: try the accelerated path, otherwise fall back
    /// to the software blitter. Return true if the accelerated path handled the operation.
    bool MemoryFill(const Pica::MemoryFillConfig& config);
    bool DisplayTransfer(const Pica::DisplayTransferConfig& config);
    bool TextureCopy(const Pica::DisplayTransferConfig& config);

    /// Feeds already transformed vertices to the rasterizer (3 per triangle) and draws.
    void DrawTriangles(std::span<const Pica::OutputVertex> vertices);

    /// Metal: loads the surface into the rasterizer cache from memory (as if the GPU had used
    /// it before) and, if gpu_owned, makes it the owner of its memory so that the next flush
    /// downloads it. Software: no-op. Used to make transfer acceleration paths reachable.
    virtual void CacheSurface(const VideoCore::SurfaceParams& params, bool gpu_owned) {}

protected:
    explicit Backend(EmuEnv& env);
    void InitBlitter();

    EmuEnv& env;
    std::unique_ptr<SwRenderer::SwBlitter> blitter;
};

class SoftwareBackend final : public Backend {
public:
    explicit SoftwareBackend(EmuEnv& env);
    ~SoftwareBackend() override;

    VideoCore::RasterizerInterface& Rasterizer() override;
    bool IsMetal() const override {
        return false;
    }
    void Finish() override {}

private:
    std::unique_ptr<VideoCore::RasterizerInterface> rasterizer;
};

class MetalBackend final : public Backend {
public:
    explicit MetalBackend(EmuEnv& env);
    ~MetalBackend() override;

    VideoCore::RasterizerInterface& Rasterizer() override;
    bool IsMetal() const override {
        return true;
    }
    void Finish() override;
    void CacheSurface(const VideoCore::SurfaceParams& params, bool gpu_owned) override;

    Metal::RasterizerMetal& MetalRasterizer() {
        return *rasterizer;
    }
    Metal::Instance& Instance() {
        return *instance;
    }
    Metal::Scheduler& Scheduler() {
        return *scheduler;
    }

private:
    std::unique_ptr<Metal::Instance> instance;
    std::unique_ptr<Metal::Scheduler> scheduler;
    std::unique_ptr<VideoCore::CustomTexManager> custom_tex_manager;
    HeadlessWindow window;
    std::unique_ptr<NullRenderer> renderer;
    std::unique_ptr<Metal::RasterizerMetal> rasterizer;
};

// ---------------------------------------------------------------------------------------------
// PICA register helpers
// ---------------------------------------------------------------------------------------------

/// Encodes a float as a raw float24 register value.
u32 ToF24(float value);

/// Stages register changes on a copy and submits the differing words as a real PICA command
/// list (PicaCore::ProcessCmdList), so dirty tracking and special register handling behave
/// exactly like games. Registers that are data ports or triggers (draw triggers, LUT, uniform
/// and program ports) are rejected by Commit() and must use the dedicated helpers.
class RegWriter {
public:
    explicit RegWriter(EmuEnv& env);

    [[nodiscard]] Pica::RegsInternal& Regs() {
        return staged;
    }

    /// Submits every register that differs between the staged copy and the live registers.
    void Commit();

    void UploadLightingLut(u32 table, std::span<const u32> entries);
    void UploadFogLut(std::span<const u32> entries);
    void UploadProcTexLut(u32 table, std::span<const u32> entries);

    /// Writes one register unconditionally (including triggers) and submits immediately.
    void Raw(u32 id, u32 value);

    /// Uploads a vertex shader program and its operand descriptors (swizzle patterns) through
    /// the vs.program / vs.swizzle_patterns ports.
    void UploadVertexShader(std::span<const u32> program, std::span<const u32> swizzle);

    /// Uploads float32 vertex shader uniforms c[first_index]... through vs.uniform_setup.
    void UploadVertexUniforms(u32 first_index, std::span<const Common::Vec4f> values);

private:
    void Write(u32 id, u32 value);
    void WriteRepeated(u32 id, std::span<const u32> values);
    void Submit();

    Pica::PicaCore& pica;
    Memory::MemorySystem& memory;
    Pica::RegsInternal staged;
    std::vector<u32> commands;
};

struct FramebufferSetup {
    PAddr color_addr = 0x18000000;
    PAddr depth_addr = 0x18100000;
    u32 width = 64;
    u32 height = 64;
    Pica::FramebufferRegs::ColorFormat color_format = Pica::FramebufferRegs::ColorFormat::RGBA8;
    Pica::FramebufferRegs::DepthFormat depth_format = Pica::FramebufferRegs::DepthFormat::D24S8;

    [[nodiscard]] u32 ColorSize() const;
    [[nodiscard]] u32 DepthSize() const;
};

/// Baseline state: framebuffer bound, full viewport, no scissor/cull/depth/stencil/alpha test,
/// blending off with logic op Copy, all write masks on, TEV stage 0 outputs the primary color
/// and stages 1-5 pass the previous result through, depth = -z/w.
void SetupDefaultState(Pica::RegsInternal& regs, const FramebufferSetup& fb);

/// Convenience vertex in normalized device coordinates (x, y in [-1, 1], z in [-1, 0]).
Pica::OutputVertex MakeVertex(float x, float y, float z, Common::Vec4f color,
                              Common::Vec2f tc0 = {0.f, 0.f}, float w = 1.f);

/// Two triangles covering the whole viewport with a single color.
std::vector<Pica::OutputVertex> FullScreenQuad(Common::Vec4f color, float z = -0.5f);

using StateTweak = std::function<void(Pica::RegsInternal&)>;

/// Enables texture unit 0 as a 2D texture (nearest filtering, clamp to edge) and makes TEV
/// stage 0 output it unmodified (color and alpha).
void SetupTexture0(Pica::RegsInternal& regs, PAddr addr, u32 width, u32 height,
                   Pica::TexturingRegs::TextureFormat format);

/// SetupDefaultState + tweak, commit, then draws `vertices` through the backend's
/// AddTriangle/DrawTriangles path (software vertex processing).
void DrawWithDefaultState(EmuEnv& env, Backend& backend, const FramebufferSetup& fb,
                          std::span<const Pica::OutputVertex> vertices,
                          const StateTweak& tweak = {});

/// Two triangles covering the pixel rectangle [x0, x1) x [y0, y1) of a full-framebuffer
/// viewport. Edges lie exactly on pixel boundaries, so coverage is unambiguous. Texture
/// coordinate 0 spans (0, 0) -> (1, 1) across the rectangle.
std::vector<Pica::OutputVertex> PixelRect(const FramebufferSetup& fb, u32 x0, u32 y0, u32 x1,
                                          u32 y1, Common::Vec4f color, float z = -0.5f);

// ---------------------------------------------------------------------------------------------
// Full PICA pipeline draws (vertex arrays + vertex shader + trigger_draw)
// ---------------------------------------------------------------------------------------------

struct VertexShaderBinary {
    std::vector<u32> program;
    std::vector<u32> swizzle;
};

/// Vertex shader that copies input v[i] to output o[i] for i < num_attributes.
VertexShaderBinary PassthroughVertexShader(u32 num_attributes);

/// Vertex shader: o0 = (dp4(v0, c0), dp4(v0, c1), dp4(v0, c2), dp4(v0, c3)), o1 = v1, o2 = v2.
VertexShaderBinary MatrixVertexShader();

using OutputSemantic = Pica::RasterizerRegs::VSOutputAttributes::Semantic;

struct OutputMap {
    OutputSemantic x, y, z, w;
};

/// o0 = position, o1 = color, o2 = texcoord0 (+ texcoord0_w), o3 = texcoord1/texcoord2.
std::vector<OutputMap> DefaultOutputMaps(u32 num_outputs);

struct VertexArrayDraw {
    /// Interleaved float attributes, 4 floats per attribute, num_attributes per vertex.
    std::vector<float> vertices;
    u32 num_attributes = 2;
    /// Empty for non-indexed draws.
    std::vector<u16> indices;
    bool short_indices = true;
    Pica::PipelineRegs::TriangleTopology topology = Pica::PipelineRegs::TriangleTopology::List;
    u32 vertex_offset = 0; ///< first vertex for non-indexed draws
    u32 num_vertices = 0;  ///< 0 = derived from indices or vertices
};

/// Programs vertex input/output state for `shader` and draws `draw` through PicaCore
/// (trigger_draw / trigger_draw_indexed). Fragment state must already be committed.
void DrawVertexArrays(EmuEnv& env, RegWriter& writer, const VertexShaderBinary& shader,
                      const VertexArrayDraw& draw, std::span<const OutputMap> outputs);

/// Appends one vertex (position + color [+ texcoord]) in the VertexArrayDraw float layout.
void PushVertex(VertexArrayDraw& draw, Common::Vec4f position, Common::Vec4f color,
                Common::Vec4f texcoord = {0.f, 0.f, 0.f, 0.f});

// ---------------------------------------------------------------------------------------------
// Images and comparison
// ---------------------------------------------------------------------------------------------

struct Image {
    u32 width{};
    u32 height{};
    std::vector<u8> rgba; ///< width * height * 4, row 0 = PICA row 0

    [[nodiscard]] Common::Vec4<u8> At(u32 x, u32 y) const;
};

/// Decodes a tiled PICA color buffer (RGBA8/RGB8/RGB5A1/RGB565/RGBA4) to RGBA8.
Image DecodeColorBuffer(std::span<const u8> data, u32 width, u32 height,
                        VideoCore::PixelFormat format);

/// Decodes a linear (untiled) buffer in a display transfer format to RGBA8.
Image DecodeLinear(std::span<const u8> data, u32 width, u32 height, Pica::PixelFormat format);

/// Builds SurfaceParams the same way the rasterizer cache does (UpdateParams applied).
VideoCore::SurfaceParams MakeSurfaceParams(PAddr addr, u32 width, u32 height,
                                           VideoCore::PixelFormat format, bool tiled = true,
                                           u32 res_scale = 1);

/// Visualizes a tiled depth buffer: depth in RGB (top 8 bits), stencil in A (D24S8 only).
Image DecodeDepthBuffer(std::span<const u8> data, u32 width, u32 height,
                        VideoCore::PixelFormat format);

struct Tolerance {
    u32 max_channel_delta = 0;         ///< per 8-bit channel (color) or per depth LSB (depth)
    double max_mismatch_fraction = 0.; ///< fraction of pixels allowed to exceed the delta
};

struct CompareResult {
    u32 total_pixels{};
    u32 mismatched_pixels{};
    u32 worst_delta{};
    u32 first_x{};
    u32 first_y{};

    [[nodiscard]] bool Passed(const Tolerance& tolerance) const;
    [[nodiscard]] std::string Describe() const;
};

CompareResult CompareImages(const Image& expected, const Image& actual, u32 max_channel_delta);

/// Depth values compared with tolerance (in LSBs of the format), stencil compared exactly.
CompareResult CompareDepthBuffers(std::span<const u8> expected, std::span<const u8> actual,
                                  u32 width, u32 height, VideoCore::PixelFormat format,
                                  u32 max_depth_delta);

/// Writes expected.png / actual.png / diff.png under
/// $METAL_TEST_ARTIFACTS (default: ./test-artifacts)/<name>/.
void DumpImages(std::string_view name, const Image& expected, const Image& actual);

// ---------------------------------------------------------------------------------------------
// Differential runs
// ---------------------------------------------------------------------------------------------

using Scenario = std::function<void(EmuEnv& env, Backend& backend)>;

struct Region {
    PAddr addr;
    u32 size;
};

struct DualResult {
    std::vector<std::vector<u8>> software; ///< one entry per requested region
    std::vector<std::vector<u8>> metal;
};

/// True when METAL_TEST_ORACLE_ONLY is set: RunBoth then runs the software backend twice
/// instead of software + Metal, and CheckFramebufferScenario always dumps the oracle images.
/// Used to review test scenarios themselves (determinism, sensible reference output).
bool OracleOnly();

/// Runs `scenario` on the software and the Metal backend from identical initial state and
/// returns the requested memory regions after Finish().
DualResult RunBoth(const Scenario& scenario, std::span<const Region> regions, u64 vram_seed = 1,
                   u32 metal_resolution_factor = 1);

/// Runs `scenario` twice on the software backend (harness self-test).
DualResult RunSoftwareTwice(const Scenario& scenario, std::span<const Region> regions,
                            u64 vram_seed = 1);

/// Runs a framebuffer scenario on both backends and checks the color buffer (and the depth
/// buffer when depth_tolerance is set). Dumps PNGs and fails the current test on mismatch.
void CheckFramebufferScenario(std::string_view name, const FramebufferSetup& fb,
                              const Scenario& scenario, const Tolerance& color_tolerance,
                              const Tolerance* depth_tolerance = nullptr, u64 vram_seed = 1);

/// "N of M bytes differ, first at offset X" (or "identical"). Used instead of letting Catch2
/// stringify large buffers, which is slow and can crash.
std::string DescribeByteDiff(std::span<const u8> a, std::span<const u8> b);
std::string DescribeByteDiff(const std::vector<std::vector<u8>>& a,
                             const std::vector<std::vector<u8>>& b);

/// Byte-exact comparison of two buffers (or lists of buffers) with a compact failure message.
#define CHECK_BYTES_EQUAL(a, b)                                                                    \
    do {                                                                                           \
        const auto& bytes_a_ = (a);                                                                \
        const auto& bytes_b_ = (b);                                                                \
        const bool bytes_equal_ = bytes_a_ == bytes_b_;                                            \
        INFO(::MetalTest::DescribeByteDiff(bytes_a_, bytes_b_));                                   \
        CHECK(bytes_equal_);                                                                       \
    } while (false)

/// Maps the PICA framebuffer formats to VideoCore pixel formats.
VideoCore::PixelFormat ToPixelFormat(Pica::FramebufferRegs::ColorFormat format);
VideoCore::PixelFormat ToPixelFormat(Pica::FramebufferRegs::DepthFormat format);

/// Name of the current Catch2 test case (sanitized for use as a directory name).
std::string CurrentTestName();

} // namespace MetalTest
