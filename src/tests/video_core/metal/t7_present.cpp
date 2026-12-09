// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// T7: RendererMetal presentation, checked through screenshots (Agent G).
//
// The renderer runs headless (no CAMetalLayer). RendererMetal::PresentFrame() latches the LCD
// framebuffers and services the screenshot request; see renderer_metal.h for the contract.
//
// Expected images are computed on the CPU from the physical 3DS LCD layout: a screen is stored
// as 240-pixel rows, one row per screen column, so screen pixel (x, y) (y = 0 at the top) is
// framebuffer pixel (column 239 - y, row x). Layouts map each screen 1:1 or by integer factors
// and presentation uses nearest filtering, so results are exact up to format expansion.

#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <memory>
#include <thread>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>
#include <fmt/format.h>
#include <objc/message.h>
#include <objc/runtime.h>

#include "common/settings.h"
#include "core/core.h"
#include "core/frontend/framebuffer_layout.h"
#include "core/perf_stats.h"
#include "tests/video_core/metal/harness.h"
#include "video_core/custom_textures/custom_tex_manager.h"
#include "video_core/renderer_metal/mtl_common.h"
#include "video_core/renderer_metal/mtl_instance.h"
#include "video_core/renderer_metal/mtl_present.h"
#include "video_core/renderer_metal/renderer_metal.h"

using namespace MetalTest;
using GpuFormat = Pica::PixelFormat;

namespace {

constexpr PAddr TOP_ADDR = 0x18400000;
constexpr PAddr TOP_ADDR_2 = 0x18480000;
constexpr PAddr BOTTOM_ADDR = 0x18500000;
constexpr u32 TOP_HEIGHT = 400;    // framebuffer rows = screen width
constexpr u32 BOTTOM_HEIGHT = 320; //
constexpr u32 SCREEN_ROWS = 240;   // framebuffer row length = screen height

/// Background color with exact 8-bit values (0.2 * 255 = 51 etc.).
constexpr Common::Vec3<u8> BG{51, 102, 153};

class ScopedPresentSettings {
public:
    explicit ScopedPresentSettings(bool swap = false)
        : red{Settings::values.bg_red.GetValue()}, green{Settings::values.bg_green.GetValue()},
          blue{Settings::values.bg_blue.GetValue()},
          filter{Settings::values.filter_mode.GetValue()},
          swap_screen{Settings::values.swap_screen.GetValue()},
          upright{Settings::values.upright_screen.GetValue()},
          layout{Settings::values.layout_option.GetValue()},
          render_3d{Settings::values.render_3d.GetValue()} {
        Settings::values.bg_red = 0.2f;
        Settings::values.bg_green = 0.4f;
        Settings::values.bg_blue = 0.6f;
        Settings::values.filter_mode = false; // nearest
        Settings::values.swap_screen = swap;
        Settings::values.upright_screen = false;
        Settings::values.layout_option = Settings::LayoutOption::Default;
        Settings::values.render_3d = Settings::StereoRenderOption::Off;
    }
    ~ScopedPresentSettings() {
        Settings::values.bg_red = red;
        Settings::values.bg_green = green;
        Settings::values.bg_blue = blue;
        Settings::values.filter_mode = filter;
        Settings::values.swap_screen = swap_screen;
        Settings::values.upright_screen = upright;
        Settings::values.layout_option = layout;
        Settings::values.render_3d = render_3d;
    }

private:
    float red, green, blue;
    bool filter, swap_screen, upright;
    Settings::LayoutOption layout;
    Settings::StereoRenderOption render_3d;
};

void SetLcdFramebuffer(Pica::PicaCore& pica, u32 index, PAddr addr1, PAddr addr2, u32 height,
                       GpuFormat format, u32 active = 0) {
    auto& fb = pica.regs.framebuffer_config[index];
    fb.width.Assign(SCREEN_ROWS);
    fb.height.Assign(height);
    fb.address_left1 = addr1;
    fb.address_left2 = addr2;
    fb.address_right1 = 0;
    fb.address_right2 = 0;
    fb.format = 0;
    fb.color_format.Assign(format);
    fb.active_fb = active;
    fb.stride = SCREEN_ROWS * Pica::BytesPerPixel(format);
}

template <typename Result = id, typename... Args>
Result Send(void* object, const char* selector, Args... args) {
    return reinterpret_cast<Result (*)(void*, SEL, Args...)>(objc_msgSend)(
        object, sel_registerName(selector), args...);
}

/// Window backed by a CAMetalLayer that is not attached to any view (no AppKit window opens).
/// macOS limits presentation to such a layer to the display refresh rate.
class LayerWindow final : public Frontend::EmuWindow {
public:
    LayerWindow(u32 width, u32 height) {
        window_info.type = Frontend::WindowSystemType::MacOS;
        SetLayer(width, height);
    }

    /// Replaces the layer (the caller must then call RendererMetal::NotifySurfaceChanged).
    void SetLayer(u32 width, u32 height) {
        auto new_layer = Metal::Retain(CA::MetalLayer::layer());
        const CGRect bounds{{0, 0}, {static_cast<CGFloat>(width), static_cast<CGFloat>(height)}};
        Send<void>(new_layer.get(), "setBounds:", bounds);
        new_layer->setDrawableSize(bounds.size);
        layers.push_back(new_layer);
        window_info.render_surface = new_layer.get();
        UpdateCurrentFramebufferLayout(width, height);
    }

    void Resize(u32 width, u32 height) {
        UpdateCurrentFramebufferLayout(width, height);
    }

    void PollEvents() override {}

private:
    /// Every layer ever used stays alive until the window is destroyed.
    std::vector<Metal::Ref<CA::MetalLayer>> layers;
};

class ScopedAsyncPresentation {
public:
    explicit ScopedAsyncPresentation(bool enable)
        : saved{Settings::values.async_presentation.GetValue()} {
        Settings::values.async_presentation = enable;
    }
    ~ScopedAsyncPresentation() {
        Settings::values.async_presentation = saved;
    }

private:
    bool saved;
};

/// RendererMetal on top of an EmuEnv: headless by default, or presenting to `custom_window`.
class PresentFixture {
public:
    explicit PresentFixture(u64 seed, u32 resolution_factor = 1, bool swap = false,
                            Frontend::EmuWindow* custom_window = nullptr)
        : settings{Settings::GraphicsAPI::Metal, resolution_factor}, present_settings{swap},
          env{seed} {
        // Fail cleanly (instead of crashing in unimplemented components) until the Metal
        // instance works; the renderer creates its own instance the same way.
        REQUIRE(Metal::Instance{}.IsValid());
        env.system.perf_stats = std::make_unique<Core::PerfStats>(0);
        custom_tex = std::make_unique<VideoCore::CustomTexManager>(env.system);
        renderer = std::make_unique<Metal::RendererMetal>(
            env.system, env.memory, env.pica, *custom_tex,
            custom_window ? *custom_window : static_cast<Frontend::EmuWindow&>(window), nullptr);
        env.pica.BindRasterizer(renderer->Rasterizer());
    }

    ~PresentFixture() {
        renderer.reset();
        custom_tex.reset();
    }

    /// Requests a screenshot, presents one frame and returns it as RGBA (alpha forced to 255).
    Image Screenshot(const Layout::FramebufferLayout& layout) {
        std::vector<u8> bits(static_cast<std::size_t>(layout.width) * layout.height * 4, 0xCD);
        bool done = false;
        bool invert_y = false;
        renderer->RequestScreenshot(
            bits.data(),
            [&](bool invert) {
                done = true;
                invert_y = invert;
            },
            layout);
        renderer->PresentFrame();
        INFO("the screenshot callback must have run when PresentFrame() returns");
        REQUIRE(done);
        CHECK_FALSE(invert_y);

        Image image{layout.width, layout.height, std::vector<u8>(bits.size())};
        for (u32 y = 0; y < layout.height; ++y) {
            const u32 src_y = invert_y ? layout.height - 1 - y : y;
            for (u32 x = 0; x < layout.width; ++x) {
                const u8* src = &bits[(static_cast<std::size_t>(src_y) * layout.width + x) * 4];
                u8* dst = &image.rgba[(static_cast<std::size_t>(y) * layout.width + x) * 4];
                dst[0] = src[2];
                dst[1] = src[1];
                dst[2] = src[0];
                dst[3] = 255;
            }
        }
        return image;
    }

    ScopedSettings settings;
    ScopedPresentSettings present_settings;
    Metal::AutoreleasePool pool;
    EmuEnv env;
    HeadlessWindow window;
    std::unique_ptr<VideoCore::CustomTexManager> custom_tex;
    std::unique_ptr<Metal::RendererMetal> renderer;
};

/// One LCD screen's content as seen by the CPU: a 240 x rows linear framebuffer.
struct ScreenContent {
    Image fb; ///< At(column, row)
    bool fill = false;
    Common::Vec3<u8> fill_color{};
};

ScreenContent ReadScreen(EmuEnv& env, PAddr addr, u32 rows, GpuFormat format) {
    const u32 size = SCREEN_ROWS * rows * Pica::BytesPerPixel(format);
    return {DecodeLinear(env.Phys(addr, size), SCREEN_ROWS, rows, format)};
}

void DrawScreen(Image& out, const Common::Rectangle<u32>& rect, const ScreenContent& screen) {
    const u32 width = rect.GetWidth();
    const u32 height = rect.GetHeight();
    for (u32 y = 0; y < height; ++y) {
        for (u32 x = 0; x < width; ++x) {
            Common::Vec4<u8> color;
            if (screen.fill) {
                color = {screen.fill_color.r(), screen.fill_color.g(), screen.fill_color.b(), 255};
            } else {
                const u32 row = x * screen.fb.height / width;
                const u32 column = SCREEN_ROWS - 1 - y * SCREEN_ROWS / height;
                color = screen.fb.At(column, row);
                color.a() = 255;
            }
            u8* dst = &out.rgba[((rect.top + y) * out.width + rect.left + x) * 4];
            dst[0] = color.r();
            dst[1] = color.g();
            dst[2] = color.b();
            dst[3] = color.a();
        }
    }
}

Image ExpectedScreenshot(const Layout::FramebufferLayout& layout, const ScreenContent& top,
                         const ScreenContent& bottom) {
    Image image{layout.width, layout.height,
                std::vector<u8>(static_cast<std::size_t>(layout.width) * layout.height * 4)};
    for (std::size_t i = 0; i < image.rgba.size(); i += 4) {
        image.rgba[i + 0] = BG.r();
        image.rgba[i + 1] = BG.g();
        image.rgba[i + 2] = BG.b();
        image.rgba[i + 3] = 255;
    }
    if (layout.top_screen_enabled) {
        DrawScreen(image, layout.top_screen, top);
    }
    if (layout.bottom_screen_enabled) {
        DrawScreen(image, layout.bottom_screen, bottom);
    }
    return image;
}

/// 16-bit formats expand to 8 bits by bit replication on the CPU and by exact unorm conversion
/// on the GPU; those can differ by one.
u32 FormatTolerance(GpuFormat format) {
    return Pica::BytesPerPixel(format) == 2 ? 1u : 0u;
}

void CheckScreenshot(std::string_view name, const Image& expected, const Image& actual,
                     u32 tolerance) {
    REQUIRE(expected.width == actual.width);
    REQUIRE(expected.height == actual.height);
    const auto result = CompareImages(expected, actual, tolerance);
    INFO(result.Describe());
    CHECK(result.Passed({tolerance, 0.}));
    if (!result.Passed({tolerance, 0.})) {
        DumpImages(name, expected, actual);
    }
}

const char* Name(GpuFormat format) {
    switch (format) {
    case GpuFormat::RGBA8:
        return "RGBA8";
    case GpuFormat::RGB8:
        return "RGB8";
    case GpuFormat::RGB565:
        return "RGB565";
    case GpuFormat::RGB5A1:
        return "RGB5A1";
    case GpuFormat::RGBA4:
        return "RGBA4";
    }
    return "?";
}

} // Anonymous namespace

TEST_CASE("Screenshot of both screens in the default layout", "[metal][t7]") {
    REQUIRE_METAL_DEVICE();
    const GpuFormat top_format = GENERATE(GpuFormat::RGBA8, GpuFormat::RGB8, GpuFormat::RGB565,
                                          GpuFormat::RGB5A1, GpuFormat::RGBA4);
    INFO("top format " << Name(top_format));
    PresentFixture fixture{31};
    auto& env = fixture.env;
    SetLcdFramebuffer(env.pica, 0, TOP_ADDR, TOP_ADDR, TOP_HEIGHT, top_format);
    SetLcdFramebuffer(env.pica, 1, BOTTOM_ADDR, BOTTOM_ADDR, BOTTOM_HEIGHT, GpuFormat::RGB565);

    // 400x480: top screen 400x240 at (0, 0), bottom 320x240 at (40, 240), both 1:1.
    const auto layout = Layout::DefaultFrameLayout(400, 480, false, false);
    REQUIRE(layout.top_screen.GetWidth() == 400);
    REQUIRE(layout.bottom_screen.GetWidth() == 320);

    const Image actual = fixture.Screenshot(layout);
    const Image expected =
        ExpectedScreenshot(layout, ReadScreen(env, TOP_ADDR, TOP_HEIGHT, top_format),
                           ReadScreen(env, BOTTOM_ADDR, BOTTOM_HEIGHT, GpuFormat::RGB565));
    CheckScreenshot(fmt::format("{}_{}", CurrentTestName(), Name(top_format)), expected, actual,
                    std::max(FormatTolerance(top_format), 1u));
}

TEST_CASE("Screenshot at an integer upscaled layout", "[metal][t7]") {
    REQUIRE_METAL_DEVICE();
    const u32 scale = GENERATE(2u, 3u);
    INFO("scale " << scale);
    PresentFixture fixture{32};
    auto& env = fixture.env;
    SetLcdFramebuffer(env.pica, 0, TOP_ADDR, TOP_ADDR, TOP_HEIGHT, GpuFormat::RGBA8);
    SetLcdFramebuffer(env.pica, 1, BOTTOM_ADDR, BOTTOM_ADDR, BOTTOM_HEIGHT, GpuFormat::RGBA8);
    const auto layout = Layout::DefaultFrameLayout(400 * scale, 480 * scale, false, false);
    REQUIRE(layout.top_screen.GetWidth() == 400 * scale);

    const Image actual = fixture.Screenshot(layout);
    const Image expected =
        ExpectedScreenshot(layout, ReadScreen(env, TOP_ADDR, TOP_HEIGHT, GpuFormat::RGBA8),
                           ReadScreen(env, BOTTOM_ADDR, BOTTOM_HEIGHT, GpuFormat::RGBA8));
    CheckScreenshot(fmt::format("{}_{}", CurrentTestName(), scale), expected, actual, 1);
}

TEST_CASE("Swapped screens", "[metal][t7]") {
    REQUIRE_METAL_DEVICE();
    PresentFixture fixture{33, 1, true};
    auto& env = fixture.env;
    SetLcdFramebuffer(env.pica, 0, TOP_ADDR, TOP_ADDR, TOP_HEIGHT, GpuFormat::RGBA8);
    SetLcdFramebuffer(env.pica, 1, BOTTOM_ADDR, BOTTOM_ADDR, BOTTOM_HEIGHT, GpuFormat::RGBA8);
    const auto layout = Layout::DefaultFrameLayout(400, 480, true, false);
    // With swapped screens the bottom screen is shown large on top.
    REQUIRE(layout.bottom_screen.top == 0);

    const Image actual = fixture.Screenshot(layout);
    const Image expected =
        ExpectedScreenshot(layout, ReadScreen(env, TOP_ADDR, TOP_HEIGHT, GpuFormat::RGBA8),
                           ReadScreen(env, BOTTOM_ADDR, BOTTOM_HEIGHT, GpuFormat::RGBA8));
    CheckScreenshot(CurrentTestName(), expected, actual, 1);
}

TEST_CASE("Double buffering follows active_fb and CPU updates", "[metal][t7]") {
    REQUIRE_METAL_DEVICE();
    PresentFixture fixture{34};
    auto& env = fixture.env;
    const auto layout = Layout::DefaultFrameLayout(400, 480, false, false);
    const auto bottom = [&] { return ReadScreen(env, BOTTOM_ADDR, BOTTOM_HEIGHT, GpuFormat::RGB8); };
    SetLcdFramebuffer(env.pica, 1, BOTTOM_ADDR, BOTTOM_ADDR, BOTTOM_HEIGHT, GpuFormat::RGB8);

    // Frame 1 shows buffer 1, frame 2 buffer 2.
    for (u32 active = 0; active < 2; ++active) {
        INFO("active_fb " << active);
        SetLcdFramebuffer(env.pica, 0, TOP_ADDR, TOP_ADDR_2, TOP_HEIGHT, GpuFormat::RGBA8,
                          active);
        const PAddr shown = active ? TOP_ADDR_2 : TOP_ADDR;
        const Image actual = fixture.Screenshot(layout);
        const Image expected = ExpectedScreenshot(
            layout, ReadScreen(env, shown, TOP_HEIGHT, GpuFormat::RGBA8), bottom());
        CheckScreenshot(fmt::format("{}_frame{}", CurrentTestName(), active), expected, actual,
                        1);
    }

    // Frame 3: the CPU rewrites buffer 2 (software-rendered games do this every frame).
    const u32 size = SCREEN_ROWS * TOP_HEIGHT * 4;
    auto memory = env.Phys(TOP_ADDR_2, size);
    for (u32 i = 0; i < size; ++i) {
        memory[i] = static_cast<u8>((i / 4) * 7 + (i % 4) * 50);
    }
    fixture.renderer->Rasterizer()->InvalidateRegion(TOP_ADDR_2, size);
    const Image actual = fixture.Screenshot(layout);
    const Image expected = ExpectedScreenshot(
        layout, ReadScreen(env, TOP_ADDR_2, TOP_HEIGHT, GpuFormat::RGBA8), bottom());
    CheckScreenshot(fmt::format("{}_frame2", CurrentTestName()), expected, actual, 1);
}

TEST_CASE("LCD color fill overrides the framebuffer", "[metal][t7]") {
    REQUIRE_METAL_DEVICE();
    PresentFixture fixture{35};
    auto& env = fixture.env;
    SetLcdFramebuffer(env.pica, 0, TOP_ADDR, TOP_ADDR, TOP_HEIGHT, GpuFormat::RGBA8);
    SetLcdFramebuffer(env.pica, 1, BOTTOM_ADDR, BOTTOM_ADDR, BOTTOM_HEIGHT, GpuFormat::RGBA8);
    env.pica.regs_lcd.color_fill_top.raw = 0;
    env.pica.regs_lcd.color_fill_top.color_r.Assign(0x12);
    env.pica.regs_lcd.color_fill_top.color_g.Assign(0xE0);
    env.pica.regs_lcd.color_fill_top.color_b.Assign(0x7F);
    env.pica.regs_lcd.color_fill_top.is_enabled.Assign(1);
    env.pica.regs_lcd.color_fill_bottom.raw = 0;
    const auto layout = Layout::DefaultFrameLayout(400, 480, false, false);

    const Image actual = fixture.Screenshot(layout);
    ScreenContent top{};
    top.fill = true;
    top.fill_color = {0x12, 0xE0, 0x7F};
    const Image expected = ExpectedScreenshot(
        layout, top, ReadScreen(env, BOTTOM_ADDR, BOTTOM_HEIGHT, GpuFormat::RGBA8));
    CheckScreenshot(CurrentTestName(), expected, actual, 0);
}

TEST_CASE("GPU-rendered frame is presented without a CPU round trip", "[metal][t7]") {
    REQUIRE_METAL_DEVICE();
    // The usual game frame: render into a tiled framebuffer, display-transfer it to the linear
    // LCD framebuffer, present. The transfer result lives on the GPU; the renderer must find it
    // in the rasterizer cache (AccelerateDisplay) rather than read stale memory.
    const u32 factor = GENERATE(1u, 2u);
    INFO("resolution factor " << factor);
    FramebufferSetup fb{};
    fb.width = 240;
    fb.height = 400;
    Pica::DisplayTransferConfig transfer{};
    transfer.input_address = fb.color_addr >> 3;
    transfer.output_address = TOP_ADDR >> 3;
    transfer.input_width.Assign(fb.width);
    transfer.input_height.Assign(fb.height);
    transfer.output_width.Assign(fb.width);
    transfer.output_height.Assign(fb.height);
    transfer.input_format.Assign(GpuFormat::RGBA8);
    transfer.output_format.Assign(GpuFormat::RGB8);
    transfer.scaling.Assign(Pica::DisplayTransferConfig::NoScale);
    transfer.trigger.Assign(1);

    const auto render = [&](EmuEnv& env, VideoCore::RasterizerInterface& rasterizer) {
        RegWriter writer{env};
        SetupDefaultState(writer.Regs(), fb);
        writer.Commit();
        std::vector<Pica::OutputVertex> vertices;
        for (u32 i = 0; i < 12; ++i) {
            const auto rect =
                PixelRect(fb, (i * 37) % 200, (i * 53) % 360, (i * 37) % 200 + 40,
                          (i * 53) % 360 + 40,
                          // No component may be exactly x.5 / 255 (software rounding noise).
                          {(i % 3) * 127 / 255.f, (i % 4) / 3.f, (i % 5) * 63 / 255.f, 1.f});
            vertices.insert(vertices.end(), rect.begin(), rect.end());
        }
        for (std::size_t i = 0; i < vertices.size(); i += 3) {
            rasterizer.AddTriangle(vertices[i], vertices[i + 1], vertices[i + 2]);
        }
        rasterizer.DrawTriangles();
    };

    // Oracle: the same frame on the software backend.
    std::vector<u8> expected_top;
    {
        ScopedSettings settings{Settings::GraphicsAPI::Software};
        EmuEnv env{36};
        SoftwareBackend backend{env};
        render(env, backend.Rasterizer());
        backend.DisplayTransfer(transfer);
        backend.Finish();
        const auto memory = env.Phys(TOP_ADDR, SCREEN_ROWS * TOP_HEIGHT * 3);
        expected_top.assign(memory.begin(), memory.end());
    }

    PresentFixture fixture{36, factor};
    auto& env = fixture.env;
    render(env, *fixture.renderer->Rasterizer());
    CHECK(fixture.renderer->Rasterizer()->AccelerateDisplayTransfer(transfer));
    SetLcdFramebuffer(env.pica, 0, TOP_ADDR, TOP_ADDR, TOP_HEIGHT, GpuFormat::RGB8);
    SetLcdFramebuffer(env.pica, 1, BOTTOM_ADDR, BOTTOM_ADDR, BOTTOM_HEIGHT, GpuFormat::RGBA8);
    const auto layout = Layout::DefaultFrameLayout(400, 480, false, false);
    const Image actual = fixture.Screenshot(layout);

    ScreenContent top{DecodeLinear(expected_top, SCREEN_ROWS, TOP_HEIGHT, GpuFormat::RGB8)};
    const Image expected = ExpectedScreenshot(
        layout, top, ReadScreen(env, BOTTOM_ADDR, BOTTOM_HEIGHT, GpuFormat::RGBA8));
    CheckScreenshot(fmt::format("{}_{}", CurrentTestName(), factor), expected, actual, 0);
}

TEST_CASE("Presenting many frames keeps working", "[metal][t7]") {
    REQUIRE_METAL_DEVICE();
    PresentFixture fixture{37};
    auto& env = fixture.env;
    SetLcdFramebuffer(env.pica, 0, TOP_ADDR, TOP_ADDR_2, TOP_HEIGHT, GpuFormat::RGBA8);
    SetLcdFramebuffer(env.pica, 1, BOTTOM_ADDR, BOTTOM_ADDR, BOTTOM_HEIGHT, GpuFormat::RGB565);
    const auto layout = Layout::DefaultFrameLayout(400, 480, false, false);
    for (u32 frame = 0; frame < 300; ++frame) {
        Metal::AutoreleasePool pool;
        env.pica.regs.framebuffer_config[0].active_fb = frame % 2;
        fixture.renderer->PresentFrame();
    }
    // Still producing correct output afterwards.
    env.pica.regs.framebuffer_config[0].active_fb = 0;
    const Image actual = fixture.Screenshot(layout);
    const Image expected =
        ExpectedScreenshot(layout, ReadScreen(env, TOP_ADDR, TOP_HEIGHT, GpuFormat::RGBA8),
                           ReadScreen(env, BOTTOM_ADDR, BOTTOM_HEIGHT, GpuFormat::RGB565));
    CheckScreenshot(CurrentTestName(), expected, actual, 1);
}

// ---------------------------------------------------------------------------------------------
// Presentation to a CAMetalLayer (RendererMetal window presentation contract), synchronous and
// asynchronous (Settings::values.async_presentation).
// ---------------------------------------------------------------------------------------------

namespace {

/// Converts ReadLastPresentedFrame() output (BGRA) to RGBA with alpha 255.
Image PresentedImage(Metal::RendererMetal& renderer) {
    std::vector<u8> bgra;
    u32 width = 0;
    u32 height = 0;
    REQUIRE(renderer.ReadLastPresentedFrame(bgra, width, height));
    REQUIRE(bgra.size() == static_cast<std::size_t>(width) * height * 4);
    Image image{width, height, std::vector<u8>(bgra.size())};
    for (std::size_t i = 0; i < bgra.size(); i += 4) {
        image.rgba[i + 0] = bgra[i + 2];
        image.rgba[i + 1] = bgra[i + 1];
        image.rgba[i + 2] = bgra[i + 0];
        image.rgba[i + 3] = 255;
    }
    return image;
}

const char* PresentMode(bool async) {
    return async ? "async" : "sync";
}

} // Anonymous namespace

TEST_CASE("Window presentation shows every frame and ends on the latest", "[metal][t7][t7win]") {
    REQUIRE_METAL_DEVICE();
    const bool async = GENERATE(false, true);
    INFO(PresentMode(async));
    ScopedAsyncPresentation async_setting{async};
    LayerWindow window{400, 480};
    PresentFixture fixture{41, 1, false, &window};
    auto& env = fixture.env;
    // The two top buffers have different (random) contents.
    SetLcdFramebuffer(env.pica, 0, TOP_ADDR, TOP_ADDR_2, TOP_HEIGHT, GpuFormat::RGBA8);
    SetLcdFramebuffer(env.pica, 1, BOTTOM_ADDR, BOTTOM_ADDR, BOTTOM_HEIGHT, GpuFormat::RGB565);
    constexpr u32 FRAMES = 30;
    for (u32 frame = 0; frame < FRAMES; ++frame) {
        Metal::AutoreleasePool pool;
        env.pica.regs.framebuffer_config[0].active_fb = frame % 2;
        fixture.renderer->PresentFrame();
    }
    fixture.renderer->WaitPresentIdle();
    CHECK(fixture.renderer->PresentedFrameCount() == FRAMES);

    // The last frame showed the second top buffer.
    const Image actual = PresentedImage(*fixture.renderer);
    const auto layout = window.GetFramebufferLayout();
    const Image expected =
        ExpectedScreenshot(layout, ReadScreen(env, TOP_ADDR_2, TOP_HEIGHT, GpuFormat::RGBA8),
                           ReadScreen(env, BOTTOM_ADDR, BOTTOM_HEIGHT, GpuFormat::RGB565));
    CheckScreenshot(fmt::format("{}_{}", CurrentTestName(), PresentMode(async)), expected, actual,
                    1);
}

TEST_CASE("Screenshots are exact while presenting to a window", "[metal][t7][t7win]") {
    REQUIRE_METAL_DEVICE();
    const bool async = GENERATE(false, true);
    INFO(PresentMode(async));
    ScopedAsyncPresentation async_setting{async};
    LayerWindow window{400, 480};
    PresentFixture fixture{43, 1, false, &window};
    auto& env = fixture.env;
    SetLcdFramebuffer(env.pica, 0, TOP_ADDR, TOP_ADDR, TOP_HEIGHT, GpuFormat::RGB8);
    SetLcdFramebuffer(env.pica, 1, BOTTOM_ADDR, BOTTOM_ADDR, BOTTOM_HEIGHT, GpuFormat::RGBA8);
    for (u32 frame = 0; frame < 5; ++frame) {
        Metal::AutoreleasePool pool;
        fixture.renderer->PresentFrame();
    }
    // A screenshot layout different from the window's.
    const auto layout = Layout::DefaultFrameLayout(800, 960, false, false);
    const Image actual = fixture.Screenshot(layout);
    const Image expected =
        ExpectedScreenshot(layout, ReadScreen(env, TOP_ADDR, TOP_HEIGHT, GpuFormat::RGB8),
                           ReadScreen(env, BOTTOM_ADDR, BOTTOM_HEIGHT, GpuFormat::RGBA8));
    CheckScreenshot(fmt::format("{}_{}", CurrentTestName(), PresentMode(async)), expected, actual,
                    0);
    fixture.renderer->WaitPresentIdle();
    CHECK(fixture.renderer->PresentedFrameCount() == 6);
}

TEST_CASE("Window resize and surface change while presenting", "[metal][t7][t7win]") {
    REQUIRE_METAL_DEVICE();
    const bool async = GENERATE(false, true);
    INFO(PresentMode(async));
    ScopedAsyncPresentation async_setting{async};
    LayerWindow window{400, 480};
    PresentFixture fixture{47, 1, false, &window};
    auto& env = fixture.env;
    SetLcdFramebuffer(env.pica, 0, TOP_ADDR, TOP_ADDR, TOP_HEIGHT, GpuFormat::RGBA8);
    SetLcdFramebuffer(env.pica, 1, BOTTOM_ADDR, BOTTOM_ADDR, BOTTOM_HEIGHT, GpuFormat::RGBA8);
    const auto present = [&](u32 frames) {
        for (u32 frame = 0; frame < frames; ++frame) {
            Metal::AutoreleasePool pool;
            fixture.renderer->PresentFrame();
        }
    };
    const auto check_latest = [&](std::string_view step) {
        fixture.renderer->WaitPresentIdle();
        const auto layout = window.GetFramebufferLayout();
        const Image actual = PresentedImage(*fixture.renderer);
        const Image expected =
            ExpectedScreenshot(layout, ReadScreen(env, TOP_ADDR, TOP_HEIGHT, GpuFormat::RGBA8),
                               ReadScreen(env, BOTTOM_ADDR, BOTTOM_HEIGHT, GpuFormat::RGBA8));
        CheckScreenshot(fmt::format("{}_{}_{}", CurrentTestName(), PresentMode(async), step),
                        expected, actual, 0);
    };

    present(5);
    check_latest("initial");

    // Larger window: frames are rendered for the new layout.
    window.Resize(800, 960);
    present(5);
    check_latest("resized");

    // New layer (e.g. the frontend recreated its view).
    window.SetLayer(640, 480);
    fixture.renderer->NotifySurfaceChanged(false);
    present(5);
    check_latest("new_layer");

    CHECK(fixture.renderer->PresentedFrameCount() == 15);
}

TEST_CASE("Destroying the renderer with frames still being presented", "[metal][t7][t7win]") {
    REQUIRE_METAL_DEVICE();
    const bool async = GENERATE(false, true);
    INFO(PresentMode(async));
    ScopedAsyncPresentation async_setting{async};
    // Several renderers in a row, each destroyed right after queueing frames. Must neither hang
    // nor crash (the test runner's timeout catches hangs).
    for (u32 i = 0; i < 4; ++i) {
        LayerWindow window{400, 480};
        PresentFixture fixture{53 + i, 1, false, &window};
        SetLcdFramebuffer(fixture.env.pica, 0, TOP_ADDR, TOP_ADDR, TOP_HEIGHT, GpuFormat::RGBA8);
        SetLcdFramebuffer(fixture.env.pica, 1, BOTTOM_ADDR, BOTTOM_ADDR, BOTTOM_HEIGHT,
                          GpuFormat::RGBA8);
        for (u32 frame = 0; frame < 8; ++frame) {
            Metal::AutoreleasePool pool;
            fixture.renderer->PresentFrame();
        }
        CHECK(fixture.renderer->PresentedFrameCount() <= 8);
    }
}

TEST_CASE("Asynchronous presentation overlaps the emulation thread", "[metal][t7][t7win]") {
    REQUIRE_METAL_DEVICE();
    // The layer is not on screen, so macOS paces its presents to the display refresh rate. With
    // asynchronous presentation, PresentFrame() only waits when every presentation frame is
    // queued: a burst of frames separated by idle time (the emulator running the next frame)
    // must not wait for the display, unlike synchronous presentation.
    const auto run = [](bool async) {
        ScopedAsyncPresentation async_setting{async};
        LayerWindow window{400, 480};
        PresentFixture fixture{59, 1, false, &window};
        SetLcdFramebuffer(fixture.env.pica, 0, TOP_ADDR, TOP_ADDR, TOP_HEIGHT, GpuFormat::RGBA8);
        SetLcdFramebuffer(fixture.env.pica, 1, BOTTOM_ADDR, BOTTOM_ADDR, BOTTOM_HEIGHT,
                          GpuFormat::RGBA8);
        // Warm up (pipelines, first drawables).
        for (u32 frame = 0; frame < 5; ++frame) {
            Metal::AutoreleasePool pool;
            fixture.renderer->PresentFrame();
        }
        fixture.renderer->WaitPresentIdle();
        // 20 rounds: two back-to-back frames, then 50 ms of "emulation". Returns the total time
        // spent in the 40 timed PresentFrame() calls (a total, not a maximum: a single call can
        // be delayed by OS scheduling).
        double total = 0.0;
        for (u32 round = 0; round < 20; ++round) {
            for (u32 frame = 0; frame < 2; ++frame) {
                Metal::AutoreleasePool pool;
                const auto start = std::chrono::steady_clock::now();
                fixture.renderer->PresentFrame();
                const std::chrono::duration<double> elapsed =
                    std::chrono::steady_clock::now() - start;
                total += elapsed.count();
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        fixture.renderer->WaitPresentIdle();
        CHECK(fixture.renderer->PresentedFrameCount() == 45);
        return total;
    };
    const double sync_total = run(false);
    const double async_total = run(true);
    INFO("40 PresentFrame() calls: sync " << sync_total * 1000.0 << " ms, async "
                                          << async_total * 1000.0 << " ms");
    // Synchronous presentation waits about one display refresh interval (8.3 ms at 120 Hz,
    // 16.7 ms at 60 Hz) for the second frame of every pair. Asynchronous presentation always
    // finds a free frame: about 1 ms per call at most.
    CHECK(async_total < 0.040);
    CHECK(async_total * 3.0 < sync_total);
}

TEST_CASE("Destroying idle present windows never hangs", "[metal][t7][t7win][t7shutdown]") {
    REQUIRE_METAL_DEVICE();
    // The present thread waits for queued frames with its stop token. The destructor must wake
    // it even when the stop request lands between the thread's predicate check and its wait
    // (std::condition_variable_any's stop callback notifies without the queue mutex). The race
    // window is small: many short-lived windows make it likely to be hit (about one run in two
    // hung before the fix; a run takes about 5 s). A hang is reported by the watchdog below
    // instead of blocking the whole test run.
    ScopedAsyncPresentation async_setting{true};
    const Metal::Instance instance;
    REQUIRE(instance.IsValid());
    LayerWindow window{64, 64};
    constexpr u32 ITERATIONS = 50000;
    auto run = std::async(std::launch::async, [&] {
        for (u32 i = 0; i < ITERATIONS; ++i) {
            Metal::AutoreleasePool pool;
            Metal::PresentWindow present{window, instance};
            // Sweep the delay before destruction so that the stop request lands at every point
            // of the present thread's startup and wait.
            for (volatile u32 spin = 0; spin < (i % 256) * 16; spin = spin + 1) {
            }
        }
    });
    if (run.wait_for(std::chrono::seconds(30)) != std::future_status::ready) {
        std::fprintf(stderr, "PresentWindow destruction hung (lost stop wakeup)\n");
        std::fflush(stderr);
        // The hung present thread cannot be joined: leave the process.
        std::_Exit(1);
    }
    run.get();
    SUCCEED("every present window was destroyed");
}
