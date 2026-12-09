// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// Manual tool, hidden from normal runs: boots a game without a window, presses A periodically,
// saves the LCD screens at fixed frame numbers and reports timings. Run it once per backend with
// the same arguments and compare the images.
//
//   METAL_GAME_ROM=<path> METAL_GAME_USER=<empty dir> METAL_GAME_OUT=<dir> \
//   [METAL_GAME_API=metal|software|vulkan] [METAL_GAME_FRAMES=1800] [METAL_GAME_SHOT_EVERY=300] \
//   [METAL_GAME_SCALE=1] [METAL_GAME_NEAREST=1] [METAL_GAME_PRESENT=800x960] \
//   [METAL_GAME_WINDOW=1] [METAL_GAME_BENCH=1] [METAL_GAME_WARMUP=300] [METAL_GAME_LIMIT=0] ./bin/Release/tests "Run a game headless"
//
// METAL_GAME_PRESENT presents every frame to a CAMetalLayer of that size (without it Vulkan
// cannot run, and Metal skips presentation). METAL_GAME_WINDOW=1 shows the layer in a window; an
// unattached layer is limited to the display refresh rate.
// METAL_GAME_BENCH takes no screenshots or readbacks and reports frame time statistics for the
// frames after METAL_GAME_WARMUP. Vulkan needs libMoltenVK.dylib on DYLD_LIBRARY_PATH.
//
// METAL_GAME_USER keeps saves, NAND and logs away from the real user directory.

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#include <catch2/catch_test_macros.hpp>
#include <fmt/format.h>
#include <CoreFoundation/CoreFoundation.h>
#include <dlfcn.h>
#include <lodepng.h>
#include <objc/message.h>
#include <sys/resource.h>
#include "common/color.h"
#include "common/common_paths.h"
#include "common/file_util.h"
#include "common/logging/backend.h"
#include "common/param_package.h"
#include "common/settings.h"
#include "core/core.h"
#include "core/core_timing.h"
#include "core/frontend/applets/default_applets.h"
#include "core/frontend/framebuffer_layout.h"
#include "core/frontend/input.h"
#include "core/hle/service/service.h"
#include "core/memory.h"
#include "core/perf_stats.h"
#include "tests/video_core/metal/harness.h"
#include "video_core/gpu.h"
#include "video_core/pica/pica_core.h"
#include "video_core/rasterizer_interface.h"
#include "video_core/renderer_base.h"
#include "video_core/renderer_metal/mtl_common.h"
#include "video_core/renderer_metal/mtl_scheduler.h"
#include "video_core/renderer_metal/mtl_shader_util.h"

namespace {

std::atomic<bool> a_pressed{false};

class ScriptButton final : public Input::ButtonDevice {
public:
    bool GetStatus() const override {
        return a_pressed.load();
    }
};

class ScriptButtonFactory final : public Input::Factory<Input::ButtonDevice> {
public:
    std::unique_ptr<Input::ButtonDevice> Create(const Common::ParamPackage&) override {
        return std::make_unique<ScriptButton>();
    }
};

std::string Env(const char* name, const std::string& fallback = {}) {
    const char* value = std::getenv(name);
    return value && *value ? std::string{value} : fallback;
}

template <typename Result = id, typename... Args>
Result Send(void* object, const char* selector, Args... args) {
    return reinterpret_cast<Result (*)(void*, SEL, Args...)>(objc_msgSend)(
        object, sel_registerName(selector), args...);
}

/// Window backed by a CAMetalLayer, so that Metal and Vulkan (MoltenVK) both run their whole
/// presentation path. With `on_screen` the layer is shown in an AppKit window; without it the
/// layer is attached to nothing, and macOS then limits presents to the display refresh rate.
class LayerWindow final : public Frontend::EmuWindow {
public:
    LayerWindow(u32 width, u32 height, bool on_screen)
        : layer{Metal::Retain(CA::MetalLayer::layer())} {
        // MoltenVK derives the swapchain extent from the layer bounds.
        const CGRect bounds{{0, 0}, {static_cast<CGFloat>(width), static_cast<CGFloat>(height)}};
        Send<void>(layer.get(), "setBounds:", bounds);
        layer->setDrawableSize(bounds.size);
        if (on_screen) {
            Show(bounds);
        }
        window_info.type = Frontend::WindowSystemType::MacOS;
        window_info.render_surface = layer.get();
        UpdateCurrentFramebufferLayout(width, height);
    }

    ~LayerWindow() override {
        if (window) {
            Send<void>(window, "close");
        }
    }

    void PollEvents() override {
        if (window) {
            while (CFRunLoopRunInMode(kCFRunLoopDefaultMode, 0, true) ==
                   kCFRunLoopRunHandledSource) {
            }
        }
    }

private:
    void Show(const CGRect& bounds) {
        REQUIRE(dlopen("/System/Library/Frameworks/AppKit.framework/AppKit", RTLD_NOW) != nullptr);
        id app = Send(objc_getClass("NSApplication"), "sharedApplication");
        // NSApplicationActivationPolicyAccessory: no Dock icon or menu bar.
        Send<BOOL>(app, "setActivationPolicy:", static_cast<long>(1));
        Send<void>(app, "finishLaunching");
        // Titled window, buffered backing store. One point per pixel.
        window = Send(Send(objc_getClass("NSWindow"), "alloc"),
                      "initWithContentRect:styleMask:backing:defer:", bounds,
                      static_cast<unsigned long>(1), static_cast<unsigned long>(2),
                      static_cast<BOOL>(NO));
        REQUIRE(window != nullptr);
        Send<void>(window, "setReleasedWhenClosed:", static_cast<BOOL>(NO));
        id view = Send(window, "contentView");
        Send<void>(view, "setLayer:", static_cast<void*>(layer.get()));
        Send<void>(view, "setWantsLayer:", static_cast<BOOL>(YES));
        Send<void>(window, "center");
        Send<void>(window, "orderFrontRegardless");
        PollEvents();
    }

    Metal::Ref<CA::MetalLayer> layer;
    id window{};
};

/// User + system CPU time of the whole process, in seconds.
double CpuSeconds() {
    rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    const auto seconds = [](const timeval& time) { return time.tv_sec + time.tv_usec * 1e-6; };
    return seconds(usage.ru_utime) + seconds(usage.ru_stime);
}

constexpr std::array<std::pair<Metal::CompileStep, const char*>, 4> COMPILE_STEPS{{
    {Metal::CompileStep::Glslang, "glslang"},
    {Metal::CompileStep::SpirvCross, "SPIRV-Cross"},
    {Metal::CompileStep::MslLibrary, "newLibrary"},
    {Metal::CompileStep::Pipeline, "newRenderPipelineState"},
}};

/// Time spent so far creating Metal shaders and pipelines, in milliseconds (all steps).
double CompileMs() {
    u64 ns = 0;
    for (const auto& [step, name] : COMPILE_STEPS) {
        ns += Metal::GetCompileStepTotals(step).ns;
    }
    return ns * 1e-6;
}

void ReportFrameTimes(const std::string& api_name, std::vector<double> times_ms) {
    std::sort(times_ms.begin(), times_ms.end());
    double total = 0.0;
    for (const double time : times_ms) {
        total += time;
    }
    const auto percentile = [&](double p) {
        return times_ms[static_cast<std::size_t>(p * (times_ms.size() - 1))];
    };
    const auto over = [&](double limit) {
        return std::count_if(times_ms.begin(), times_ms.end(),
                             [&](double time) { return time > limit; });
    };
    fmt::print("{}: bench {} frames, {:.2f} fps, mean {:.3f} ms, p50 {:.3f}, p95 {:.3f}, "
               "p99 {:.3f}, p99.9 {:.3f}, max {:.1f}, >20ms {}, >33.3ms {}, >100ms {}\n",
               api_name, times_ms.size(), times_ms.size() * 1000.0 / total,
               total / times_ms.size(), percentile(0.5), percentile(0.95), percentile(0.99),
               percentile(0.999), times_ms.back(), over(20.0), over(33.3), over(100.0));
}

constexpr u32 IMAGE_WIDTH = 400;
constexpr u32 IMAGE_HEIGHT = 480;

/// Decodes both LCD framebuffers from guest memory into a 400x480 RGBA image (top screen above
/// the centered bottom screen). Identical for every backend once the GPU data has been flushed.
std::vector<u8> ReadLcds(Core::System& system) {
    std::vector<u8> rgba(IMAGE_WIDTH * IMAGE_HEIGHT * 4, 0);
    auto& pica = system.GPU().PicaCore();
    for (u32 screen = 0; screen < 2; ++screen) {
        const auto& fb = pica.regs.framebuffer_config[screen];
        const auto& fill =
            screen == 0 ? pica.regs_lcd.color_fill_top : pica.regs_lcd.color_fill_bottom;
        const u32 width = screen == 0 ? 400 : 320;
        const u32 x_offset = screen == 0 ? 0 : 40;
        const u32 y_offset = screen == 0 ? 0 : 240;
        const PAddr address = fb.active_fb == 0 ? fb.address_left1 : fb.address_left2;
        const u8* data = address ? system.Memory().GetPhysicalPointer(address) : nullptr;
        const auto format = fb.color_format.Value();
        const u32 bpp = Pica::BytesPerPixel(format);
        for (u32 y = 0; y < 240; ++y) {
            for (u32 x = 0; x < width; ++x) {
                Common::Vec4<u8> color{0, 0, 0, 255};
                if (fill.is_enabled) {
                    color = {static_cast<u8>(fill.color_r), static_cast<u8>(fill.color_g),
                             static_cast<u8>(fill.color_b), 255};
                } else if (data) {
                    // Screen (x, y) is framebuffer row x, column 239 - y.
                    const u8* pixel = data + x * fb.stride + (239 - y) * bpp;
                    switch (format) {
                    case Pica::PixelFormat::RGBA8:
                        color = Common::Color::DecodeRGBA8(pixel);
                        break;
                    case Pica::PixelFormat::RGB8:
                        color = Common::Color::DecodeRGB8(pixel);
                        break;
                    case Pica::PixelFormat::RGB565:
                        color = Common::Color::DecodeRGB565(pixel);
                        break;
                    case Pica::PixelFormat::RGB5A1:
                        color = Common::Color::DecodeRGB5A1(pixel);
                        break;
                    case Pica::PixelFormat::RGBA4:
                        color = Common::Color::DecodeRGBA4(pixel);
                        break;
                    }
                }
                u8* out = &rgba[((y + y_offset) * IMAGE_WIDTH + x + x_offset) * 4];
                out[0] = color.r();
                out[1] = color.g();
                out[2] = color.b();
                out[3] = 255;
            }
        }
    }
    return rgba;
}

void SavePng(const std::filesystem::path& path, const std::vector<u8>& rgba) {
    const unsigned error = lodepng::encode(path.string(), rgba, IMAGE_WIDTH, IMAGE_HEIGHT);
    if (error) {
        WARN(fmt::format("failed to write {}: {}", path.string(), lodepng_error_text(error)));
    }
}

} // Anonymous namespace

TEST_CASE("Run a game headless", "[.game]") {
    const std::string rom = Env("METAL_GAME_ROM");
    const std::string user_dir = Env("METAL_GAME_USER");
    const std::filesystem::path out{Env("METAL_GAME_OUT")};
    if (rom.empty() || user_dir.empty() || out.empty()) {
        SKIP("set METAL_GAME_ROM, METAL_GAME_USER and METAL_GAME_OUT");
    }
    const std::string api_name = Env("METAL_GAME_API", "metal");
    const u64 frames = std::stoull(Env("METAL_GAME_FRAMES", "1800"));
    const u64 shot_every = std::stoull(Env("METAL_GAME_SHOT_EVERY", "300"));
    const u32 scale = static_cast<u32>(std::stoul(Env("METAL_GAME_SCALE", "1")));
    REQUIRE((api_name == "metal" || api_name == "software" || api_name == "vulkan"));
    const bool metal = api_name == "metal";
    const std::string present = Env("METAL_GAME_PRESENT");
    const bool bench = Env("METAL_GAME_BENCH") == "1";
    const u64 warmup = std::stoull(Env("METAL_GAME_WARMUP", "300"));
    REQUIRE((api_name != "vulkan" || !present.empty()));
    REQUIRE((!bench || warmup < frames));
    std::filesystem::create_directories(out);

    // Redirect through the XDG variables (SetUserPath(path) leaves some path entries unset).
    for (const char* variable : {"XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"}) {
        const std::string dir = user_dir + "/" + variable;
        std::filesystem::create_directories(dir + "/" EMU_DATA_DIR);
        setenv(variable, dir.c_str(), 1);
    }
    FileUtil::SetUserPath();
    // Never run against the real user directory.
    REQUIRE(FileUtil::GetUserPath(FileUtil::UserPath::UserDir).starts_with(user_dir));
    Common::Log::Initialize();
    Common::Log::Start();

    auto& values = Settings::values;
    values.graphics_api = metal                  ? Settings::GraphicsAPI::Metal
                          : api_name == "vulkan" ? Settings::GraphicsAPI::Vulkan
                                                 : Settings::GraphicsAPI::Software;
    values.resolution_factor = scale;
    // The software rasterizer does not filter textures: force the same for a closer comparison.
    if (Env("METAL_GAME_NEAREST") == "1") {
        values.texture_sampling = Settings::TextureSampling::NearestNeighbor;
    }
    // 0 = as fast as possible; 100 = normal play speed.
    values.frame_limit = std::stod(Env("METAL_GAME_LIMIT", "0"));
    values.use_vsync = false;
    values.use_disk_shader_cache = false;
    // Reproducible runs: file I/O must not complete at host-dependent emulated times.
    values.deterministic_async_operations = true;
    values.async_fs_operations = false;
    values.init_clock = Settings::InitClock::FixedTime;
    values.output_type = AudioCore::SinkType::Null;
    values.input_type = AudioCore::InputType::Null;
    // The system battery source needs InputCommon, which only frontends initialize.
    values.battery_state_source = Settings::BatteryLevelSource::Fixed;
    Input::RegisterFactory<Input::ButtonDevice>("metaltest_script",
                                                std::make_shared<ScriptButtonFactory>());
    values.current_input_profile.buttons[Settings::NativeButton::A] =
        "engine:metaltest_script";

    // Frontends fill this when loading their configuration: all system modules HLE.
    for (const auto& service_module : Service::service_module_map) {
        values.lle_modules.emplace(service_module.name, false);
    }

    auto& system = Core::System::GetInstance();
    Frontend::RegisterDefaultApplets(system);
    std::shared_ptr<Frontend::EmuWindow> window; // deletes through the derived type
    if (present.empty()) {
        window = std::make_shared<MetalTest::HeadlessWindow>();
    } else {
        const auto separator = present.find('x');
        REQUIRE(separator != std::string::npos);
        window = std::make_shared<LayerWindow>(std::stoul(present.substr(0, separator)),
                                               std::stoul(present.substr(separator + 1)),
                                               Env("METAL_GAME_WINDOW") == "1");
    }
    const auto load_result = system.Load(*window, rom);
    INFO("load result " << static_cast<u32>(load_result));
    REQUIRE(load_result == Core::System::ResultStatus::Success);

    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    auto interval_start = start;
    auto frame_start = start;
    u64 last_frame = 0;
    u64 next_shot = shot_every;
    double slowest_ms = 0.0;
    auto status = Core::System::ResultStatus::Success;

    const Layout::FramebufferLayout layout =
        Layout::DefaultFrameLayout(IMAGE_WIDTH, IMAGE_HEIGHT, false, false);
    std::vector<u8> screenshot(IMAGE_WIDTH * IMAGE_HEIGHT * 4);
    std::atomic<bool> screenshot_done{false};
    u64 screenshot_frame = 0;

    std::vector<double> frame_times_ms;
    frame_times_ms.reserve(bench ? frames : 0);
    bool measuring = false;
    double cpu_start = 0.0;
    double gpu_start = 0.0;
    std::vector<double> frame_compile_ms;
    frame_compile_ms.reserve(bench ? frames : 0);
    double compile_mark = 0.0;
    std::array<Metal::CompileStepTotals, COMPILE_STEPS.size()> compile_start{};
    u64 measure_start_frame = 0;

    while (status == Core::System::ResultStatus::Success) {
        status = system.RunLoop();
        const u64 frame = system.GPU().Renderer().GetCurrentFrame();
        if (frame == last_frame) {
            continue;
        }
        const auto now = Clock::now();
        const double frame_ms = std::chrono::duration<double, std::milli>(now - frame_start).count();
        slowest_ms = std::max(slowest_ms, frame_ms);
        if (measuring) {
            frame_times_ms.push_back(frame_ms);
            const double compile_now = CompileMs();
            frame_compile_ms.push_back(compile_now - compile_mark);
            compile_mark = compile_now;
        }
        frame_start = now;
        last_frame = frame;

        // A for 8 frames out of every 60: enough to get through title screens and dialogue.
        a_pressed = frame % 60 < 8;

        if (screenshot_done.exchange(false)) {
            // B, G, R, A with row 0 at the top.
            for (std::size_t i = 0; i < screenshot.size(); i += 4) {
                std::swap(screenshot[i], screenshot[i + 2]);
                screenshot[i + 3] = 255;
            }
            SavePng(out / fmt::format("{}_{:06}_present.png", api_name, screenshot_frame),
                    screenshot);
        }
        if (bench && !measuring && frame >= warmup) {
            measuring = true;
            measure_start_frame = frame;
            cpu_start = CpuSeconds();
            gpu_start = Metal::GpuBusySeconds();
            compile_mark = CompileMs();
            for (std::size_t i = 0; i < COMPILE_STEPS.size(); ++i) {
                compile_start[i] = Metal::GetCompileStepTotals(COMPILE_STEPS[i].first);
            }
            system.perf_stats->GetAndResetStats(system.CoreTiming().GetGlobalTimeUs());
        }
        if (!bench && frame >= next_shot) {
            system.GPU().Renderer().Rasterizer()->FlushAll();
            SavePng(out / fmt::format("{}_{:06}_lcd.png", api_name, frame), ReadLcds(system));
            if (metal) {
                screenshot_frame = frame;
                system.GPU().Renderer().RequestScreenshot(
                    screenshot.data(), [&](bool) { screenshot_done = true; }, layout);
            }
            const double seconds = std::chrono::duration<double>(now - interval_start).count();
            fmt::print("frame {:6}  {:7.1f} fps over the last {} frames, slowest frame {:.1f} ms\n",
                       frame, shot_every / seconds, shot_every, slowest_ms);
            std::fflush(stdout);
            slowest_ms = 0.0;
            next_shot += shot_every;
            interval_start = Clock::now();
            frame_start = interval_start;
        }
        if (frame >= frames) {
            break;
        }
    }

    const double total = std::chrono::duration<double>(Clock::now() - start).count();
    fmt::print("{}: {} frames in {:.1f} s ({:.1f} fps average)\n", api_name, last_frame, total,
               last_frame / total);
    if (measuring && !frame_times_ms.empty()) {
        const double cpu = CpuSeconds() - cpu_start;
        const auto stats =
            system.perf_stats->GetAndResetStats(system.CoreTiming().GetGlobalTimeUs());
        const u64 measured = last_frame - measure_start_frame;
        std::string csv = "frame,ms,compile_ms\n";
        for (std::size_t i = 0; i < frame_times_ms.size(); ++i) {
            csv += fmt::format("{},{:.4f},{:.4f}\n", measure_start_frame + i + 1, frame_times_ms[i],
                               frame_compile_ms[i]);
        }
        FileUtil::WriteStringToFile(true, (out / (api_name + "_frametimes.csv")).string(), csv);
        ReportFrameTimes(api_name, frame_times_ms);
        fmt::print("{}: game {:.2f} fps, speed {:.0f}%, per frame: gpu emulation {:.3f} ms, "
                   "swap {:.3f} ms, process CPU {:.3f} ms\n",
                   api_name, stats.game_fps, stats.emulation_speed * 100.0, stats.time_gpu * 1000.0,
                   stats.time_swap * 1000.0, cpu * 1000.0 / measured);
        if (metal) {
            // The last one or two command buffers may still be running: negligible over
            // thousands of frames.
            fmt::print("{}: Metal GPU busy {:.3f} ms per frame\n", api_name,
                       (Metal::GpuBusySeconds() - gpu_start) * 1000.0 / measured);
            for (std::size_t i = 0; i < COMPILE_STEPS.size(); ++i) {
                const auto now = Metal::GetCompileStepTotals(COMPILE_STEPS[i].first);
                fmt::print("{}: compile {} {} calls, {:.1f} ms total, slowest call (whole run) "
                           "{:.1f} ms\n",
                           api_name, COMPILE_STEPS[i].second, now.count - compile_start[i].count,
                           (now.ns - compile_start[i].ns) * 1e-6, now.max_ns * 1e-6);
            }
            // Frames over 33.3 ms: how much of them is shader/pipeline creation.
            double slow_ms = 0.0;
            double slow_compile_ms = 0.0;
            std::size_t slow = 0;
            for (std::size_t i = 0; i < frame_times_ms.size(); ++i) {
                if (frame_times_ms[i] > 33.3) {
                    ++slow;
                    slow_ms += frame_times_ms[i];
                    slow_compile_ms += frame_compile_ms[i];
                }
            }
            fmt::print("{}: {} frames > 33.3 ms: {:.1f} ms in total, {:.1f} ms of it creating "
                       "shaders and pipelines\n",
                       api_name, slow, slow_ms, slow_compile_ms);
        }
    }
    INFO("final status " << static_cast<u32>(status));
    CHECK(status == Core::System::ResultStatus::Success);
    system.Shutdown();
    Common::Log::Stop();
}
