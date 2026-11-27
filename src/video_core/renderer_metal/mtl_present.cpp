// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

#include <objc/message.h>
#include <objc/runtime.h>
#include "common/logging/log.h"
#include "common/settings.h"
#include "core/frontend/emu_window.h"
#include "video_core/renderer_metal/mtl_instance.h"
#include "video_core/renderer_metal/mtl_present.h"
#include "video_core/renderer_metal/mtl_scheduler.h"

namespace Metal {

namespace {

/// CAMetalLayer.displaySyncEnabled is not wrapped by metal-cpp.
void SetDisplaySyncEnabled(CA::MetalLayer* layer, bool enabled) {
    static const SEL selector = sel_registerName("setDisplaySyncEnabled:");
    if (!class_respondsToSelector(object_getClass(reinterpret_cast<id>(layer)), selector)) {
        return;
    }
    reinterpret_cast<void (*)(void*, SEL, BOOL)>(objc_msgSend)(layer, selector,
                                                               enabled ? YES : NO);
}

} // Anonymous namespace

PresentWindow::PresentWindow(Frontend::EmuWindow& window_, const Instance& instance_,
                             Scheduler& scheduler_)
    : window{window_}, instance{instance_}, scheduler{scheduler_} {
    UpdateSurface();
}

PresentWindow::~PresentWindow() {
    AutoreleasePool pool;
    layer.reset();
}

bool PresentWindow::HasSurface() noexcept {
    if (surface_changed.load(std::memory_order_acquire)) {
        UpdateSurface();
    }
    return layer.get() != nullptr;
}

void PresentWindow::UpdateSurface() {
    surface_changed.store(false, std::memory_order_release);
    AutoreleasePool pool;
    auto* surface = static_cast<CA::MetalLayer*>(window.GetWindowInfo().render_surface);
    if (surface != layer.get()) {
        layer = surface ? Retain(surface) : Ref<CA::MetalLayer>{};
        if (layer) {
            LOG_INFO(Render, "Presenting to CAMetalLayer {}", fmt::ptr(surface));
        }
    }
    if (!layer) {
        return;
    }
    layer->setDevice(instance.GetDevice());
    layer->setPixelFormat(FORMAT);
    layer->setFramebufferOnly(true);
    vsync = Settings::values.use_vsync.GetValue();
    SetDisplaySyncEnabled(layer.get(), vsync);
}

CA::MetalDrawable* PresentWindow::AcquireDrawable(u32 width, u32 height) {
    if (!HasSurface() || width == 0 || height == 0) {
        return nullptr;
    }
    if (const bool want_vsync = Settings::values.use_vsync.GetValue(); want_vsync != vsync) {
        vsync = want_vsync;
        SetDisplaySyncEnabled(layer.get(), vsync);
    }
    const CGSize size = layer->drawableSize();
    if (static_cast<u32>(size.width) != width || static_cast<u32>(size.height) != height) {
        layer->setDrawableSize(CGSize{static_cast<CGFloat>(width), static_cast<CGFloat>(height)});
    }
    CA::MetalDrawable* drawable = layer->nextDrawable();
    if (!drawable) {
        LOG_WARNING(Render, "CAMetalLayer did not return a drawable");
    }
    return drawable;
}

void PresentWindow::Present(CA::MetalDrawable* drawable) {
    scheduler.GetCommandBuffer()->presentDrawable(drawable);
}

} // namespace Metal
