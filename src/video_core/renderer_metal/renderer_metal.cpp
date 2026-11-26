// Copyright Azahar Emulator Project
// Licensed under GPLv2 or any later version
// Refer to the misc/licenses/gplv2.txt file included.

// STUB (Phase 0). Owner: Agent G.

#include "core/core.h"
#include "video_core/renderer_metal/renderer_metal.h"

namespace Metal {

RendererMetal::RendererMetal(Core::System& system, Pica::PicaCore& pica,
                             Frontend::EmuWindow& window, Frontend::EmuWindow* secondary_window)
    : RendererMetal{system, system.Memory(), pica, system.CustomTexManager(), window,
                    secondary_window} {}

RendererMetal::RendererMetal(Core::System& system, Memory::MemorySystem& memory_,
                             Pica::PicaCore& pica_,
                             VideoCore::CustomTexManager& custom_tex_manager,
                             Frontend::EmuWindow& window, Frontend::EmuWindow* secondary_window)
    : RendererBase{system, window, secondary_window}, memory{memory_}, pica{pica_}, instance{},
      scheduler{instance},
      rasterizer{memory, pica, custom_tex_manager, *this, instance, scheduler} {}

RendererMetal::~RendererMetal() = default;

void RendererMetal::NotifySurfaceChanged(bool) {}

void RendererMetal::SwapBuffers() {
    PresentFrame();
    EndFrame();
}

void RendererMetal::PresentFrame() {}

} // namespace Metal
