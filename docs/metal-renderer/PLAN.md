# Metal renderer: plan and rules

Branch: `metal-renderer`. Private fork, not intended for upstream.

Goal: a native Metal backend (`src/video_core/renderer_metal/`) for Apple Silicon, written in
C++20 + metal-cpp, built test-first. The Software renderer is the reference oracle.

## 1. Oracle

- `SwRenderer::RasterizerSoftware` (CPU, deterministic) is the reference for everything that
  rasterizes. `SwRenderer::SwBlitter` is the reference for Fill / DisplayTransfer / TextureCopy.
- Both the oracle and Metal must leave their result in emulated VRAM in PICA pixel format
  (Metal: after `FlushAll()`). Tests compare VRAM bytes of the color and depth buffers.
- On failure the harness writes `expected.png`, `actual.png` and `diff.png` (lodepng) to
  `build/test-artifacts/<test-name>/`.
- Vulkan/MoltenVK is not used as an oracle.

## 2. Test groups

All tests live in `src/tests/video_core/metal/`, use Catch2, carry the tags `[metal][tN]`, and
SKIP (not fail) when `MTL::CreateSystemDefaultDevice()` returns null.

| Group | Covers | Pass criterion |
|---|---|---|
| T0 harness | SW-vs-SW determinism, VRAM snapshot, image diff, PNG dump | exact |
| T1 infra | device, stream buffer write/readback, scheduler submit + fence wait, 1000 frames without leaks | exact |
| T2 texture formats | 14 PICA texture formats + D16/D24/D24S8 upload/download round trip, res scale 1x/2x/4x | exact vs CPU codec |
| T3 transfer | Fill 16/24/32, DisplayTransfer (format convert, flip, scaling, tiled/linear), TextureCopy with gaps | exact vs SwBlitter |
| T4 shader compile | ~500 seeded random FS configs + sample VS programs: SPIR-V -> MSL -> MTLLibrary | 100% compile |
| T5 rasterization | viewport/scissor/clip/cull, depth funcs, stencil, alpha test, blending, 16 logic ops, write masks, texture sampling, TEV 6 stages, fog, lighting + LUTs, proctex, shadow, strip/fan, indexed/non-indexed | per-case tolerance vs SW |
| T6 cache coherence | CPU overwrite after GPU draw, render-to-texture then sample, partial flush | per-case tolerance vs SW |
| T7 present | offscreen present, dual-screen layouts, `RequestScreenshot` matches framebuffer | per-case tolerance vs SW |
| T8 E2E | CiTrace (extended with LUT state) captured from real games, replayed on SW and Metal | SSIM >= 0.98 |

### Tolerance policy

- Tolerances are declared per test case in the test source (max per-channel delta, max % of
  mismatching pixels). They start strict.
- Only the reviewer (main session) may loosen a tolerance, and only with a comment in the test
  explaining the measured hardware-vs-software difference.

## 3. Phases

```
Phase 0  main session  skeleton + harness + tests T0-T7 + Metal class headers (stubs)
Phase 1  Agent A       infra: instance, scheduler, stream buffer, RAII helpers      -> T1
Phase 2  Agent B || C  B: texture runtime + blit helper (T2, T3) | C: pipeline cache + MSL (T4)
Phase 3  Agent D       core draw path, depth/stencil/blend, cache coherence (T5 core, T6)
         Agent E || F  E: texturing + TEV | F: lighting/fog/proctex/shadow (rest of T5)
         Agent G       renderer + present to CAMetalLayer (T7), parallel with phase 3
Phase 4                CiTrace extension + replay (T8), performance, real games
```

If E and F conflict heavily on shader/uniform code they run sequentially instead.

## 4. File ownership

| Owner | Files under `src/video_core/renderer_metal/` |
|---|---|
| Phase 0 | `mtl_common.h`, all headers (initial declarations), CMake, `video_core.cpp` factory |
| A | `mtl_instance.*`, `mtl_scheduler.*`, `mtl_stream_buffer.*`, `mtl_resource.*` |
| B | `mtl_texture_runtime.*`, `mtl_blit_helper.*`, `pica_to_mtl.h` (formats) |
| C | `mtl_pipeline_cache.*`, `mtl_shader_util.*` |
| D | `mtl_rasterizer.*`, `mtl_rasterizer_cache.cpp` |
| E / F | `mtl_rasterizer.*` (their feature sections), shader generator adjustments |
| G | `renderer_metal.*`, `mtl_present.*`, Metal host shaders |

An agent may change a header owned by someone else only when unavoidable, and must say so in
its report.

## 5. Rules for agents

1. Work in your own git worktree. Touch only files you own (section 4).
2. **Never modify anything under `src/tests/`, tolerances, or reference images.** If you
   believe a test is wrong, stop and report why. Do not work around it.
3. Done means: your group's tests pass, and the full existing suite still passes. Paste the
   test output in your report.
4. No new third-party dependencies without asking.
5. Follow the code style of the surrounding Vulkan backend (naming, namespaces, clang-format).

## 6. Review gate (main session, per agent)

1. Re-run the tests independently; do not trust the report alone.
2. Review the diff: correctness, resource lifetime (retain/release, autorelease pools),
   synchronization, cases the tests do not cover.
3. Merge into `metal-renderer`, run the full suite again.

## 7. Build and run

```sh
# fresh worktree only:
git submodule update --init --recursive --jobs 8

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DENABLE_QT=OFF -DENABLE_METAL=ON -DENABLE_TESTS=ON -DENABLE_ROOM=OFF
ninja -C build tests

# Always run tests from the build directory, with a timeout (a hang must not block you):
cd build
perl -e 'alarm 600; exec @ARGV' ./bin/Release/tests "[t1]"      # your group
perl -e 'alarm 900; exec @ARGV' ./bin/Release/tests "~[metal]"  # existing suite
```

Failure images land in `build/test-artifacts/<test>/`.

## 8. Status and notes

Phase 0 deliverables (done):
- `GraphicsAPI::Metal`, `ENABLE_METAL` (requires `ENABLE_VULKAN`, reuses its SPIR-V generators),
  metal-cpp (downloaded at configure time, SHA-256 pinned), SPIRV-Cross submodule.
- `src/video_core/renderer_metal/`: headers for every component and stub implementations.
  `RasterizerMetal` already forwards Flush/Invalidate/Accelerate{Fill,DisplayTransfer,TextureCopy}
  to the `RasterizerCache`, exactly like the Vulkan backend. Drawing is a stub.
- Test hooks: `RasterizerMetal::GetResCache()`, `MetalTest::Backend::CacheSurface()`.
- Harness + T0 (passing), T1, T2, T3, T4 (failing against stubs, as intended).
- Fixed a pre-existing lost-wakeup hang in `Common::StatefulThreadWorker` destruction (libc++
  `condition_variable_any` stop callback notifies without the queue mutex). It made destroying
  a `RasterizerSoftware` hang intermittently.

Phase 0, second batch (done):
- T5 core (`t5_raster_core.cpp`, tag `[t5core]`): formats, viewport, scissor, culling, clip
  plane, depth funcs x formats, W-buffer, depth range, stencil actions/funcs/masks, alpha test,
  blending, 16 logic ops, write masks, write-permission registers, many draws, render target
  switches, upscaled rendering, CPU writes between draws.
- T5 pipeline (`t5_pipeline.cpp`, tag `[t5pipe]`): full PICA draws through
  `PicaCore::DrawArrays` (list/strip/fan, u8/u16 indices, vertex offset, matrix VS + uniforms,
  program changes, ~4 MB of vertex data). On Metal every draw must go through
  `AccelerateDrawBatch` (`RasterizerMetal::GetAcceleratedDrawCount()`).
- T6 (`t6_cache_coherence.cpp`): fill-then-draw, render -> display transfer, partial flush,
  CPU writes, format aliasing; `[tex]` cases need texture unit 0 sampling.
- T7 (`t7_present.cpp`): screenshots through `RendererMetal::PresentFrame()` (contract in
  `renderer_metal.h`): both screens, formats, upscaled layouts, swapped screens, double
  buffering, LCD color fill, GPU-resident frame via AccelerateDisplay, 300 frames.
- `METAL_TEST_ORACLE_ONLY=1` runs the software backend twice instead of software + Metal and
  dumps the oracle images: use it to review new scenarios (all T5/T6 scenarios were reviewed
  this way).

- T5 texturing/TEV (`t5_texturing.cpp`, tag `[t5tex]`, agent E): nearest sampling of all 14
  formats, wrap modes/border, units 1-2, projective and cube textures vs the software
  rasterizer; bilinear and mipmaps vs a CPU model (the software rasterizer does not filter),
  itself validated by a `[t0]` case; TEV ops one by one and 512 random 6-stage configs.
- T5 lighting/fog/proctex/shadow (`t5_lighting_fx.cpp`, tags `[t5light]`, `[t5fog]`,
  `[t5proctex]`, `[t5shadow]`, agent F). Gas mode is not covered (no software reference).
- Tolerances of TEV/lighting/proctex are starting values; measure on the first implementation
  and adjust (with a comment) where float GPU math legitimately differs.

Still to be written by the main session before the corresponding phase starts:
- T8 (CiTrace extension + replay): phase 4.

Transfer acceleration expectations in T3 follow the Vulkan backend's behaviour as read from
`rasterizer_cache.h`. If an agent finds a case where acceleration is impossible by design, it
reports it instead of working around the assertion.

Phases 1-2 (done, merged and independently re-verified, including under the Metal validation
layer):
- A: instance, scheduler, stream buffer (T1).
- C: SPIR-V -> MSL via SPIRV-Cross, pipeline cache (T4). Binding mapping in `ShaderBinding`;
  Metal needs a y-flipped viewport and fan -> list conversion; CopyInverted generated as
  `1 - color` for Metal only.
- B: texture runtime and blit helper (T2, T3). MSAA resolve is not implemented; reinterpretation
  is not covered by T2/T3.
- Test fixes found by the agents: `CHECK_BYTES_EQUAL` (Catch2 crashed stringifying large
  buffers), T3 5-bit tolerance 9, T1 encoder identity test retains the first encoder.

Phase 3, D and G (done, merged, re-verified including under the Metal validation layer):
- D: hardware draw path. The output merger runs in the fragment shader (framebuffer fetch,
  integer blending and logic ops, truncation to the color/depth format) and vertices are snapped
  to the PICA 1/16 pixel grid, both Metal-only. All fragment shaders except shadow rendering take
  the GLSL generator path.
- G: presenter and `AccelerateDisplay`. The CAMetalLayer path and the stereo modes are untested.
- Oracle limits found (see test comments): the software rasterizer ignores the framebuffer flip
  bit, its fill-rule bias moves D24 depth by up to ~31 LSB, and values at exactly x.5 round
  either way.

Phase 3, E and F (done, merged): all `[metal]` tests pass (115 cases), also under the Metal
validation layer; the existing suite is unchanged (63 passed, 5 skipped).
- E: texturing, wrap/border emulation, integer TEV combiners, feedback loops (sampled copy).
- F: lighting, fog, procedural texture LUTs, shadow rendering and sampling.
- More oracle limits: the software rasterizer truncates negative texel coordinates toward zero
  (the Metal renderer floors, like the GL/Vulkan backends; real hardware behaviour unverified)
  and samples shadow maps without PCF.

Known gaps, not covered by tests: CAMetalLayer presentation with a real window, stereo modes,
custom normal maps, feedback loops, ShadowCube, MSAA (draws single sampled), gas mode. A rare
case can overwrite LUT data before the GPU reads it (vertex upload submitting the command
buffer after the LUT upload).

Phase 4 (in progress):
- Qt: Metal is selectable. Build used here (Homebrew FFmpeg headers shadow the bundled fmt and
  OpenSSL, hence the two OFF flags):
  `cmake -S . -B build-qt -G Ninja -DCMAKE_BUILD_TYPE=Release -DENABLE_QT=ON
  -DENABLE_METAL=ON -DENABLE_FFMPEG=OFF -DENABLE_WEB_SERVICE=OFF` then
  `cmake --build build-qt --target citra_meta`.
- `t8_game_run.cpp`: hidden tool that boots a game headless, presses A, dumps the LCDs at fixed
  frames and times them (environment variables in the file header). Runs are reproducible
  (`deterministic_async_operations`), so the same backend gives identical images.
- Fixed with it: uninitialized `ShaderSetup::uniforms` (upstream code) made some sessions show
  only the clear color. When something is intermittent, run with `MallocScribble=1`.
- Observed: shader compilation causes stalls of up to ~1.4 s the first time (up to ~125 ms with
  a warm macOS shader cache). Not addressed yet.
- The same bug had stalled the software renderer at about frame 2700 of a run; fixed.
- Pokemon Ultra Sun, first 5400 frames (title to name entry), Metal vs software, 18 frames in
  lockstep: same scenes and text. Most differences are texture filtering (with
  `METAL_GAME_NEAREST=1`, pixels differing by more than 16/255 are under 0.4% on 16 of 18 frames).
- OPEN: frame 2400, the Poke Ball held by the professor is red on Metal and pale pink on software
  (G/B about 80 higher; filtering does not change it). Not yet traced to a draw call; which one
  is right is unverified. Frame 300 (title screen) also keeps 1.1% differing pixels.
- Performance vs Vulkan (`BENCHMARK.md`, `bench.sh`): close at 1x/2x, Metal 31% slower at 4x,
  longer worst frames (90 ms vs 40 ms). Causes not investigated.
- Open: CiTrace replay (T8) not started.
- Causes of the 4x gap measured (2026-12-01, `BENCHMARK.md`): fragment shader cost of the
  integer TEV, the integer output merger and disabled fast math.
- Done (2026-12-09): exact fp32 TEV combiners and output merger, fast math (relaxed) for
  fragment shaders with depth kept bit-identical, new exact blending test `[t5blend]`. 4x: +25%,
  Metal 10% behind Vulkan (was 28%) in the same session; game frames unchanged bit for bit.
  A/B in one binary with `AZAHAR_MTL_EXP_INT_MERGE=1` / `AZAHAR_MTL_EXP_PRECISE_MATH=1`
  (`ab_exact.sh`).
- Next (planned): parallel/asynchronous shader compilation (worker pool, VS and FS together,
  asynchronous `newLibrary`/`newRenderPipelineState`); deferred encoding on a recording thread
  with pipeline futures; fewer front-end steps (MSL directly from the generator or function
  constants for the merger fields); memoryless scratch depth.
- Done (2026-12-09): asynchronous presentation (present thread, frame pool, `[t7win]`). 4x
  424-428 fps against 432-434 for Vulkan.
- Done (2026-12-09): fragment and vertex shaders written as MSL by the generators. This removes
  glslang and SPIRV-Cross (about 5 ms per shader). The DPH decompiler bug is fixed.
  - 4x: Metal 472-475 fps against 464-469 for Vulkan.
  - Worst frame 38 ms against 41-43 ms for Vulkan.
  - Shadow rendering fragment shaders still use glslang.
  - A/B with `AZAHAR_MTL_EXP_GLSLANG=1`.
- Done (2026-12-09): compile workers (step 4) and deferred encoding on a recording thread
  (step 5), `[t9]`. Cold cache 1x: 404-407 fps, worst frame 527-531 ms, against 294-295 fps and
  941-950 ms for Vulkan. Warm 4x unchanged (GPU bound), images identical. A/B with
  `AZAHAR_MTL_EXP_SYNC_RECORD=1` (`BENCHMARK.md`).
- Qt smoke test (2026-12-09, after compile workers and deferred encoding):
  - Setup: Pokemon Ultra Sun on Metal with asynchronous presentation, redirected XDG dirs.
  - The game boots.
  - `sample` shows the MetalRecord thread encoding draws and committing.
  - It shows 5 + 5 compile workers.
  - It shows the present threads calling `nextDrawable`/`presentDrawable`.
  - Not checked visually: the session has no screen recording permission.

## TODO from the independent review (2026-12-09)

Source: `REVIEW-2026-12-09.md`, an Antigravity/Gemini review of `1cffd94d4..metal-renderer`. It
reproduced every claimed test, image and benchmark result. Items 1 and 2 were confirmed by
reading the code. Write the tests first, as usual.

Status (2026-12-09, second session):
- Done: 1 (`[t7shutdown]`), 2 (`[t10]`, both cases failed before the fix), 4, 10.
- 3: test written (`Blending reads the destination alpha of 16-bit formats`, `[t5core]`). It only
  exercises the fallback once `AZAHAR_MTL_TEST_NO_PACKED16=1` makes `TextureRuntime` use the
  RGBA8 fallback; that knob and the fix are still to do.
- 5-9 and 11: open.

1. MAJOR: `PresentWindow::~PresentWindow` can hang (`mtl_present.cpp:91-96`).
   - Cause: `request_stop()` then `join()`. The stop callback of `Common::CondvarWait`
     notifies without `queue_mutex`, so the wakeup can be lost.
   - Fix as in `StatefulThreadWorker` (`thread_worker.h:79-91`): after `request_stop()`, lock
     and unlock `queue_mutex`, then `frame_cv.notify_all()`.
   - Test: destroy an idle or 1-frame `PresentWindow` in a tight loop.
2. MAJOR (pre-existing): stream buffer wrap in the middle of `RasterizerMetal::Draw`
   (`mtl_rasterizer.cpp:269-290, 686-806`).
   - Cause: up to three `stream_buffer.Map()` per draw (vertex arrays, fixed attributes,
     indices), plus the LUT buffers. A wrap in a later `Map()` flushes the tick before the draw
     is recorded. It can overwrite the vertex data just written, and it leaves earlier uploads
     guarded by a completed tick.
   - Fix: one `Map()` for vertex arrays + fixed attributes + indices. Redo the LUT syncs if
     `CurrentTick()` changed.
   - Test: a stress test that forces a wrap in the middle of a draw.
3. Minor: RGB565 does not read back alpha 255 on GPUs without packed 16-bit formats.
   - Where: `glsl_fs_shader_gen.cpp:1439`, also in the integer merger. Treat `RGB565` like
     `RGB8`. Affects Intel/AMD Macs (the RGBA8 fallback).
4. Minor, tests: `[t9]`.
   - `ScopedCompileDelay` must restore the previous value of the variable, not unset it.
   - Derive the concurrency bound from the number of shader workers (fails on 4 cores or
     fewer).
5. Minor: `AccountGpuTime` loses intervals when completion handlers run out of order. Keep raw
   intervals and merge them on query. Affects benchmark numbers only.
6. Minor: `PipelineCache::profile` is read and written without a lock. Lock it, or narrow the
   thread-safety comment in the header.
7. Minor: present copy (`mtl_present.cpp:36-38, 280-286`).
   - Compare the drawable size as CGFloat.
   - Clamp or sample when the drawable size differs from the frame (live resize).
8. Nit: `PresentWindow` keeps references to a detached layer (`configured_layer`,
   `Frame::layer`).
9. Nit: on macOS 13/14, fragment shaders use full fast math, without the Inf/NaN guarantees.
   Use precise math there unless `AZAHAR_MTL_EXP_FAST_MATH=1` is set.
10. Docs:
    - BENCHMARK.md still says shadow rendering uses sirit (also the comment at
      `t4_shader_compile.cpp:425`).
    - The Result section at the top stops at the fp32 step.
    - "Shader creation is synchronous" in the open questions is out of date.
11. Test gaps: see section 4 of the review.
    - DPHI, negate, sanitize_mul.
    - Flow ops with negated references, CALLC/CALLU, MADI/SGEI/SLTI.
    - Asynchronous vertex shader compilation; error paths; destruction with a backlog.
    - Surface eviction while draws are queued.
    - Concurrent shadow rendering compiles.
