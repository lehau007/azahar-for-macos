# Metal vs Vulkan (MoltenVK) performance

## Result

Measured 2026-11-27 on an Apple M1 Pro, Pokemon Ultra Sun, frames 300-5400 (title screen to name
entry).

- At 1x and 2x internal resolution the throughput is close: Metal is 2-3% slower.
- At 4x Metal is **31% slower** than Vulkan.
- Metal uses 10-16% less process CPU time per frame.
- Metal has the longer worst frames: about 90 ms against 40 ms.
- At normal play speed (4x) both backends run at full speed. One of the two Vulkan runs had three
  stalls over 100 ms (98% speed).

The causes were measured on 2026-12-01, see [Causes](#causes-measured-2026-12-01):

- The 4x gap comes from the cost of the Metal fragment shaders on the GPU. Three accuracy
  features account for almost all of it: integer TEV combiners, the output merger in the shader,
  and fast math being off. With all three disabled Metal is within 1.4% of Vulkan at 4x.
- With a warm macOS shader cache, the longest Metal frames are GLSL to MSL translation
  (glslang + SPIRV-Cross). Vulkan does not use glslang for fragment shaders.
- With a cold cache both backends stall for over a second. The time goes to Apple's shader
  compiler, not to the emulator.

Optimized on 2026-12-09, see [Exact fp32 combiners and merger](#exact-fp32-combiners-and-merger-2026-12-09):

- The integer TEV combiners and output merger now do the same math with integer-valued fp32
  numbers, and fragment shaders use fast math (relaxed mode). The results are unchanged bit for
  bit (exact tests and 18 game frames at 1x and 4x).
- At 4x the Metal GPU time per frame drops from 2.71 ms to 1.70 ms and the frame rate rises by
  25%. Metal is now 10% slower than Vulkan at 4x, against 28% slower in the same session before.

Later the same day (each step has its own section below):

- [Asynchronous presentation](#asynchronous-presentation-2026-12-09): a present thread acquires
  the drawable and copies the frame. 4x: 424-428 fps against 432-434 for Vulkan.
- [MSL written directly by the generators](#msl-written-directly-by-the-generators-2026-12-09):
  no glslang and SPIRV-Cross for most shaders. Warm 4x: Metal is ahead of Vulkan (472-475 fps
  against 465-469), with a lower p99.9 and worst frame.
- [Compile workers and deferred encoding](#compile-workers-and-deferred-encoding-2026-12-09):
  shaders and pipelines compile on worker threads, a recording thread encodes. Warm 4x:
  521 fps against 503-508 for Vulkan. Cold cache, 1x: worst frame 239-242 ms against 941-950 ms
  for Vulkan.

## Unthrottled (median of 3 runs)

A frame is one emulated LCD VBlank (60 per second at 100% speed; this game renders every second
one).

| Scale | Backend | fps | p99 ms | p99.9 ms | max ms | CPU ms/frame |
|---|---|---:|---:|---:|---:|---:|
| 1x | Metal | 536.9 | 6.58 | 27.65 | 90.2 | 1.04 |
| 1x | Vulkan | 546.4 | 5.70 | 18.13 | 40.9 | 1.24 |
| 2x | Metal | 524.6 | 6.85 | 27.90 | 90.2 | 1.20 |
| 2x | Vulkan | 539.7 | 6.04 | 18.14 | 39.9 | 1.38 |
| 4x | Metal | 345.5 | 7.71 | 28.50 | 90.7 | 1.71 |
| 4x | Vulkan | 503.6 | 5.34 | 19.50 | 41.0 | 1.92 |

The fps of the three runs differ by less than 3%.

## Normal play speed, 4x (2 runs each)

| Backend | speed | CPU ms/frame | frames > 33.3 ms | frames > 100 ms | max ms |
|---|---|---|---|---|---|
| Metal | 100%, 100% | 1.48, 1.47 | 3, 3 | 0, 0 | 92.0, 90.5 |
| Vulkan | 100%, 98% | 1.69, 1.64 | 3, 8 | 0, 3 | 39.7, 922.1 |

## Method

- `docs/metal-renderer/bench.sh` (needs `METAL_GAME_ROM`; `LIMIT=100 SCALES=4 REPS=2` gives the
  second table). It drives the hidden test "Run a game headless" with `METAL_GAME_BENCH=1`.
- Same emulated work on both backends: deterministic async operations, fixed clock, scripted A
  button.
- Every frame is presented to a real 800x960 window. A `CAMetalLayer` without a window limits
  presents to the display refresh rate (about 120 fps here), so it cannot be used.
- Default graphics settings, except vsync off and disk shader cache off.
- No screenshots or readbacks while measuring.

## Limits

- Only the start of one game. No overworld or battle scenes.
- The harness is not the Qt frontend.
- No GPU time is measured in these tables, only frame times and process CPU time. (The cause
  measurements below report Metal GPU time.)
- These runs did not control the macOS shader cache. The discarded "cold" runs were not cold:
  `bench.sh` never cleared the cache, and development runs had already filled it with the Metal
  shaders. See [Cold and warm shader cache](#cold-and-warm-shader-cache).
- The IDE was indexing during part of the run (load average 8 at the start, 3-4 later).
- Image equality between the backends was only checked by eye, at 1x, frame 1500.

## Causes (measured 2026-12-01)

Same machine, game and harness. The runner now also reports:

- Metal GPU busy time per frame: the union of the GPU start/end times of the command buffers
  (`Metal::GpuBusySeconds`, `mtl_scheduler.cpp`). Vulkan has no equivalent here.
- Time spent creating shaders and pipelines, per step (`Metal::CompileTimer`,
  `mtl_shader_util.cpp`), and per frame in the frame time CSV.

### Experiment toggles

Environment variables, read once per process, off by default. Defined in
`src/video_core/shader/generator/metal_experiment.h`. Each one gives up accuracy that the default
renderer keeps. They exist only for these measurements, and images with them on were not
checked.

| Variable | Effect |
|---|---|
| `AZAHAR_MTL_EXP_FAST_MATH=1` | Every MSL shader, vertex shaders included, compiled with `fastMathEnabled`. MoltenVK 1.4.1 enables it by default (`MVK_CONFIG_FAST_MATH_ENABLED=2`). Before 2026-12-09 fast math was off by default; since then fragment shaders use relaxed fast math by default. |
| `AZAHAR_MTL_EXP_FIXED_MERGER=1` | Fixed-function blending, as in Vulkan, instead of `WriteMetalOutputMerger`. No framebuffer fetch, no depth truncation in the shader. Logic ops other than Clear/Set/Copy/CopyInverted/NoOp are not emulated. |
| `AZAHAR_MTL_EXP_FLOAT_TEV=1` | Float TEV combiners, as in OpenGL/Vulkan, instead of the exact `AppendMetalCombiner`. Not exact. |
| `AZAHAR_MTL_EXP_MAX_CONCURRENT=1` | `MTLDevice.shouldMaximizeConcurrentCompilation`. The Vulkan backend sets the MoltenVK equivalent. |
| `AZAHAR_MTL_EXP_INT_MERGE=1` | Added 2026-12-09. The previous int32 implementation of the exact TEV combiners and output merger (`AppendMetalIntegerCombiner`, `WriteMetalIntegerOutputMerger`), which also always reads the destination when blending. Exact. |
| `AZAHAR_MTL_EXP_PRECISE_MATH=1` | Added 2026-12-09. Fragment shaders compiled without fast math, as before 2026-12-09. |

The measurements of 2026-12-01 below were taken before 2026-12-09, with the int32 TEV and
merger and without fast math as the default.

### 4x throughput (median of 3 runs, warm cache)

`docs/metal-renderer/experiments.sh`. Frames 300-5400. One discarded run per configuration first,
because a toggle changes the MSL source and its first run misses the macOS shader cache.

| Configuration | fps | vs. default | GPU busy ms/frame | CPU ms/frame | p99.9 ms |
|---|---:|---:|---:|---:|---:|
| Metal, default | 324.6 | | 2.61 | 2.02 | 25.6 |
| Metal, fast math | 415.0 | +28% | 2.01 | 1.93 | 26.6 |
| Metal, fixed-function merger | 443.7 | +37% | 1.90 | 1.86 | 23.5 |
| Metal, float TEV | 411.0 | +27% | 2.06 | 1.89 | 25.4 |
| Metal, all three | 497.4 | +53% | 1.36 | 1.81 | 21.3 |
| Vulkan | 504.3 | +55% | | 1.91 | 16.1 |

- The three runs of a configuration are within 3%, except one fixed-merger run (411 fps against
  444 for the other two).
- The default Metal result (324.6 fps) is 6% below the 2026-11-27 measurement (345.5 fps); Vulkan
  is unchanged (504.3 against 503.6). The comparison above only uses runs of the same session.
- In the default configuration the GPU is busy for 2.61 ms of a 3.08 ms frame. With all three
  toggles it drops to 1.36 ms, and Metal comes within 1.4% of Vulkan's frame rate with less CPU
  time.
- So the 4x gap is fragment shader cost on the GPU, not CPU overhead. The CPU-side differences
  (no worker thread for command recording, per-draw descriptor and uniform setup) do not limit
  throughput at 4x.

### Cold and warm shader cache

`docs/metal-renderer/cold_cache.sh`, 1x, frames 1-5400 (no warm-up excluded), 2 pairs per
configuration. Before every cold run the script deletes
`$(getconf DARWIN_USER_CACHE_DIR)com.apple.metal`. That is the macOS Metal shader cache shared by
all unbundled programs of the user, and both backends use it. The warm run follows directly.

| Run | fps | max ms | frames > 33.3 ms | frames > 100 ms | p99.9 ms |
|---|---:|---:|---:|---:|---:|
| Metal, cold | 309.3, 311.1 | 1343, 1320 | 25, 25 | 14, 13 | 321, 312 |
| Metal + max concurrent, cold | 290.7, 310.6 | 1334, 1323 | 25, 25 | 13, 13 | 314, 312 |
| Vulkan, cold | 285.9, 285.9 | 1029, 1029 | 25, 25 | 23, 23 | 472, 471 |
| Metal, warm | 511.3, 509.1 | 75.0, 73.9 | 4, 4 | 0, 0 | 29.1, 30.8 |
| Metal + max concurrent, warm | 510.3, 512.5 | 73.6, 74.2 | 4, 4 | 0, 0 | 26.2, 28.9 |
| Vulkan, warm | 534.8, 534.5 | 42.3, 43.4 | 2, 1 | 0, 0 | 21.2, 21.3 |

Time spent creating Metal shaders and pipelines, whole run (first pair; 87 shaders, 83
pipelines):

| Step | Cold | Warm |
|---|---:|---:|
| glslang (GLSL to SPIR-V) | 200 ms | 197 ms |
| SPIRV-Cross (SPIR-V to MSL) | 147 ms | 148 ms |
| `newLibrary` (MSL compile or cache lookup) | 3130 ms | 6 ms |
| `newRenderPipelineState` | 3422 ms | 12 ms |

- Cold: both backends stall for over a second. Metal has the longer worst frame, Vulkan has more
  frames over 100 ms and the lower overall frame rate. In the 25 Metal frames over 33.3 ms,
  6895 ms of 7070 ms is shader and pipeline creation, almost all of it in Apple's compiler.
- Warm: Apple's compiler steps drop to 17 ms in total. Only glslang and SPIRV-Cross remain.
  The slowest Metal frame is frame 1068 in every run: 75 ms, of which 70 ms is shader creation.
  The next one is frame 2446 (52-57 ms, 46-50 ms creation). Vulkan takes 34 ms and 27 ms on those
  frames: its fragment shaders come from the sirit SPIR-V generator, without glslang.
- Frames 56 and 856 take 31-42 ms on both backends without any shader creation: the cause is
  outside the renderer backend.
- `shouldMaximizeConcurrentCompilation` changes nothing. Shaders are compiled one at a time on
  the emulation thread, so there is no concurrency for it to use.

## Exact fp32 combiners and merger (2026-12-09)

### Change

- `AppendMetalCombiner` and `WriteMetalOutputMerger` compute the PICA 8-bit math with
  integer-valued fp32 numbers instead of int32. Products and sums are integers below 2^24, exact
  in fp32 in any order. The truncating division by 255 of an integer 0 <= x <= 130050 is
  `floor(x * (1.0 / 255.0) + 0.5 / 255.0)`. That form was checked exhaustively, on the CPU and on
  the GPU in every Metal math mode, and it stays exact with reassociation and FMA contraction.
  Only the bitwise logic ops still use `uint`.
- The merger skips the framebuffer fetch when the blend result cannot depend on the
  destination (both destination factors Zero, no source factor that reads the destination).
- Fragment shaders are compiled with fast math: `MTLMathModeRelaxed` with fast math functions on
  macOS 15+, `fastMathEnabled` before. Relaxed keeps Inf and NaN semantics. Vertex shaders stay
  precise.
- Depth stays bit-identical to the precise build and the same in every shader:
  - The depth is computed with an explicit `fma()`.
  - The W-buffer and D16 divisions go through a helper whose body becomes `precise::divide`
    (`GLSL::MetalPreciseDivide`). A shader where the helper did not survive translation is
    compiled precise.
  - D24 writes the float that follows `q * 2^-24`, which is the correctly rounded
    `q / (2^24 - 1)` for every q.
  - Shadow rendering shaders also go through glslang and SPIRV-Cross (the sirit generator is
    not used by Metal), so the same rule applies to them.
- New test `Blending of flat colors is exact` (`[t5blend]`): 1280 random blend configurations
  in 5 color formats over random destination bits, compared exactly. The older blend test uses
  gradients and a tolerance, so it cannot catch a one-LSB error. The new test fails with
  `AZAHAR_MTL_EXP_FIXED_MERGER=1`.

### Exactness

- All 116 `[metal]` test cases pass with the default, with `AZAHAR_MTL_EXP_INT_MERGE=1` and with
  `AZAHAR_MTL_EXP_PRECISE_MATH=1`, with unchanged tolerances.
- Pokemon Ultra Sun, LCD screenshots every 300 frames up to 5400:
  - At 1x, all 18 are byte-identical between the int32 implementation, the fp32 one without
    fast math and the fp32 one with fast math.
  - At 4x, all 18 LCD screenshots and all 17 present screenshots are identical between int32
    and fp32 with fast math. These screenshots are 400x480, not the full upscaled image.

### 4x throughput (median of 3 runs, warm cache)

`docs/metal-renderer/ab_exact.sh`, same harness and frames as above. One discarded run per
configuration first, then the configurations interleaved.

| Configuration | fps | vs. int32 | GPU busy ms/frame | CPU ms/frame | p99.9 ms | max ms |
|---|---:|---:|---:|---:|---:|---:|
| Metal, int32 (`INT_MERGE=1 PRECISE_MATH=1`, the old default) | 307.1 | | 2.71 | 1.94 | 30.8 | 98.1 |
| Metal, fp32, no fast math (`PRECISE_MATH=1`) | 370.8 | +21% | 1.95 | 1.84 | 31.3 | 93.9 |
| Metal, fp32 + fast math (new default) | 384.7 | +25% | 1.70 | 1.82 | 31.6 | 95.5 |
| Vulkan | 427.3 | +39% | | 1.94 | 19.9 | 44.8 |

- All columns but fps are those of the median run.
- The machine was busier than on 2026-12-01 (load average 4-5): Vulkan reaches 427 fps instead
  of 504. Only compare rows of this table with each other.
- The gap to Vulkan drops from 28% to 10%. With fast math the GPU is busy for 1.70 ms of a
  2.60 ms frame, so 4x is no longer clearly GPU-bound.
- The worst frames do not change: about 95 ms against 45 ms for Vulkan, from synchronous shader
  creation (glslang and SPIRV-Cross, see above).

## Asynchronous presentation (2026-12-09)

After the fp32 change, the main remaining cost was on the CPU. `swap` waited for
`nextDrawable` and then for the copy into the drawable, on the emulation thread.

`mtl_present.cpp` now works like Vulkan's `vk_present_window`:
- A pool of render frames, sized by the layer's `maximumDrawableCount` (clamped to 2..3).
- A FIFO of frames to present.
- A present thread that gets the drawable and copies the frame into it with a fullscreen
  triangle. The layer stays `framebufferOnly`.

Ordering with the frame's rendering comes from Metal hazard tracking on the same command queue,
in enqueue order. `[t7win]` tests cover latest/every frame, exact screenshots, resize, a new
layer, destruction with queued frames and the overlap itself.

Same harness, median runs, same session:

| Scale | Metal before | Metal async | Vulkan |
|---|---:|---:|---:|
| 4x | 384.7 fps | 424-428 fps | 432-434 fps |
| 1x | | 396-398 fps | 399-403 fps |

## MSL written directly by the generators (2026-12-09)

### Change

Fragment and vertex shaders used to go through GLSL, then glslang (SPIR-V), then SPIRV-Cross
(MSL), then `newLibrary`. This ran synchronously on the emulation thread. Measured costs per
shader:

| Step | Cost per shader |
|---|---:|
| glslang | about 2.6 ms (slowest call 48-50 ms) |
| SPIRV-Cross | about 2.3 ms |
| `newLibrary`, warm cache | 0.07-0.09 ms |

The GLSL generators now write MSL when the profile is Metal:
- `glsl_fs_shader_gen` (FragmentModule), `glsl_shader_gen` and the PICA decompiler keep their
  statements.
- A prelude (`msl_prelude.cpp`) defines the GLSL names with the code SPIRV-Cross emitted for
  them.
- The shader body is wrapped in a struct, so its functions see the resources and registers as
  members.
- `main0` declares the same interface, resource indices and uniform layouts as the old path.
  `static_assert` checks the uniform block sizes.

Two cases keep the old path:
- Shadow rendering fragment shaders (image atomics).
- Every shader when `AZAHAR_MTL_EXP_GLSLANG=1` is set, for A/B.

The GLSL of the OpenGL and Vulkan backends is unchanged, apart from the DPH fix below. This was
checked by hashing the 2,813 fragment and 252 vertex shaders generated by the `[metal]` tests.

Fixed with it: the decompiler emitted DPH/DPHI as DP4. The interpreter replaces src1.w by 1.
This affected every backend; it is found by `[t5vs]` dot_products.

### Exactness

Pokemon Ultra Sun, `ab_exact.sh MODE=shots CONFIGS="new glslang"`, at 1x and 4x. All 35
screenshots per scale (18 LCD, 17 present) are byte-identical between the two paths.

### 4x, warm cache (2 runs each, interleaved)

`ab_exact.sh MODE=bench SCALE=4 REPS=2 CONFIGS="new glslang vulkan"`.

| | Metal, direct MSL | Metal, glslang + SPIRV-Cross | Vulkan |
|---|---:|---:|---:|
| fps | 472.0 / 474.7 | 460.6 / 455.4 | 469.1 / 464.5 |
| p99.9 ms | 15.3 / 13.7 | 30.3 / 29.7 | 19.2 / 19.6 |
| max ms | 38.1 / 38.8 | 91.9 / 91.8 | 40.8 / 42.6 |
| frames > 20 ms | 3 / 2 | 11 / 10 | 5 / 5 |
| shader creation, 66 shaders | 4.5-4.8 ms | about 325 ms | |

- Metal is now ahead of Vulkan in throughput, p99.9 and worst frame.
- The remaining frames over 33 ms (1-2 per run) include no shader or pipeline creation. Vulkan
  has the same number of them.

### Cold cache compile time (2026-12-09)

With a cold macOS Metal cache, the first version of the direct MSL made `newLibrary` about 2x
slower than the SPIRV-Cross output, and `newRenderPipelineState` about 13% slower. Found by
compiling the 88 shaders of the first 5400 frames (1x) one by one, each cold (a unique entry
point name defeats both caches), with the compile options of `CompileMsl`:

| Cause | Cost |
|---|---|
| Combined samplers holding textures by value, plain texture functions: every shader instantiates `texture2d<float>`, `texturecube<float>`, `texture2d<uint>` and `texture_buffer<float>` | about 13 ms per texture class |
| Whole prelude in every shader (about 60 plain overloads) | about 8 ms |
| A texture or combined sampler held by value in the shader struct | 1-3 ms |
| Integer min/max/clamp as plain overloads | about 2 ms |
| Default member initializers of the vertex shader struct (outputs, registers, `gl_ClipDistance[2] = {}`) | vertex pipeline creation 10-18% slower in total, 2x for small shaders |
| Member functions not always_inline (SPIRV-Cross marks every function always_inline) | pipeline creation about 15% slower (vertex), 7% (fragment) |

Fixes (`msl_prelude.cpp`, `glsl_fs_shader_gen.cpp`, `glsl_shader_gen.cpp`, decompiler):
- The samplers reference the entry point parameters, the texture functions are templates.
- The prelude has only the parts the shader uses. Overloads for many types are templates; float
  min/max/clamp stay plain functions, so they resolve as before.
- The vertex shader struct has no default member initializers; `exec_shader` sets the PICA
  registers.
- `#pragma clang attribute` makes the struct member functions always_inline. `sanitize_mul` is a
  free function instead: always inlined, it made `newLibrary` about 18% slower for vertex
  shaders.
- The fragment shader defines only the texture unit samplers it calls.

Per-shader cold compiles, same shaders, 3 interleaved rounds (totals in ms):

| | vertex `newLibrary` | fragment `newLibrary` | vertex pipeline | fragment pipeline |
|---|---:|---:|---:|---:|
| glslang + SPIRV-Cross | 1115-1120 | 1982-1991 | 727-729 | 880-881 |
| direct MSL, before | 1806-1809 | 4770-4788 | 922-928 | 930-935 |
| direct MSL, after | 934-948 | 2137-2139 | 727-737 | 879-882 |

The fragment shaders still take about 2 ms more each to compile (about 1 ms the prelude parts
they use, about 1 ms the struct and helper functions they do not call); the vertex shaders take
about 9 ms less.

Game, cold cache, 1x, frames 1-5400 (`newLibrary` 87 shaders, pipelines 83). The machine load
changed between runs; the last pair ran back to back on a quiet machine:

| Run | `newLibrary` ms | pipelines ms | fps | max ms |
|---|---:|---:|---:|---:|
| glslang + SPIRV-Cross | 3141, 3095, 3001 | 3055, 3052, 2995 | 185.0, 117.1, 329.1 | 1305, 1316, 1285 |
| direct MSL | 3164, 3200, 2969 | 3089, 3124, 2975 | 187.4, 186.7, 339.2 | 1169, 1196, 1151 |

glslang and SPIRV-Cross add about 400 ms more to the old path.
Warm 4x after the change: 525.5 fps, p99.9 13.3 ms, max 37.3 ms, 66 shaders in 4.0 ms.

## Compile workers and deferred encoding (2026-12-09)

### Change

Same model as the Vulkan backend:
- Shaders and pipelines are futures. `newLibrary` and `newRenderPipelineState` run on two worker
  pools (`max(hardware_concurrency, 2) / 2` threads each, 5 + 5 on the M1 Pro).
- The emulation thread records closures; a recording thread encodes them, waits for unfinished
  pipelines, signals the timeline and commits.
- `AZAHAR_MTL_EXP_SYNC_RECORD=1` runs closures on the calling thread and compiles synchronously.

`[t9]`: 8 draws with 8 new fragment shaders and an 80 ms delay per compilation take 0.7 ms on the
emulation thread and 190 ms with `Finish()` (serial: 787 ms with `AZAHAR_MTL_EXP_SYNC_RECORD=1`).

### Exactness

`ab_exact.sh MODE=shots CONFIGS=new`: the 35 screenshots at 1x and at 4x, and at 1x with
`AZAHAR_MTL_TEST_COMPILE_DELAY_MS=30`, are byte-identical to those of the previous commit.

### 4x, warm cache (2 runs each)

`ab_exact.sh MODE=bench SCALE=4 REPS=2`, machine load about 2.

| | Metal | Metal, sync record | Vulkan |
|---|---:|---:|---:|
| fps | 521.3 / 521.0 | 518.0 / 521.6 | 502.7 / 507.6 |
| p99.9 ms | 14.3 / 13.2 | 13.6 / 13.5 | 19.3 / 19.2 |
| max ms | 36.4 / 36.5 | 37.6 / 37.3 | 38.6 / 39.0 |
| gpu emulation ms | 0.172 / 0.171 | 0.253 / 0.242 | 0.140 / 0.139 |
| swap ms | 1.309 / 1.311 | 1.216 / 1.239 | 0.325 / 0.322 |
| process CPU ms | 1.433 / 1.436 | 1.549 / 1.428 | 1.846 / 1.854 |

Encoding leaves the emulation thread (gpu emulation -30%), but at 4x the frame is bound by the
GPU (busy about 1.48 ms per frame): the time moves into the wait in swap and fps do not change.

### Cold cache, 1x (`cold_cache.sh`, REPS=2)

| | fps | p99.9 ms | max ms | frames > 100 ms |
|---|---:|---:|---:|---:|
| Metal, cold | 407.0 / 404.1 | 156.1 / 155.6 | 531.1 / 527.2 | 11 / 11 |
| Metal + `MAX_CONCURRENT`, cold | 450.8 / 455.7 | 140.1 / 143.0 | 238.7 / 241.6 | 8 / 8 |
| Vulkan, cold | 295.2 / 294.4 | 461.4 / 461.2 | 950.1 / 941.3 | 24 / 24 |
| Metal, warm | 551.7 / 551.6 | 19.9 / 19.9 | 50.7 / 50.5 | 0 / 0 |
| Vulkan, warm | 545.4 / 540.7 | 25.7 / 24.1 | 50.5 / 48.2 | 0 / 0 |

Before: Metal cold 300-340 fps, worst frame 1.15-1.2 s. The compile totals of the tool now add
up the time of all workers (6.6-6.8 s `newLibrary`, 8.1 s pipelines cold), not wall time.
`shouldMaximizeConcurrentCompilation` now halves the worst frame. It is on by default since
`a5cbb917c` (`AZAHAR_MTL_EXP_NO_MAX_CONCURRENT=1` turns it off).

## Open questions

- Fixed-function blending when it is already exact. It may not be worth it: Apple GPUs blend in
  the shader anyway.
- Images with the accuracy-reducing experiment toggles (`FAST_MATH`, `FIXED_MERGER`, `FLOAT_TEV`)
  were not compared with the default renderer.
- Fast math, risks the tests do not cover:
  - Projective texture coordinates now use an approximate division.
  - With fast functions, `fract()` returns 1.0 for tiny negative inputs. This affects wrap
    emulation and proctex.
  - macOS 13 and 14 (`fastMathEnabled`, no Inf/NaN guarantee) are untested.
- With a cold cache, `newLibrary` still takes tens of ms per shader. It now runs on the compile
  workers, so the draws that need the shader wait on the recording thread instead of the
  emulation thread: the worst cold frame is still about 240 ms. The MSL text changed, so the
  macOS cache misses once for every shader seen before.
- Vulkan GPU time is not measured.
