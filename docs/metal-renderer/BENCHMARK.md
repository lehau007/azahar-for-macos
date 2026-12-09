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
| `AZAHAR_MTL_EXP_FAST_MATH=1` | MSL compiled with fast math (default: off). MoltenVK 1.4.1 enables it by default (`MVK_CONFIG_FAST_MATH_ENABLED=2`). |
| `AZAHAR_MTL_EXP_FIXED_MERGER=1` | Fixed-function blending, as in Vulkan, instead of `WriteMetalOutputMerger`. No framebuffer fetch, no depth truncation in the shader. Logic ops other than Clear/Set/Copy/CopyInverted/NoOp are not emulated. |
| `AZAHAR_MTL_EXP_FLOAT_TEV=1` | Float TEV combiners, as in OpenGL/Vulkan, instead of `AppendMetalCombiner`. The integer version rounds each input and uses integer divisions by 255, which Apple GPUs emulate in software. |
| `AZAHAR_MTL_EXP_MAX_CONCURRENT=1` | `MTLDevice.shouldMaximizeConcurrentCompilation`. The Vulkan backend sets the MoltenVK equivalent. |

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

## Open questions

- Which of the three accuracy features can be made cheaper without losing exactness. For
  example: fast math for everything but the parts that need IEEE behaviour, a float TEV that
  still matches the integer results, fixed-function blending when it is already exact.
- Images with the experiment toggles were not compared with the default renderer.
- Shader creation is synchronous. Asynchronous compilation, a disk cache of MSL or of pipelines,
  or the sirit generator for fragment shaders would remove the warm-cache stalls. Not tried.
- Vulkan GPU time is not measured.
