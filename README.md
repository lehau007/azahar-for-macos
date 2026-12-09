![Azahar Emulator](https://azahar-emu.org/resources/images/logo/azahar-name-and-logo.svg)

# Azahar for macOS: native Metal renderer

This fork of [Azahar](https://github.com/azahar-emu/azahar), the Nintendo 3DS emulator, adds a
**native Metal renderer** for Macs. Upstream Azahar draws through OpenGL or through Vulkan
translated to Metal by MoltenVK. This renderer talks to Metal directly:

- **Faster at high resolution.** At 4x internal resolution it runs 3% faster than the Vulkan
  (MoltenVK) renderer, with 22% less CPU time per frame.
- **Smoother.** The slowest 0.1% of frames are about 30% shorter (13-14 ms against 19 ms).
- **Far fewer shader stutters on first play.** With an empty shader cache, the longest freeze is
  about 240 ms instead of about 950 ms. There are 8 frames over 100 ms instead of 24.
- **Accurate.** The renderer was built test-first against Azahar's software renderer: over 100
  test cases with exact or near-exact image checks, plus screenshots of a real game compared byte for
  byte after every optimization.

*Azahar is not affiliated with or endorsed by Nintendo. This fork is not affiliated with the
Azahar team; report problems with the Metal renderer here, not upstream.*

## Install (macOS)

1. Download `azahar-metal-<version>-macos-arm64.dmg` from the
   [Releases](https://github.com/lehau007/azahar-for-macos/releases) page.
2. Open the DMG and drag **Azahar Metal** onto **Applications**.
3. The app is not notarized by Apple, so macOS blocks the first launch. Allow it once with one
   of these:
   - In Finder, right-click (or Control-click) **Azahar Metal** in Applications, choose
     **Open**, then **Open** again. On macOS 15 and later, if there is no Open button, go to
     **System Settings > Privacy & Security** and click **Open Anyway**.
   - Or in Terminal:
     ```sh
     xattr -dr com.apple.quarantine "/Applications/Azahar Metal.app"
     ```
4. Start the app and open its settings (press **⌘,**, or **Azahar Metal > Settings…** in the
   menu bar). On the **Graphics** tab, set **Graphics API** to **Metal**. The other renderers
   (OpenGL, Vulkan, Software) are still available.

Requirements: a Mac with Apple Silicon (M1 or newer) and macOS 13.4 or later. The release DMG is
arm64 only. Intel Macs can [build from source](#build-from-source), but the Metal renderer has
not been tested on them.

**Azahar Metal** and the official Azahar can be installed side by side. They share the same
user folder (`~/Library/Application Support/Azahar`): games, saves, settings and the shader cache
are the same for both.

Check the download (optional): each DMG has a `.sha256` file next to it.

```sh
cd ~/Downloads
shasum -a 256 -c azahar-metal-<version>-macos-arm64.dmg.sha256
```

## Performance

Measured on an Apple M1 Pro (macOS 15), Pokemon Ultra Sun, from the title screen to name entry
(5,100 frames), frame limit and vsync off. Both renderers run in the same build: the Vulkan
renderer is upstream Azahar's, running on Metal through MoltenVK. Full method and every run:
[docs/metal-renderer/BENCHMARK.md](docs/metal-renderer/BENCHMARK.md).

**4x internal resolution, warm shader cache**

| | Metal (this fork) | Vulkan / MoltenVK (upstream) |
|---|---:|---:|
| Frames per second | **521** | 503-508 |
| Slowest 0.1% of frames (p99.9) | **13-14 ms** | 19 ms |
| Worst frame | **36 ms** | 39 ms |
| CPU time per frame | **1.43 ms** | 1.85 ms |

**1x internal resolution, first launch (empty shader cache)**

| | Metal (this fork) | Vulkan / MoltenVK (upstream) |
|---|---:|---:|
| Frames per second | **451-456** | 294-295 |
| Worst frame (stutter) | **239-242 ms** | 941-950 ms |
| Frames over 100 ms | **8** | 24 |

What makes the difference:

- Most shaders are written directly in Metal Shading Language, with no GLSL, glslang or
  SPIRV-Cross step.
- Shaders and pipelines compile on worker threads, and command encoding runs on its own thread.
- Frames are presented on a separate thread, like the Vulkan renderer.
- The exact PICA color combiner and blending math uses exact fp32 math, which Apple GPUs run
  faster than integer math.

Limits of these numbers: one game, the start of the game only, one Mac. The OpenGL renderer was
not measured. At normal play speed (60 fps) both renderers run at full speed on this Mac; the
gains show up as lower CPU use, fewer stutters and more headroom at high resolutions.

## Build from source

Needs Xcode command line tools, CMake and Ninja (`brew install cmake ninja`). The build
downloads Qt and MoltenVK by itself.

```sh
git clone --recursive https://github.com/lehau007/azahar-for-macos.git
cd azahar-for-macos
cmake -S . -B build-qt -G Ninja -DCMAKE_BUILD_TYPE=Release \
      -DENABLE_QT=ON -DENABLE_METAL=ON -DENABLE_FFMPEG=OFF -DENABLE_WEB_SERVICE=OFF
cmake --build build-qt --target citra_meta
dist/apple/make_dmg.sh build-qt      # writes build-qt/dist/azahar-metal-<version>-macos-<arch>.dmg
```

`ENABLE_FFMPEG=OFF` and `ENABLE_WEB_SERVICE=OFF` avoid header clashes with Homebrew's FFmpeg.
Video dumping and web services are therefore not available. Notes on the renderer, its tests and
its status: [docs/metal-renderer/PLAN.md](docs/metal-renderer/PLAN.md).

## Known limits

- The Metal renderer has been played on few games. If a game looks wrong, switch the Graphics
  API back to Vulkan or OpenGL and open an issue with the game name and a screenshot.
- Fragment shaders use fast math. This was checked on macOS 15 only; macOS 13 and 14 are
  untested.
- The app is ad-hoc signed, not notarized (see step 3 of the install).

---

# About upstream Azahar

Everything below is the upstream README, kept for reference. Its download links point to the
official Azahar releases, which do not include the Metal renderer.

## Installation (upstream)

### Windows

Azahar is available as both an installer and a zip archive.

Download the latest release in your preferred format from the [Releases](https://github.com/azahar-emu/azahar/releases) page.

If you are unsure of whether you want to use MSVC or MXE, use MXE.

---

### MacOS

To download a build that will work on all Macs, you can download the `macos-universal` build on the [Releases](https://github.com/azahar-emu/azahar/releases) page.

Alternatively, if you wish to download a build specifically for your Mac, you can choose either:

- `macos-arm64` for Apple Silicon Macs
- `macos-x86_64` for Intel Macs

---

### Android

There are two variants of Azahar available on Android, those being the Vanilla and Google Play builds.

The Vanilla build is technically superior, as it uses an alternative method of file management which is faster, but isn't permitted on the Google Play store.

For most users, we currently recommended downloading Azahar on Android via the Google Play Store for ease of accessibility:

<a href='https://play.google.com/store/apps/details?id=io.github.lime3ds.android'><img width='180' alt='Get it on Google Play' src='https://raw.githubusercontent.com/pioug/google-play-badges/06ccd9252af1501613da2ca28eaffe31307a4e6d/svg/English.svg'/></a>

Alternatively, you can install the app using Obtainium, allowing you to use the Vanilla variant:
1. Download and install Obtainium from [here](https://github.com/ImranR98/Obtainium/releases) (use the file named `app-release.apk`)
2. Open Obtainium and click 'Add App'
3. Type `https://github.com/azahar-emu/azahar` into the 'App Source URL' section
4. Click 'Add'
5. Click 'Install', and select the preferred variant

If you wish, you can also simply install the latest APK from the [Releases](https://github.com/azahar-emu/azahar/releases) page.

Keep in mind that you will not recieve automatic updates when installing via the APK.

---

### Linux

The recommended format for using Azahar on Linux is the Flatpak available on Flathub:

<a href='https://flathub.org/apps/org.azahar_emu.Azahar'><img width='180' alt='Download on Flathub' src='https://dl.flathub.org/assets/badges/flathub-badge-en.png'/></a>

Azahar is also available as an AppImage on the [Releases](https://github.com/azahar-emu/azahar/releases) page.

There are two variants of the AppImage available, those being `azahar.AppImage` and `azahar-wayland.AppImage`.

If you are unsure of which variant to use, we recommend using the default `azahar.AppImage`. This is because of upstream issues in the Wayland ecosystem which may cause problems when running the emulator (e.g. [#1162](https://github.com/azahar-emu/azahar/issues/1162)).

Unless you explicitly require native Wayland support (e.g. you are running a system with no Xwayland), the non-Wayland variant is recommended.

The Flatpak build of Azahar also has native Wayland support disabled by default. If you require native Wayland support, it can be enabled using [Flatseal](https://flathub.org/en/apps/com.github.tchx84.Flatseal).

## Build instructions

Please refer this repository's [wiki](https://github.com/azahar-emu/azahar/wiki/Building-From-Source) for build instructions

## How can I contribute?

### Pull requests

If you want to implement a change and have the technical capability to do so, we would be happy to accept your contributions.

If you are contributing a new feature, it is highly suggested that you first make a Feature Request issue to discuss the addition before writing any code. This is to ensure that your time isn't wasted working on a feature which isn't deemed appropriate for the project.

After creating a pull request, please don't repeatedly merge `master` into your branch. A maintainer will update the branch for you if/ when it is appropriate to do so.

### Language translations

Additionally, we are accepting language translations on [Transifex](https://app.transifex.com/azahar/azahar). If you know a non-english language listed on our Transifex page, please feel free to contribute.

> [!NOTE]
> We are not currently accepting new languages for translation. Please do not request for new languages or language variants to be added.

### Compatibility reports

Even if you don't wish to contribute code or translations, you can help the project by reporting game compatibility data to our compatibility list.

To do so, simply read https://github.com/azahar-emu/compatibility-list/blob/master/CONTRIBUTING.md and follow the instructions.

Contributing compatibility data helps more accurately reflect the current capabilities of the emulator, so it would be highly appreciated if you could go through the reporting process after completing a game.

## Minimum requirements

Below are the minimum requirements to run Azahar:

### Desktop

```
Operating System: Windows 10 (64-bit), MacOS 13.4 (Ventura), or modern 64-bit Linux
CPU: x86-64/ARM64 CPU (Windows for ARM not supported).
     Single core performance higher than 1,800 on Passmark.
     SSE4.2 required on x86_64.
GPU: OpenGL 4.3 or Vulkan 1.1 support
Memory: 2GB of RAM. 4GB is recommended
```
### Android

```
Operating System: Android 10.0+ (64-bit)
CPU: Snapdragon 835 SoC or better
GPU: OpenGL ES 3.2 or Vulkan 1.1 support
Memory: 2GB of RAM. 4GB is recommended
```

## What's next?

We share public roadmaps for upcoming releases in the form of GitHub milestones.

You can find these at https://github.com/azahar-emu/azahar/milestones.

## Join the conversation

We have a community Discord server where you can chat about the project, keep up to date with the latest announcements, or coordinate emulator development.

Join at https://discord.gg/4ZjMpAp3M6
