#!/bin/bash
# Packages the Qt build of this fork (Metal renderer) into a self-contained, ad-hoc signed DMG.
#
# Usage: dist/apple/make_dmg.sh [build-dir] [output-dir]
#   build-dir   CMake build directory configured with -DENABLE_QT=ON -DENABLE_METAL=ON and
#               built with `cmake --build <build-dir> --target citra_meta` (default: build-qt)
#   output-dir  where the .dmg is written (default: <build-dir>/dist)
#
# The app is installed as "Azahar Metal.app" with its own bundle identifier, so it can sit next
# to an official Azahar install. Both use the same user data folder
# (~/Library/Application Support/Azahar).
set -euo pipefail

SRC_DIR="$(cd "$(dirname "$0")/../.." && pwd)"
BUILD_DIR="$(cd "${1:-$SRC_DIR/build-qt}" && pwd)"
OUT_DIR="${2:-$BUILD_DIR/dist}"
APP_IN="$BUILD_DIR/bin/Release/azahar.app"
APP_NAME="Azahar Metal"
BUNDLE_ID="io.github.lehau007.azahar-metal"

if [ ! -d "$APP_IN" ]; then
    echo "error: $APP_IN not found; build the citra_meta target first" >&2
    exit 1
fi

# macdeployqt from the Qt the build used (bundled aqt Qt or USE_SYSTEM_QT).
QT6_DIR="$(sed -n 's/^Qt6_DIR:PATH=//p' "$BUILD_DIR/CMakeCache.txt")"
MACDEPLOYQT="$QT6_DIR/../../../bin/macdeployqt6"
if [ ! -x "$MACDEPLOYQT" ]; then
    MACDEPLOYQT="$(command -v macdeployqt6 || command -v macdeployqt || true)"
fi
if [ -z "$MACDEPLOYQT" ] || [ ! -x "$MACDEPLOYQT" ]; then
    echo "error: macdeployqt not found" >&2
    exit 1
fi

VERSION="$(git -C "$SRC_DIR" describe --tags --always 2>/dev/null || echo unknown)"
ARCH="$(lipo -archs "$APP_IN/Contents/MacOS/azahar" | tr ' ' '-')"

STAGE="$(mktemp -d)"
trap 'rm -rf "$STAGE"' EXIT
APP="$STAGE/$APP_NAME.app"

echo "Copying app bundle"
ditto "$APP_IN" "$APP"
/usr/libexec/PlistBuddy \
    -c "Set :CFBundleName $APP_NAME" \
    -c "Set :CFBundleIdentifier $BUNDLE_ID" \
    "$APP/Contents/Info.plist"
/usr/libexec/PlistBuddy -c "Add :CFBundleDisplayName string $APP_NAME" "$APP/Contents/Info.plist" \
    2>/dev/null || /usr/libexec/PlistBuddy -c "Set :CFBundleDisplayName $APP_NAME" \
    "$APP/Contents/Info.plist"

echo "Bundling Qt and MoltenVK with $MACDEPLOYQT"
"$MACDEPLOYQT" "$APP" "-executable=$APP/Contents/MacOS/azahar" -always-overwrite

# Drop any build tree rpath (Qt, MoltenVK) that macdeployqt left: the copies in
# Contents/Frameworks must be used.
otool -l "$APP/Contents/MacOS/azahar" | awk '/LC_RPATH/ {getline; getline; print $2}' \
    | { grep '^/' || true; } | while read -r rpath; do
    install_name_tool -delete_rpath "$rpath" "$APP/Contents/MacOS/azahar"
done

# Nothing may still point into the build machine.
if otool -L "$APP/Contents/MacOS/azahar" "$APP"/Contents/Frameworks/*.dylib 2>/dev/null \
    | grep -E "^\s+/(Users|opt|usr/local)/" ; then
    echo "error: the app still links libraries outside the bundle" >&2
    exit 1
fi

echo "Ad-hoc signing"
codesign --force --deep --sign - "$APP"
codesign --verify --deep --strict "$APP"

echo "Creating DMG"
mkdir -p "$OUT_DIR"
DMG="$OUT_DIR/azahar-metal-$VERSION-macos-$ARCH.dmg"
ln -s /Applications "$STAGE/Applications"
rm -f "$DMG"
hdiutil create -volname "$APP_NAME" -srcfolder "$STAGE" -fs HFS+ -format UDZO -ov "$DMG" >/dev/null
(cd "$OUT_DIR" && shasum -a 256 "$(basename "$DMG")" | tee "$(basename "$DMG").sha256")
echo "Done: $DMG"
