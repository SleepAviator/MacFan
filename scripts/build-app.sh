#!/bin/bash
set -euo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
build_dir="${MACFAN_BUILD_DIR:-$HOME/Applications}"
app="$build_dir/MacFan.app"
require_stopped() {
    if /usr/bin/pgrep -x -u "$(id -u)" MacFanApp >/dev/null; then
        echo "Select System, confirm automatic control and quit MacFan before updating." >&2
        exit 1
    elif [[ $? != 1 ]]; then
        echo "Could not confirm that MacFan has stopped." >&2
        exit 1
    fi
}
require_stopped
# Use one local signing identity across updates. Never silently switch to ad hoc.
identity="${MACFAN_SIGN_IDENTITY:-}"
if [[ -z "$identity" ]]; then
    identity=$(/usr/bin/security find-identity -v -p codesigning | awk '/"Apple Development: / {print $2}')
    [[ "$identity" =~ ^[0-9A-Fa-f]{40}$ ]] || {
        echo "Select one signing certificate with MACFAN_SIGN_IDENTITY (or explicitly use - for ad hoc)." >&2
        exit 1
    }
fi
mkdir -p "$build_dir"
staging_dir=$(mktemp -d "$build_dir/.MacFan.XXXXXX")
build_snapshot=""
cleanup() {
    if [[ -n "$build_snapshot" ]]; then rm -rf "$build_snapshot"; fi
    if [[ -d "$staging_dir/previous.app" && ! -e "$app" ]]; then
        mv "$staging_dir/previous.app" "$app" || return 1
    fi
    rm -rf "$staging_dir"
}
trap cleanup EXIT
# Build an immutable snapshot outside Dropbox; its file provider can invalidate SwiftPM builds.
build_snapshot=$(mktemp -d /private/tmp/macfan-build.XXXXXX)
cp "$project_root/Package.swift" "$build_snapshot/"
for source in MacFanCore MacFanApp MacFanHelper Tests; do
    /usr/bin/ditto --norsrc --noextattr "$project_root/$source" "$build_snapshot/$source"
done
export CLANG_MODULE_CACHE_PATH="$build_snapshot/.build/clang-cache"
export SWIFTPM_MODULECACHE_OVERRIDE="$build_snapshot/.build/swift-cache"
if [[ "${MACFAN_RUN_TESTS:-0}" == 1 ]]; then
    report="TrainingPipeline/models/validation-beta4.json"
    if [[ -f "$project_root/$report" ]]; then
        mkdir -p "$build_snapshot/TrainingPipeline/models"
        cp -X "$project_root/$report" "$build_snapshot/$report"
    fi
    swift test --package-path "$build_snapshot" --configuration release --build-system native --disable-sandbox -j 2
fi
# SwiftPM may omit the standalone helper when building the test graph.
if [[ "${MACFAN_RUN_TESTS:-0}" != 1 || ! -x "$build_snapshot/.build/release/MacFanHelper" ]]; then
    swift build --package-path "$build_snapshot" --configuration release --build-system native --disable-sandbox -j 2
fi
product_dir=$(swift build --package-path "$build_snapshot" --configuration release --build-system native --disable-sandbox --show-bin-path)
staging_app="$staging_dir/MacFan.app"
mkdir -p "$staging_app/Contents/MacOS" "$staging_app/Contents/Resources" "$staging_app/Contents/Library/LaunchServices"
cp "$product_dir/MacFanApp" "$staging_app/Contents/MacOS/MacFanApp"
cp -X "$build_snapshot/MacFanApp/Info.plist" "$staging_app/Contents/Info.plist"
cp "$product_dir/MacFanHelper" "$staging_app/Contents/Library/LaunchServices/MacFanHelper"
cp -X "$project_root/scripts/install-helper.sh" "$staging_app/Contents/Resources/install-helper.sh"
rotor="$build_snapshot/MacFanApp/Resources/MacFanRotor.svg"
cp -X "$rotor" "$staging_app/Contents/Resources/MacFanRotor.svg"
swift -module-cache-path "$build_snapshot/.build/icon-cache" "$project_root/scripts/make-icon.swift" "$rotor" "$build_snapshot/MacFan.iconset"
icon=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIconFile' "$staging_app/Contents/Info.plist")
[[ "$icon" = MacFan.icns ]] || { echo "Unexpected MacFan icon filename." >&2; exit 1; }
/usr/bin/iconutil -c icns "$build_snapshot/MacFan.iconset" -o "$staging_app/Contents/Resources/$icon"
/usr/bin/ditto --norsrc --noextattr "$product_dir/MacFan_MacFanApp.bundle" "$staging_app/Contents/Resources/MacFan_MacFanApp.bundle"
resources="$staging_app/Contents/Resources/MacFan_MacFanApp.bundle"
[[ -s "$resources/FanPolicy.mlpackage/Manifest.json" && ! -e "$resources/FanPolicy.json" ]] || {
    echo "Expected only the shared model. See TrainingPipeline/README.md." >&2
    exit 1
}
model="$resources/FanPolicy.mlpackage/Data/com.apple.CoreML/model.mlmodel"
if ! /usr/bin/grep -aq 'masked-increment-v2' "$model" || ! /usr/bin/grep -aq 'MacFanProfileSchema' "$model" || /usr/bin/grep -aq 'MacFanPolicyID' "$model"; then
    echo "Expected the shared model with runtime calibration inputs." >&2
    exit 1
fi
/usr/bin/codesign --force --sign "$identity" --options runtime --identifier com.macfan.helper "$staging_app/Contents/Library/LaunchServices/MacFanHelper"
helper_details=$(/usr/bin/codesign -d --verbose=4 "$staging_app/Contents/Library/LaunchServices/MacFanHelper" 2>&1)
helper_hash=$(printf '%s\n' "$helper_details" | awk -F= '/^CDHash=/{print $2}')
[[ "$helper_hash" =~ ^[0-9a-f]{40}$ ]]
/usr/libexec/PlistBuddy -c "Add :MacFanHelperCDHash string $helper_hash" "$staging_app/Contents/Info.plist"
/usr/bin/codesign --force --sign "$identity" --options runtime --entitlements "$project_root/MacFanApp/MacFanApp.entitlements" "$staging_app"
/usr/bin/codesign --verify --strict --deep "$staging_app"
require_stopped
[[ ! -L "$app" ]] || { echo "Refusing to replace a symlink." >&2; exit 1; }
if [[ -e "$app" ]]; then
    [[ "$(/usr/libexec/PlistBuddy -c 'Print :CFBundleIdentifier' "$app/Contents/Info.plist")" == com.macfan.app ]] || {
        echo "The existing destination is not MacFan." >&2; exit 1
    }
    # Synced folders can attach FinderInfo to an otherwise valid bundle.
    # Verify its signed contents in local scratch without modifying the original.
    previous="$build_snapshot/previous.app"
    /usr/bin/ditto --norsrc --noextattr "$app" "$previous"
    /usr/bin/codesign --verify --strict --deep "$previous"
    requirement=$(/usr/bin/codesign -d -r- "$previous" 2>&1 | sed -En 's/^(# )?designated => //p')
    [[ -n "$requirement" ]] || { echo "Missing signing requirement for existing app." >&2; exit 1; }
    if [[ "$requirement" != cdhash\ * ]]; then
        /usr/bin/codesign --verify -R="$requirement" "$staging_app"
    fi
    mv "$app" "$staging_dir/previous.app"
fi
mv "$staging_app" "$app"
printf 'Built %s\n' "$app"
