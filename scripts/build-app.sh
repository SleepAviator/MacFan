#!/bin/bash
set -euo pipefail
project_root="$(cd "$(dirname "$0")/.." && pwd)"
# Build an immutable snapshot outside Dropbox; its file provider can invalidate SwiftPM builds.
build_snapshot=$(mktemp -d /private/tmp/macfan-build.XXXXXX)
build_dir="${MACFAN_BUILD_DIR:-$project_root/build}"
mkdir -p "$build_dir"
staging_dir=$(mktemp -d "$build_dir/.MacFan.XXXXXX")
trap 'rm -rf "$build_snapshot" "$staging_dir"' EXIT
cp "$project_root/Package.swift" "$build_snapshot/"
for source in MacFanCore MacFanApp MacFanHelper Tests; do
    /usr/bin/ditto "$project_root/$source" "$build_snapshot/$source"
done
export CLANG_MODULE_CACHE_PATH="$build_snapshot/.build/clang-cache"
export SWIFTPM_MODULECACHE_OVERRIDE="$build_snapshot/.build/swift-cache"
swift build --package-path "$build_snapshot" --configuration release --build-system native --disable-sandbox -j 2
product_dir=$(swift build --package-path "$build_snapshot" --configuration release --build-system native --disable-sandbox --show-bin-path)
staging_app="$staging_dir/MacFan.app"
mkdir -p "$staging_app/Contents/MacOS" "$staging_app/Contents/Resources" "$staging_app/Contents/Library/LaunchServices"
cp "$product_dir/MacFanApp" "$staging_app/Contents/MacOS/MacFanApp"
cp "$project_root/MacFanApp/Info.plist" "$staging_app/Contents/Info.plist"
cp "$product_dir/MacFanHelper" "$staging_app/Contents/Library/LaunchServices/MacFanHelper"
cp "$project_root/scripts/install-helper.sh" "$staging_app/Contents/Resources/install-helper.sh"
/usr/bin/ditto "$product_dir/MacFan_MacFanApp.bundle" "$staging_app/Contents/Resources/MacFan_MacFanApp.bundle"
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
/usr/bin/codesign --force --sign - --options runtime --identifier com.macfan.helper "$staging_app/Contents/Library/LaunchServices/MacFanHelper"
helper_details=$(/usr/bin/codesign -d --verbose=4 "$staging_app/Contents/Library/LaunchServices/MacFanHelper" 2>&1)
helper_hash=$(printf '%s\n' "$helper_details" | awk -F= '/^CDHash=/{print $2}')
[[ "$helper_hash" =~ ^[0-9a-f]{40}$ ]]
/usr/libexec/PlistBuddy -c "Add :MacFanHelperCDHash string $helper_hash" "$staging_app/Contents/Info.plist"
/usr/bin/codesign --force --sign - --options runtime --entitlements "$project_root/MacFanApp/MacFanApp.entitlements" "$staging_app"
/usr/bin/codesign --verify --strict --deep "$staging_app"
# Keep the last working app, including the helper matching its code signature.
app="$build_dir/MacFan.app"
backup=""
if [[ -d "$app" ]]; then
    previous=$(/usr/libexec/PlistBuddy -c 'Print :CFBundleVersion' "$app/Contents/Info.plist")
    [[ "$previous" =~ ^[0-9]+$ ]]
    backup="$build_dir/MacFan-build-$previous.app"
    if [[ -e "$backup" ]]; then
        backup="$build_dir/MacFan-build-$previous-$(date +%Y%m%d-%H%M%S).app"
    fi
    [[ ! -e "$backup" ]]
    mv "$app" "$backup"
fi
if ! mv "$staging_app" "$app"; then
    if [[ -n "$backup" ]]; then mv "$backup" "$app"; fi
    exit 1
fi
printf 'Built %s\n' "$app"
