#!/bin/bash
# Local development installer. Invoke from MacFan's Install Helper button, or:
# sudo ./scripts/install-helper.sh /absolute/path/to/MacFan.app "$(id -u)"
set -euo pipefail
export PATH=/usr/bin:/bin:/usr/sbin:/sbin
umask 022
fail() { printf '%s\n' "$*" >&2; exit 1; }
[[ $EUID -eq 0 ]] || fail 'Administrator approval is required to install the fan helper.'
[[ $# -eq 2 ]] || fail 'Expected the app bundle path and the authorized user ID.'
app_source=$1
client_uid=$2
[[ "$app_source" = /* && -d "$app_source" ]] || fail 'Expected an absolute app bundle path.'
[[ "$client_uid" =~ ^[0-9]+$ && ${#client_uid} -le 10 && "$client_uid" -ge 501 ]] || fail 'Invalid client user ID.'
service_dir=/Library/PrivilegedHelperTools/com.macfan.helper
launch_plist=/Library/LaunchDaemons/com.macfan.helper.plist
trusted_path() {
    [[ ! -L "$1" && -e "$1" ]] || fail "Untrusted installation path: $1"
    [[ $(stat -f %u "$1") = 0 ]] || fail "Installation path must be owned by root: $1"
    local permissions
    permissions=$(stat -f %Lp "$1")
    (( (8#$permissions & 8#022) == 0 )) || fail "Installation path is writable by non-root users: $1"
}
trusted_path /Library
if [[ ! -e /Library/PrivilegedHelperTools ]]; then mkdir -m 755 /Library/PrivilegedHelperTools; fi
trusted_path /Library/PrivilegedHelperTools
trusted_path /Library/LaunchDaemons
if [[ ! -e "$service_dir" ]]; then mkdir -m 755 "$service_dir"; fi
trusted_path "$service_dir"
[[ ! -L "$launch_plist" ]] || fail 'Refusing to replace a symbolic-link launch plist.'

# Stage under a root-owned directory, then validate the sealed copy before executing anything.
install_stage=$(mktemp -d /Library/PrivilegedHelperTools/.macfan-install.XXXXXX)
trap 'rm -rf "$install_stage"' EXIT
/usr/bin/ditto --noqtn --norsrc --noextattr "$app_source" "$install_stage/MacFan.app"
chown -R root:wheel "$install_stage"
chmod -RN "$install_stage"
chmod -R go-w "$install_stage"
staged_app="$install_stage/MacFan.app"
helper_source="$staged_app/Contents/Library/LaunchServices/MacFanHelper"
[[ -f "$helper_source" && ! -L "$helper_source" ]] || fail 'Packaged helper is missing or is a symbolic link.'
codesign --verify --strict --deep "$staged_app"
codesign --verify --strict "$helper_source"
app_details=$(codesign -d --verbose=4 "$staged_app" 2>&1)
helper_details=$(codesign -d --verbose=4 "$helper_source" 2>&1)
[[ $(printf '%s\n' "$app_details" | awk -F= '/^Identifier=/{print $2}') = com.macfan.app ]] || fail 'Unexpected app identifier.'
[[ $(printf '%s\n' "$helper_details" | awk -F= '/^Identifier=/{print $2}') = com.macfan.helper ]] || fail 'Unexpected helper identifier.'
app_hash=$(printf '%s\n' "$app_details" | awk -F= '/^CDHash=/{print $2}')
helper_hash=$(printf '%s\n' "$helper_details" | awk -F= '/^CDHash=/{print $2}')
[[ "$app_hash" =~ ^[0-9a-f]{40}$ && "$helper_hash" =~ ^[0-9a-f]{40}$ ]] || fail 'Missing code-signing hashes.'
expected_helper=$(/usr/libexec/PlistBuddy -c 'Print :MacFanHelperCDHash' "$staged_app/Contents/Info.plist")
[[ "$helper_hash" = "$expected_helper" ]] || fail 'The app and helper do not match. Rebuild the app.'
/usr/libexec/PlistBuddy -c "Add :AppCDHash string $app_hash" "$install_stage/client.plist"
/usr/libexec/PlistBuddy -c "Add :UserID integer $client_uid" "$install_stage/client.plist"
cat > "$install_stage/daemon.plist" <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
<key>Label</key><string>com.macfan.helper</string>
<key>ProgramArguments</key><array><string>/Library/PrivilegedHelperTools/com.macfan.helper/MacFanHelper</string></array>
<key>MachServices</key><dict><key>com.macfan.helper</key><true/></dict>
<key>RunAtLoad</key><true/>
<key>KeepAlive</key><true/>
<key>ThrottleInterval</key><integer>1</integer>
<key>ExitTimeOut</key><integer>10</integer>
<key>ProcessType</key><string>Interactive</string>
<key>UserName</key><string>root</string>
</dict></plist>
PLIST
plutil -lint "$install_stage/daemon.plist" "$install_stage/client.plist"

if launchctl print system/com.macfan.helper >/dev/null 2>&1; then
    launchctl bootout system/com.macfan.helper
    # Allow SIGTERM restoration to finish before replacing the old daemon.
    for ((attempt=0; attempt<40; attempt++)); do
        [[ ! -e "$service_dir/active-session" ]] && break
        sleep 0.25
    done
    if [[ -e "$service_dir/active-session" ]]; then
        launchctl bootstrap system "$launch_plist"
        fail 'The previous helper has not restored automatic fan control. Installation stopped; recovery restarted.'
    fi
fi
# A crash-recovery marker is intentionally preserved across replacement.
install -o root -g wheel -m 755 "$helper_source" "$service_dir/MacFanHelper.new"
install -o root -g wheel -m 644 "$install_stage/client.plist" "$service_dir/client.plist.new"
install -o root -g wheel -m 644 "$install_stage/daemon.plist" "$launch_plist.new"
mv -f "$service_dir/MacFanHelper.new" "$service_dir/MacFanHelper"
mv -f "$service_dir/client.plist.new" "$service_dir/client.plist"
mv -f "$launch_plist.new" "$launch_plist"
launchctl enable system/com.macfan.helper
launchctl bootstrap system "$launch_plist"
printf '%s\n' 'Helper installed. MacFan must confirm its hardware status before calibration is enabled.'
