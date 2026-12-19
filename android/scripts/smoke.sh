#!/usr/bin/env bash
# Emulator check used by the GitHub build (.github/workflows/android.yml).
# - The release APK (the one people download): installs, opens, shows StatsPro.
# - The debug APK (same code, page reachable by DevTools): android/scripts/webcheck.py loads the
#   sample dataset, opens the file picker from the upload box, downloads a file and tries Back.
# Saves screenshots in $SHOTS and fails if the app crashed or a page check failed.
set -u
RELEASE_APK="$1"
DEBUG_APK="$2"
SHOTS="${SHOTS:-shots}"
PKG=com.junaidahmed.statspro
DEBUG_PKG=$PKG.debug
mkdir -p "$SHOTS"

shot() { adb exec-out screencap -p > "$SHOTS/$1.png"; }

adb logcat -c
adb install -r "$RELEASE_APK" || exit 1
adb install -r "$DEBUG_APK" || exit 1
# Downloads land in the shared Downloads folder; make sure it exists on a fresh emulator.
adb shell mkdir -p /sdcard/Download

echo "Opening the release app"
adb shell am start -W -n "$PKG/.MainActivity"
sleep 4
shot 01-release-opening
sleep 60
shot 02-release-statspro
adb shell am force-stop "$PKG"

echo "Opening the debug app and checking the page"
adb shell am start -W -n "$DEBUG_PKG/$PKG.MainActivity"
sleep 5
PID=$(adb shell pidof "$DEBUG_PKG" | tr -d '\r')
echo "Debug app pid: $PID"
adb forward tcp:9222 "localabstract:webview_devtools_remote_$PID"
python3 -m pip install --quiet websocket-client
status=0
python3 android/scripts/webcheck.py "$DEBUG_PKG" "$SHOTS" || status=1

adb logcat -d > "$SHOTS/logcat.txt"
# Only a crash in StatsPro itself counts; the emulator's own apps sometimes crash on GitHub.
if grep -A2 "FATAL EXCEPTION" "$SHOTS/logcat.txt" | grep -q "Process: $PKG"; then
  echo "::error::The app crashed. See logcat.txt."
  grep -A20 "FATAL EXCEPTION" "$SHOTS/logcat.txt" | head -40
  status=1
fi
if ! adb shell pidof "$DEBUG_PKG" >/dev/null; then
  echo "::error::The app isn't running at the end of the check."
  status=1
fi
exit $status
