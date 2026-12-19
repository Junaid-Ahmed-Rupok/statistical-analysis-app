"""Drives the StatsPro page inside the app on the emulator, through the WebView's DevTools port.

Used by android/scripts/smoke.sh on the debug build (only debug builds open this port).
Checks that the live StatsPro app renders inside the Android app, that the sample dataset
loads, that an upload box opens Android's file picker, and that a download from the
StatsPro server lands in the phone's Downloads. Saves a screenshot after each step.

Usage: python webcheck.py PACKAGE SHOTS_DIR
"""
import json
import subprocess
import sys
import time
import urllib.request

import websocket  # pip install websocket-client

PKG, SHOTS = sys.argv[1], sys.argv[2]
MARKER = "Turn Raw Data Into Powerful Insights"
failures = []


def adb(*args, text=True):
    return subprocess.run(["adb", *args], capture_output=True, text=text).stdout


def shot(name):
    dismiss_system_dialog()
    with open(f"{SHOTS}/{name}.png", "wb") as f:
        f.write(subprocess.run(["adb", "exec-out", "screencap", "-p"], capture_output=True).stdout)
    print(f"Screenshot {name}")


def screen_text():
    adb("shell", "uiautomator", "dump", "/sdcard/ui.xml")
    return adb("shell", "cat", "/sdcard/ui.xml")


def fail(message):
    print(f"::error::{message}")
    failures.append(message)


class Page:
    def __init__(self):
        targets = []
        for _ in range(30):
            try:
                with urllib.request.urlopen("http://127.0.0.1:9222/json", timeout=5) as r:
                    targets = [t for t in json.load(r) if t.get("type") == "page"]
                if targets:
                    break
            except Exception as e:  # port not ready yet
                print("DevTools not ready:", e)
            time.sleep(2)
        if not targets:
            raise SystemExit("::error::Couldn't reach the app's page through DevTools.")
        print("Page:", targets[0].get("url"))
        self.ws = websocket.create_connection(targets[0]["webSocketDebuggerUrl"], timeout=60,
                                              suppress_origin=True)  # WebView rejects an Origin header
        self.n = 0

    def call(self, method, **params):
        self.n += 1
        self.ws.send(json.dumps({"id": self.n, "method": method, "params": params}))
        while True:
            msg = json.loads(self.ws.recv())
            if msg.get("id") == self.n:
                return msg
            self.note_event(msg)

    reported = 0

    def note_event(self, msg):
        """Prints the page's own errors (first 25), so a failed check shows why."""
        method = msg.get("method")
        text = None
        if method == "Runtime.exceptionThrown":
            d = msg["params"]["exceptionDetails"]
            text = (d.get("exception", {}).get("description") or d.get("text", "")) + f" @ {d.get('url', '')}:{d.get('lineNumber')}"
        elif method == "Runtime.consoleAPICalled" and msg["params"].get("type") in ("error", "warning"):
            text = " ".join(str(a.get("value", a.get("description", ""))) for a in msg["params"].get("args", []))
        elif method == "Log.entryAdded" and msg["params"]["entry"].get("level") == "error":
            e = msg["params"]["entry"]
            text = f"{e.get('text')} {e.get('url', '')}"
        if text and self.reported < 25:
            self.reported += 1
            print("Page said:", text[:400])

    def js(self, expression, gesture=False):
        msg = self.call("Runtime.evaluate", expression=expression, returnByValue=True,
                        awaitPromise=True, userGesture=gesture)
        result = msg.get("result", {})
        if "exceptionDetails" in result:
            print("JS error:", result["exceptionDetails"].get("text"))
            return None
        return result.get("result", {}).get("value")


def dismiss_system_dialog():
    """The emulator's own launcher sometimes stops responding on slow GitHub machines and puts an
    "isn't responding" box on top. Press "Wait" so the screenshots and taps reach StatsPro."""
    text = screen_text()
    if "responding" not in text:
        return
    import re
    for node in re.finditer(r'<node [^>]*?text="Wait"[^>]*?bounds="\[(\d+),(\d+)\]\[(\d+),(\d+)\]"', text):
        x1, y1, x2, y2 = map(int, node.groups())
        print("Closing a system \"isn't responding\" box")
        adb("shell", "input", "tap", str((x1 + x2) // 2), str((y1 + y2) // 2))
        time.sleep(2)
        return


def frames(page):
    """Every frame on the page (Streamlit Cloud shows the app in a frame), as (id, url)."""
    out = []

    def walk(node):
        out.append((node["frame"]["id"], node["frame"].get("url", "")))
        for child in node.get("childFrames", []):
            walk(child)

    tree = page.call("Page.getFrameTree").get("result", {}).get("frameTree")
    if tree:
        walk(tree)
    return out


worlds = {}


def in_frame(page, frame_id, expression, gesture=False):
    """Runs JavaScript inside one frame, whichever site it comes from."""
    if frame_id not in worlds:
        msg = page.call("Page.createIsolatedWorld", frameId=frame_id, worldName="check")
        worlds[frame_id] = msg.get("result", {}).get("executionContextId")
    ctx = worlds[frame_id]
    if ctx is None:
        return None
    msg = page.call("Runtime.evaluate", expression=expression, contextId=ctx, returnByValue=True,
                    awaitPromise=True, userGesture=gesture)
    result = msg.get("result", {})
    if "exceptionDetails" in result or "error" in msg:
        worlds.pop(frame_id, None)  # the frame reloaded; make a new world next time
        return None
    return result.get("result", {}).get("value")


def app_frame(page):
    """The frame that holds the Streamlit app."""
    for frame_id, _url in frames(page):
        if in_frame(page, frame_id, "!!document.querySelector('[data-testid=\"stApp\"]')"):
            return frame_id
    return None


def app_js(page, expression, gesture=False):
    frame_id = app_frame(page)
    return in_frame(page, frame_id, expression, gesture) if frame_id else None


def app_text(page):
    return app_js(page, "document.body.innerText") or ""


def describe(page):
    for frame_id, url in frames(page):
        text = in_frame(page, frame_id, "document.body ? document.body.innerText.slice(0, 160) : ''")
        print(f"  frame {url[:120]} | text: {str(text).replace(chr(10), ' ')!r}")


def wait_for(page, text, seconds):
    deadline = time.time() + seconds
    last_report = 0
    while time.time() < deadline:
        # Case-insensitive: StatsPro's CSS shows some labels in capitals ("TOTAL ROWS").
        if text.lower() in app_text(page).lower():
            return True
        # Streamlit Cloud's "wake the app up" screen, if the app was asleep.
        for frame_id, _url in frames(page):
            woke = in_frame(page, frame_id, """(function () {
                var b = Array.from(document.querySelectorAll('button'))
                  .find(function (x) { return /get this app back up/i.test(x.innerText); });
                if (b) { b.click(); return true; } return false; })()""", gesture=True)
            if woke:
                print("The app was asleep: pressed the wake-up button.")
        if time.time() - last_report > 60:
            last_report = time.time()
            print(f"Waiting for {text!r}. Frames now:")
            describe(page)
            dismiss_system_dialog()
        time.sleep(5)
    return False


def click_button(page, label):
    return app_js(page, """
      (function () {
        var b = Array.from(document.querySelectorAll('button'))
          .find(function (x) { return x.innerText.indexOf(%s) >= 0; });
        if (!b) return false;
        b.scrollIntoView({block: 'center'}); b.click(); return true;
      })()""" % json.dumps(label), gesture=True)


def resumed_activity():
    out = adb("shell", "dumpsys", "activity", "activities")
    for line in out.splitlines():
        if "topResumedActivity" in line or "mResumedActivity" in line:
            return line.strip()
    return ""


page = Page()
page.call("Page.enable")
page.call("Runtime.enable")
page.call("Log.enable")
print("WebView:", page.js("navigator.userAgent"))

# 1. StatsPro opens inside the app.
if wait_for(page, MARKER, 360):
    print("StatsPro rendered inside the app.")
else:
    fail("StatsPro did not render inside the app within 6 minutes.")
time.sleep(3)
shot("03-statspro-home")

# 2. The sample dataset loads (the analysis runs on the server).
if click_button(page, "Load Sample Dataset"):
    if wait_for(page, "Total Rows", 120):
        print("Sample dataset loaded.")
    else:
        fail("The sample dataset did not load.")
else:
    fail("Couldn't find the 'Load Sample Dataset' button.")
time.sleep(2)
shot("04-sample-loaded")

# 3. The CSV upload box opens Android's file picker.
opened = app_js(page, """
  (function () {
    var input = document.querySelector('[data-testid="stFileUploader"] input[type="file"]');
    if (!input) return false;
    input.scrollIntoView({block: 'center'}); input.click(); return true;
  })()""", gesture=True)
time.sleep(5)
top = resumed_activity()
print("On top after pressing the upload box:", top)
shot("05-file-picker")
if not opened:
    fail("Couldn't find the CSV upload box.")
elif "documentsui" not in top.lower():
    fail("The upload box did not open Android's file picker.")
adb("shell", "input", "keyevent", "KEYCODE_BACK")
time.sleep(3)
if PKG not in resumed_activity():
    fail("StatsPro was not back on screen after closing the file picker.")

# 4. A download from the StatsPro server reaches Downloads. A link exactly like the ones
#    Streamlit's download buttons make: a file on the StatsPro server, with "download" set.
before = set(adb("shell", "ls", "/sdcard/Download").split())
clicked = app_js(page, """
  (function () {
    var a = document.createElement('a');
    a.href = new URL('_stcore/health', document.baseURI).href;
    a.download = 'statspro-download-check.txt';
    document.body.appendChild(a); a.click(); a.remove(); return a.href;
  })()""", gesture=True)
print("Download link:", clicked)
new_files, snackbar = set(), False
for _ in range(20):
    time.sleep(2)
    text = screen_text()
    snackbar = snackbar or "Saved to Downloads" in text
    new_files = set(adb("shell", "ls", "/sdcard/Download").split()) - before
    if new_files:
        break
shot("06-download")
print("New in Downloads:", new_files, "| 'Saved to Downloads' shown:", snackbar)
if not new_files:
    fail("The download did not reach Downloads.")

# 5. Back once asks before closing (closing clears the analysis), and the app stays open.
adb("shell", "input", "keyevent", "KEYCODE_BACK")
asked = False
for _ in range(3):
    if "Press Back again" in screen_text():
        asked = True
        break
shot("07-back-once")
if not asked:
    print("::warning::Didn't catch the 'Press Back again' message on screen (it shows for about 3 seconds).")
if PKG not in resumed_activity():
    fail("One Back press closed the app.")

# For comparison only: the same page in Streamlit's embed view.
home = page.js("location.origin")
print("Frames before the embed view:")
describe(page)
page.call("Page.navigate", url=f"{home}/?embed=true")
if wait_for(page, MARKER, 180):
    time.sleep(3)
    shot("08-embed-view-for-comparison")

if failures:
    print("Failed checks:", *failures, sep="\n- ")
    sys.exit(1)
print("All page checks passed.")
