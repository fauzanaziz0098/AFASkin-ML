"""Thin CLI bridge to cua-driver for Hermes.

The Hermes `computer_use` tool is unavailable on this machine (its own
cua-driver install is blocked by an elevated stale process), but the driver
binary itself works. This module calls it directly.

Usage:
    from cua import call, call_json, shot
    call_json("get_cursor_position")
    shot(r"C:\\path\\screen.png")
"""
import base64
import json
import os
import subprocess

DRIVER = r"C:\Users\fauza\AppData\Local\Programs\Cua\cua-driver\bin\cua-driver.exe"


def call(tool, payload=None, timeout=30):
    """Call one driver tool with a JSON payload. Returns raw stdout.

    `cua-driver call <tool>` takes ONE positional JSON document, not flags.
    Feed it on stdin so shell quoting cannot corrupt it.
    """
    doc = json.dumps(payload or {})
    p = subprocess.run([DRIVER, "call", tool], input=doc,
                       capture_output=True, text=True, timeout=timeout)
    out = (p.stdout or "").strip()
    if p.returncode != 0 or out.startswith("error:"):
        raise RuntimeError((p.stderr or out)[:600])
    return out


def call_json(tool, payload=None, timeout=30):
    out = call(tool, payload, timeout)
    try:
        return json.loads(out)
    except json.JSONDecodeError:
        start = out.find("{")
        if start == -1:
            return out
        return json.loads(out[start:])


def move_real(x, y):
    """Move the physical OS pointer, which the user can see.

    Without scope="desktop" the driver only moves its own overlay cursor.
    """
    return call_json("move_cursor", {"scope": "desktop", "x": int(x), "y": int(y)})


def cursor():
    return call_json("get_cursor_position")


def shot(path):
    """Capture the primary display to `path`. Returns (w, h)."""
    data = call_json("get_desktop_state", timeout=90)
    raw = base64.b64decode(data["screenshot_png_b64"])
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "wb") as f:
        f.write(raw)
    return data.get("screenshot_width"), data.get("screenshot_height")
