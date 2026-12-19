#!/usr/bin/env python3
"""Apply the room-arrival voice patches on the VM (idempotent)."""
import py_compile
import sys
from pathlib import Path

WB = Path.home() / ".local/share/r550_workbench/r550_workbench.py"
VOICE = Path.home() / "robocup_voice/voice_edge_demo.py"

CRUISE_MARK = "voice_cache.arrival(room)"
SEARCH_ANCHOR = (
    'self.log.emit("连续两次导航未成功，停止寻物。")\n            return\n'
)
SEARCH_ADD = (
    "        # Announce arrival at the room centre (was never spoken before).\n"
    "        import threading as _arrival_threading\n"
    "        _arrival_threading.Thread(\n"
    "            target=lambda: voice_cache.voice.speak(voice_cache.arrival(room)),\n"
    "            daemon=True,\n"
    "        ).start()\n"
)


def cruise_anchor(text):
    start = text.index("    def on_cruise_progress")
    end = text.index("    def on_cruise_finished", start)
    return start, end


def apply_cruise(text):
    if CRUISE_MARK in text[slice(*cruise_anchor(text))]:
        return text, "cruise(already)"
    start, end = cruise_anchor(text)
    block = text[start:end]
    set_start = block.index("self.parsed.setText(")
    depth = 0
    pos = set_start + len("self.parsed.setText(") - 1
    for ch in block[pos:]:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                break
        pos += 1
    insert_at = start + pos + 1
    add = (
        '\n        if event.get("event") == "room_arrived" and room in voice_cache.ROOMS:\n'
        "            self.speak(voice_cache.arrival(room))"
    )
    return text[:insert_at] + add + text[insert_at:], "cruise"


def apply_search(text):
    if "voice_cache.arrival(room)" in text[text.index("    def run(self) -> None:", text.index("class SearchTask")):]:
        return text, "search(already)"
    if SEARCH_ANCHOR not in text:
        return text, "search-anchor-missing"
    return text.replace(SEARCH_ANCHOR, SEARCH_ANCHOR + SEARCH_ADD, 1), "search"


def apply_voice_fallback():
    """Play locally when the car (r550) is off, so the same code path is testable."""
    text = VOICE.read_text(encoding="utf-8")
    if "_play_mp3_fallback_marker" in text:
        return "fallback(already)"
    old = """    subprocess.run(
        [
            "ssh", "-T",
            "-i", str(Path.home() / ".ssh/id_r550_ed25519"),
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=5",
            "r550",
            "aplay -q -D plughw:CARD=Device,DEV=0 "
            "-t raw -f S16_LE -r 48000 -c 2"
        ],
        input=pcm,
        check=True,
        capture_output=True,
        timeout=PLAYBACK_TIMEOUT_SECONDS,
    )"""
    new = '''    try:
        subprocess.run(
            [
                "ssh", "-T",
                "-i", str(Path.home() / ".ssh/id_r550_ed25519"),
                "-o", "BatchMode=yes",
                "-o", "ConnectTimeout=5",
                "r550",
                "aplay -q -D plughw:CARD=Device,DEV=0 "
                "-t raw -f S16_LE -r 48000 -c 2"
            ],
            input=pcm,
            check=True,
            capture_output=True,
            timeout=PLAYBACK_TIMEOUT_SECONDS,
        )
        return
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError) as exc:
        # _play_mp3_fallback_marker: the car may be off (simulation / bench work).
        # Fall back to the VM's own speaker instead of losing the announcement.
        print(f"car playback unavailable ({exc}); using local audio", file=sys.stderr)

    env = dict(os.environ)
    env.setdefault("XDG_RUNTIME_DIR", "/run/user/1000")
    env.setdefault("PULSE_SERVER", "unix:/run/user/1000/pulse/native")
    for cmd in (
        ["pacat", "--playback", "--format=s16le", "--rate=48000", "--channels=2"],
        ["aplay", "-q", "-t", "raw", "-f", "S16_LE", "-r", "48000", "-c", "2"],
    ):
        try:
            subprocess.run(cmd, input=pcm, check=True, capture_output=True,
                           timeout=PLAYBACK_TIMEOUT_SECONDS, env=env)
            return
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, OSError, FileNotFoundError):
            continue
    raise RuntimeError("no local audio sink available")'''
    if old not in text:
        return "fallback-anchor-missing"
    text = text.replace(old, new, 1)
    if "\nimport os" not in text and "import os\n" not in text:
        text = text.replace("import subprocess", "import os\nimport subprocess", 1)
    VOICE.write_text(text, encoding="utf-8")
    py_compile.compile(str(VOICE), doraise=True)
    return "fallback"


def main():
    text = WB.read_text(encoding="utf-8")
    backup = WB.with_suffix(".py.bak.voicearrival2")
    if not backup.exists():
        backup.write_text(text, encoding="utf-8")
        print("backup:", backup)
    text, a = apply_cruise(text)
    text, b = apply_search(text)
    WB.write_text(text, encoding="utf-8")
    py_compile.compile(str(WB), doraise=True)
    print("workbench:", a, b, "compile OK")
    print("voice_edge_demo:", apply_voice_fallback())
    return 0


if __name__ == "__main__":
    sys.exit(main())
