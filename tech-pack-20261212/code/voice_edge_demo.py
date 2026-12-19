#!/usr/bin/env python3
"""使用 Edge TTS、mpv 和本地缓存的 RoboCup 语音播报演示。"""

import hashlib
import os
import subprocess
import sys
import tempfile
from pathlib import Path


DEFAULT_VOICE = "zh-CN-XiaoxiaoNeural"
SYNTHESIS_TIMEOUT_SECONDS = 20
PLAYBACK_TIMEOUT_SECONDS = 30
FALLBACK_TIMEOUT_SECONDS = 20
CACHE_DIR = Path(__file__).resolve().parent / ".voice_cache"


def _play_with_espeak(text: str) -> None:
    """使用本地 eSpeak NG 播报，作为在线语音失败时的回退方案。"""
    try:
        subprocess.run(
            ["espeak-ng", "-v", "cmn", text],
            check=True,
            timeout=FALLBACK_TIMEOUT_SECONDS,
        )
    except FileNotFoundError as exc:
        raise RuntimeError("未找到 espeak-ng，无法使用本地语音回退。") from exc
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError("eSpeak NG 回退播报超时。") from exc
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(
            f"eSpeak NG 回退播报失败，退出码：{exc.returncode}"
        ) from exc


def _cache_path(text: str) -> Path:
    """根据语音名称和播报文本生成稳定的缓存路径。"""
    cache_key = f"{DEFAULT_VOICE}\0{text}".encode("utf-8")
    digest = hashlib.sha256(cache_key).hexdigest()
    return CACHE_DIR / f"{digest}.mp3"


def _synthesize_to_cache(text: str, cache_path: Path) -> None:
    """调用 Edge TTS 生成音频，并在成功后放入缓存。"""
    # 临时文件与最终缓存位于同一目录，成功后可安全地替换为正式文件。
    with tempfile.TemporaryDirectory(
        prefix=".tmp-",
        dir=CACHE_DIR,
    ) as temp_dir:
        temporary_audio = Path(temp_dir) / "speech.mp3"

        subprocess.run(
            [
                "edge-tts",
                "--voice",
                DEFAULT_VOICE,
                "--text",
                text,
                "--write-media",
                str(temporary_audio),
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=SYNTHESIS_TIMEOUT_SECONDS,
        )

        if not temporary_audio.is_file() or temporary_audio.stat().st_size == 0:
            raise RuntimeError("Edge TTS 没有生成有效的音频文件")

        temporary_audio.replace(cache_path)


def _play_mp3(audio_path: Path) -> None:
    """通过 Wi-Fi 将自然中文语音发送到小车 USB 扬声器。"""
    pcm = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-loglevel", "error",
            "-i", str(audio_path),
            "-f", "s16le", "-ar", "48000", "-ac", "2", "-"
        ],
        check=True,
        capture_output=True,
        timeout=PLAYBACK_TIMEOUT_SECONDS,
    ).stdout

    try:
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
    raise RuntimeError("no local audio sink available")


def _speak_with_edge(text: str) -> None:
    """优先播放缓存，没有缓存时再请求 Edge TTS。"""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached_audio = _cache_path(text)

    if cached_audio.is_file() and cached_audio.stat().st_size > 0:
        print("使用已有语音缓存。", file=sys.stderr)
    else:
        print("缓存未找到，正在通过 Edge TTS 生成语音。", file=sys.stderr)
        _synthesize_to_cache(text, cached_audio)
        print("语音已生成并缓存。", file=sys.stderr)

    _play_mp3(cached_audio)


def speak(text: str) -> None:
    """使用 Edge TTS 合成并播放文字，失败时回退到 eSpeak NG。"""
    if not text.strip():
        raise ValueError("播报内容不能为空")

    try:
        _speak_with_edge(text)
    except FileNotFoundError as exc:
        missing_program = exc.filename or "edge-tts 或 mpv"
        print(
            f"在线语音不可用（未找到 {missing_program}），改用 eSpeak NG。",
            file=sys.stderr,
        )
        _play_with_espeak(text)
    except subprocess.TimeoutExpired:
        print("在线语音合成或播放超时，改用 eSpeak NG。", file=sys.stderr)
        _play_with_espeak(text)
    except (subprocess.CalledProcessError, RuntimeError, OSError) as exc:
        print(f"在线语音失败（{exc}），改用 eSpeak NG。", file=sys.stderr)
        _play_with_espeak(text)


def arrive_room(room: str) -> None:
    """播报机器人已到达指定房间。"""
    speak(f"我已到达{room}。")


def report_object(room: str, object_name: str) -> None:
    """播报机器人在指定房间发现的物体。"""
    speak(f"我在{room}发现了{object_name}。")


def main() -> None:
    """使用模拟的导航和识别结果测试两段语音播报。"""
    # 下面两个变量模拟其他模块的输出，不会连接真实小车或 YOLO。
    simulated_room = "客厅"
    simulated_detection = {
        "room": "客厅",
        "object_name": "一个苹果",
    }

    arrive_room(simulated_room)
    report_object(
        simulated_detection["room"],
        simulated_detection["object_name"],
    )


if __name__ == "__main__":
    main()
