#!/usr/bin/env python3
"""Type text, the dog says it out loud. Read-only: no motion, no stand.

  ./run.sh say                      interactive: type a line, Enter speaks it; Ctrl+D / Ctrl+C quits
  ./run.sh say "hello, I'm robodog" speak once and exit
  ./run.sh say --file "..."         use the audio-file player instead of the megaphone
  ./run.sh say --rate 44100 "..."   sample rate sent to the dog (see below)
  ./run.sh say --volume 10 "..."    set the dog's speaker volume (0-10, rt/api/vui/request) first
  ./run.sh say --voice de_DE-thorsten-medium "Hallo"   another Piper voice from models/

Speech is made on the laptop, offline, with the first engine found:
  1. Piper (neural, natural):  .venv/bin/pip install piper-tts
                               (cd models && ../.venv/bin/python -m piper.download_voices en_US-lessac-medium)
     uses the first models/*.onnx voice (models/ is gitignored)
  2. espeak-ng (robotic):      sudo apt install espeak-ng
Then it goes to the dog over the same WebRTC data channel as everything else
(rt/api/audiohub/request, as in unitree_webrtc_connect's WebRTCAudioHub):
  megaphone (default): ENTER_MEGAPHONE 4001, the WAV in base64 chunks via
                       UPLOAD_MEGAPHONE 4003, wait for it to play, EXIT 4002
  --file:              UPLOAD_AUDIO_FILE 2001, find it in GET_AUDIO_LIST 1001,
                       SELECT_START_PLAY 1002, then SELECT_DELETE 1009
UNTESTED ON THE DOG: which method plays, and at what sample rate, is not
documented. If it sounds fast and squeaky, try --rate 44100; slow and deep,
a lower rate. If the megaphone is silent, try --file.
"""
import argparse
import asyncio
import base64
import glob
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
import wave

import numpy as np

from robot import ConnectFailed, QuitRequested, Robot, install_quit_handlers

TOPIC = "rt/api/audiohub/request"
API = {"GET_AUDIO_LIST": 1001, "SELECT_START_PLAY": 1002, "SELECT_DELETE": 1009,
       "UPLOAD_AUDIO_FILE": 2001, "ENTER_MEGAPHONE": 4001, "EXIT_MEGAPHONE": 4002, "UPLOAD_MEGAPHONE": 4003}

# ─── Configuration ───────────────────────────────────────────────────
VOICE = "en_US-lessac-medium"   # default Piper voice (models/<name>.onnx)
RATE = 16000             # Hz sent to the dog (mono 16-bit). The driver's own upload uses 44100.
CHUNK_CHARS = 4096       # base64 characters per upload block (as in the driver)
CHUNK_PAUSE_S = 0.02     # between blocks (the driver uses 0.1)
REPLY_TIMEOUT_S = 5.0
PEAK = 0.95              # normalise speech to this fraction of full scale (louder, no clipping)
PIECE_CHARS = 220        # long text is spoken in pieces of at most this many characters
TAIL_S = 1.0             # extra wait after the audio's length before leaving megaphone / deleting
# ─────────────────────────────────────────────────────────────────────


# ── text -> WAV bytes ────────────────────────────────────────────────
def _engine(voice_name=VOICE):
    voices = sorted(glob.glob("models/*.onnx"))
    want = f"models/{voice_name}.onnx"
    if voice_name != VOICE and want not in voices:
        raise RuntimeError(f"no Piper voice {voice_name!r} in models/ (have: "
                           f"{', '.join(v[7:-5] for v in voices) or 'none'}). Download it with:\n"
                           f"  .venv/bin/python -m piper.download_voices --download-dir models {voice_name}")
    if want in voices:
        voices = [want]
    if voices:
        try:
            import piper_tts  # noqa: F401  (piper-tts >= 1.9; was 'piper')
            return "piper", voices[0]
        except ImportError:
            pass
    if shutil.which("espeak-ng"):
        return "espeak-ng", None
    return None, None


def synth(text, rate=RATE, voice_name=VOICE):
    """Text -> mono 16-bit WAV bytes at `rate`, and the duration in s."""
    engine, voice = _engine(voice_name)
    if engine is None:
        raise RuntimeError("no text-to-speech engine. Install one:\n"
                           "  .venv/bin/pip install piper-tts\n"
                           "  (cd models && ../.venv/bin/python -m piper.download_voices en_US-lessac-medium)\n"
                           "or:  sudo apt install espeak-ng")
    if engine == "piper":
        from piper_tts import PiperVoice
        global _VOICE
        if _VOICE is None or _VOICE[0] != voice:
            _VOICE = (voice, PiperVoice.load(voice))
        buf = io.BytesIO()
        with wave.open(buf, "wb") as wf:
            if hasattr(_VOICE[1], "synthesize_wav"):          # piper-tts >= 1.3
                _VOICE[1].synthesize_wav(text, wf)
            else:                                             # older piper-tts
                _VOICE[1].synthesize(text, wf)
        raw = buf.getvalue()
    else:
        with tempfile.NamedTemporaryFile(suffix=".wav") as f:
            subprocess.run(["espeak-ng", "-w", f.name, text], check=True)
            raw = open(f.name, "rb").read()
    with wave.open(io.BytesIO(raw)) as wf:
        sr, ch, sw = wf.getframerate(), wf.getnchannels(), wf.getsampwidth()
        pcm = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16 if sw == 2 else np.uint8)
    if sw != 2:
        pcm = ((pcm.astype(np.int16) - 128) << 8)
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    pcm = pcm.astype(np.float32)
    if sr != rate:                                            # linear resample is fine for speech
        n = int(round(len(pcm) * rate / sr))
        pcm = np.interp(np.linspace(0, len(pcm) - 1, n), np.arange(len(pcm)), pcm)
    peak = float(np.abs(pcm).max()) if len(pcm) else 0.0
    if peak > 0:
        pcm = pcm * (PEAK * 32767 / peak)
    pcm = np.clip(pcm, -32768, 32767).astype(np.int16)
    out = io.BytesIO()
    with wave.open(out, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(rate)
        wf.writeframes(pcm.tobytes())
    return out.getvalue(), len(pcm) / rate, engine


_VOICE = None


# ── WAV bytes -> dog ─────────────────────────────────────────────────
async def _ask(robot, name, parameter=None):
    code, data = await robot.request(TOPIC, API[name], json.dumps(parameter or {}), timeout=REPLY_TIMEOUT_S)
    return code, data


def _chunks(wav):
    b64 = base64.b64encode(wav).decode()
    return [b64[i:i + CHUNK_CHARS] for i in range(0, len(b64), CHUNK_CHARS)]


async def play_megaphone(robot, wav, seconds):
    code, _ = await _ask(robot, "ENTER_MEGAPHONE")
    if code != 0:
        print(f"   ENTER_MEGAPHONE -> code {code}")
    try:
        blocks = _chunks(wav)
        t0 = time.monotonic()
        for i, block in enumerate(blocks, 1):
            code, _ = await _ask(robot, "UPLOAD_MEGAPHONE", {
                "current_block_size": len(block), "block_content": block,
                "current_block_index": i, "total_block_number": len(blocks)})
            if code != 0:
                print(f"   UPLOAD_MEGAPHONE block {i}/{len(blocks)} -> code {code}")
            await robot.until_quit(asyncio.sleep(CHUNK_PAUSE_S), None)
        sent = time.monotonic() - t0
        # The dog plays only once the upload is complete (2026-12-04: leaving megaphone
        # seconds-minus-upload-time after the last block cut "hello, welcome to the IF
        # Lab" off after "welcome"), so wait the whole clip after the last block.
        await robot.until_quit(asyncio.sleep(seconds + TAIL_S), None)
        return f"{len(blocks)} blocks in {sent:.1f} s"
    finally:
        try:
            await _ask(robot, "EXIT_MEGAPHONE")
        except Exception as e:
            print(f"   EXIT_MEGAPHONE: {type(e).__name__}: {e}")


def _find_id(data, name):
    """unique_id of the entry whose fields mention `name`, from GET_AUDIO_LIST's reply."""
    try:
        tree = json.loads(data) if isinstance(data, str) else data
    except Exception:
        return None
    stack = [tree]
    while stack:
        x = stack.pop()
        if isinstance(x, dict):
            if any(isinstance(v, str) and name in v for v in x.values()):
                for k, v in x.items():
                    if "unique" in k.lower():
                        return v
            stack.extend(x.values())
        elif isinstance(x, list):
            stack.extend(x)
    return None


async def play_file(robot, wav, seconds):
    name = f"robodog_say_{int(time.time())}"
    blocks = _chunks(wav)
    md5 = hashlib.md5(wav).hexdigest()
    for i, block in enumerate(blocks, 1):
        code, _ = await _ask(robot, "UPLOAD_AUDIO_FILE", {
            "file_name": name, "file_type": "wav", "file_size": len(wav),
            "current_block_index": i, "total_block_number": len(blocks),
            "block_content": block, "current_block_size": len(block),
            "file_md5": md5, "create_time": int(time.time() * 1000)})
        if code != 0:
            print(f"   UPLOAD_AUDIO_FILE block {i}/{len(blocks)} -> code {code}")
        await robot.until_quit(asyncio.sleep(CHUNK_PAUSE_S), None)
    _, data = await _ask(robot, "GET_AUDIO_LIST")
    uid = _find_id(data, name)
    if uid is None:
        return f"uploaded, but '{name}' isn't in the dog's audio list: {str(data)[:300]}"
    code, _ = await _ask(robot, "SELECT_START_PLAY", {"unique_id": uid})
    await robot.until_quit(asyncio.sleep(seconds + TAIL_S), None)
    dcode, _ = await _ask(robot, "SELECT_DELETE", {"unique_id": uid})
    return f"{len(blocks)} blocks, play code {code}, deleted code {dcode}"


def pieces(text, limit=PIECE_CHARS):
    """Split at sentence ends, then clause marks, then spaces, into pieces <= limit chars.
    The dog plays a megaphone clip only after all of it has uploaded, so short pieces
    start talking sooner (and keep each clip small)."""
    out = []
    for sent in re.split(r"(?<=[.!?])\s+|\s*--\s*", text.strip()):
        while len(sent) > limit:
            cut = max(sent.rfind(m, 0, limit) for m in (", ", "; ", ": "))
            cut = cut + 1 if cut > limit // 3 else sent.rfind(" ", 0, limit)
            if cut <= 0:
                cut = limit
            out.append(sent[:cut].strip())
            sent = sent[cut:].strip()
        if sent:
            out.append(sent)
    return out


async def say(robot, text, method="megaphone", rate=RATE, voice=VOICE):
    """Speak `text` through the dog, piece by piece. Returns a one-line summary."""
    play = play_file if method == "file" else play_megaphone
    parts = pieces(text)
    total, engine = 0.0, None
    nxt = asyncio.ensure_future(asyncio.to_thread(synth, parts[0], rate, voice)) if parts else None
    for i, part in enumerate(parts):
        wav, seconds, engine = await nxt
        if i + 1 < len(parts):                    # make the next piece while this one plays
            nxt = asyncio.ensure_future(asyncio.to_thread(synth, parts[i + 1], rate, voice))
        if len(parts) > 1:
            print(f"   [{i + 1}/{len(parts)}] {part[:70]}{'...' if len(part) > 70 else ''}")
        await play(robot, wav, seconds)
        total += seconds
    return f"{engine}, {total:.1f} s of audio in {len(parts)} piece(s) at {rate} Hz, {method}"


async def set_volume(robot, level):
    """Speaker volume 0-10 (vui example: get 1004, set 1003). Returns (before, after)."""
    async def get():
        code, data = await robot.request("rt/api/vui/request", 1004, timeout=REPLY_TIMEOUT_S)
        try:
            return json.loads(data).get("volume") if code == 0 else None
        except Exception:
            return None
    before = await get()
    code, _ = await robot.request("rt/api/vui/request", 1003, {"volume": int(level)}, timeout=REPLY_TIMEOUT_S)
    if code != 0:
        print(f"   set volume -> code {code}")
    await asyncio.sleep(1.5)                  # the dog reports the new value only after ~1 s
    return before, await get()


# ── CLI ──────────────────────────────────────────────────────────────
async def main(args):
    try:
        await asyncio.to_thread(synth, "test", args.rate, args.voice)     # fail before connecting if no engine
    except RuntimeError as e:
        print(e)
        return 1
    quit_ev = asyncio.Event()
    loop = asyncio.get_running_loop()
    install_quit_handlers(loop, quit_ev)
    robot = Robot(quit_ev)
    try:
        await robot.connect()
    except (ConnectFailed, QuitRequested) as e:
        print(e)
        return 1
    method = "file" if args.file else "megaphone"
    try:
        if args.volume is not None:
            before, after = await set_volume(robot, max(0, min(10, args.volume)))
            print(f"Volume: {before} -> {after} (of 10)")
        if args.text:
            print(await say(robot, " ".join(args.text), method, args.rate, args.voice))
            return 0
        lines = asyncio.Queue()

        def on_line():
            line = sys.stdin.readline()
            lines.put_nowait(None if line == "" else line.strip())
        loop.add_reader(sys.stdin.fileno(), on_line)
        print(f"Type a line and press Enter - the dog says it ({method}, {args.rate} Hz). Ctrl+D or Ctrl+C quits.")
        while True:
            sys.stdout.write("say> ")
            sys.stdout.flush()
            line = await robot.until_quit(lines.get(), None)
            if line is None:
                print()
                return 0
            if line:
                try:
                    print("   " + await say(robot, line, method, args.rate, args.voice))
                except (asyncio.TimeoutError, RuntimeError) as e:
                    print(f"   failed: {type(e).__name__}: {e}")
    except QuitRequested:
        print()
        return 0
    finally:
        try:
            loop.remove_reader(sys.stdin.fileno())
        except Exception:
            pass
        await robot.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Text to speech through the dog's speaker (no motion).")
    ap.add_argument("text", nargs="*", help="speak this once and exit (otherwise interactive)")
    ap.add_argument("--file", action="store_true", help="audio-file player instead of the megaphone")
    ap.add_argument("--rate", type=int, default=RATE, help=f"sample rate sent to the dog (default {RATE})")
    ap.add_argument("--voice", default=VOICE, help=f"Piper voice in models/ (default {VOICE})")
    ap.add_argument("--volume", type=int, help="set the speaker volume 0-10 first")
    ap.add_argument("--mode"), ap.add_argument("--ip")      # consumed by robot.conn_target
    try:
        sys.exit(asyncio.run(main(ap.parse_args())))
    except KeyboardInterrupt:
        sys.exit(130)
