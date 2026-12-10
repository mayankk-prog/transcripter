"""
Auto processor (accurate mode): put lecture videos in the "project" folder and
double-click run.bat. For every video it creates project\\<video name>\\ with:
    <name>_transcript.txt   readable transcript (paragraphs with timestamps;
                            [?] marks sentences Whisper was unsure about)
    <name>.srt              line-by-line subtitles
    <name>_slides.pdf       slides/board snapshots (one page each)
    <name>_slides\\          the same slides as separate images
    <name>_for_claude\\      "study pack": the lecture cut into ~30 min parts. Each part has
                           a transcript with markers showing when each slide appears,
                           plus a small PDF with just that part's slides.
                           Upload one part's .txt + .pdf to Claude to get notes.

Tips:
  * Put topic words in project\\hint.txt (e.g. "Mensuration, Heron's formula, triangle")
    before running. Whisper uses them to spell the lecture's terms correctly.
  * Videos that are already done are skipped, so you can add new ones and run again.
  * Slides and audio for the NEXT video are prepared while the GPU transcribes the
    current one. Your PC stays awake while it runs and beeps when finished.
  * Everything is also saved to run_log.txt (open it if something goes wrong).
"""

import glob
import os
import re
import shutil
import site
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor

# ----------------------------- settings you can edit -----------------------------
MODEL = "large-v3-turbo"   # most accurate model that fits a 4GB GPU
LANGUAGE = "hi"            # "hi" = Hindi, "en" = English, None = auto-detect
TASK = "transcribe"        # keep "transcribe" (turbo can't translate)
HINT = ""                  # default topic words; project\hint.txt overrides this
AUDIO_CLEANUP = True       # gentle volume levelling + low-rumble filter before transcribing
UNSURE_LOGPROB = -1.0      # sentences below this confidence get a [?] marker
SLIDE_EVERY = 15           # seconds between sampled frames
SLIDE_WINDOW = 6           # frames blended together (removes the moving teacher)
SLIDE_THRESHOLD = 8        # lower = more slides, higher = fewer slides
PART_MINUTES = 30          # length of each study-pack part for uploading to Claude
# ---------------------------------------------------------------------------------


def _add_nvidia_dlls():
    """Make the pip-installed CUDA libraries (cuBLAS, cuDNN) visible on Windows."""
    if os.name != "nt":
        return
    for sp in site.getsitepackages():
        for b in glob.glob(os.path.join(sp, "nvidia", "*", "bin")):
            try:
                os.add_dll_directory(b)
            except OSError:
                pass
            os.environ["PATH"] = b + os.pathsep + os.environ.get("PATH", "")


_add_nvidia_dlls()

import ctranslate2  # noqa: E402
import imageio_ffmpeg  # noqa: E402
from faster_whisper import WhisperModel  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

import extract_slides  # noqa: E402

BASE = os.path.dirname(os.path.abspath(__file__))
PROJECT = os.path.join(BASE, "project")
LOG_PATH = os.path.join(BASE, "run_log.txt")
HINT_PATH = os.path.join(PROJECT, "hint.txt")
MEDIA_EXT = (".mp4", ".mkv", ".mov", ".avi", ".webm", ".m4v", ".mp3", ".wav", ".m4a")
AUDIO_ONLY = (".mp3", ".wav", ".m4a")
FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()
AUDIO_FILTER = "highpass=f=80,dynaudnorm=f=200:g=11:p=0.9:m=10"

_state = {"device": None, "model": None}


# ------------------------------- small helpers -----------------------------------
def log(msg=""):
    """Print to the window and also save to run_log.txt."""
    print(msg)
    try:
        with open(LOG_PATH, "a", encoding="utf-8") as f:
            f.write(msg + "\n")
    except OSError:
        pass


def write_text(path, text):
    """Write a file safely: it only appears once fully written."""
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def keep_awake(on):
    """Stop Windows from sleeping while a long job runs."""
    if os.name != "nt":
        return
    try:
        import ctypes
        flags = 0x80000000 | (0x00000001 if on else 0)  # ES_CONTINUOUS | ES_SYSTEM_REQUIRED
        ctypes.windll.kernel32.SetThreadExecutionState(flags)
    except Exception:
        pass


def beep():
    try:
        import winsound
        for _ in range(3):
            winsound.MessageBeep(winsound.MB_ICONASTERISK)
            time.sleep(0.4)
    except Exception:
        pass


def hms(seconds):
    s = int(seconds)
    return f"{s // 3600:02d}:{(s % 3600) // 60:02d}:{s % 60:02d}"


def ts(seconds, srt=False):
    ms = int((seconds - int(seconds)) * 1000)
    s = int(seconds)
    h, rem = divmod(s, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}" if srt else f"{h:02d}:{m:02d}:{s:02d}"


def get_hint():
    """Topic words for Whisper: project\\hint.txt if it has text, else HINT."""
    try:
        with open(HINT_PATH, encoding="utf-8") as f:
            text = f.read().strip()
        if text:
            return text[:600]
    except OSError:
        pass
    return HINT.strip()


def build_paragraphs(segs):
    """Merge short segments into ~45-60s paragraphs with one timestamp each."""
    paras, cur, start = [], [], None
    for s in segs:
        if start is None:
            start = s["start"]
        mark = " [?]" if s.get("lp", 0) < UNSURE_LOGPROB else ""
        cur.append(s["text"] + mark)
        if s["end"] - start >= 45 and s["text"].rstrip().endswith((".", "?", "!", "।")):
            paras.append(f"[{ts(start)}] " + " ".join(cur))
            cur, start = [], None
    if cur:
        paras.append(f"[{ts(start)}] " + " ".join(cur))
    return paras


def remove_loops(segs):
    """Whisper sometimes gets stuck repeating one line. Keep at most 2 in a row."""
    out, prev, run, dropped = [], None, 0, 0
    for s in segs:
        key = "".join(ch for ch in s["text"] if ch.isalnum())
        run = run + 1 if (key and key == prev) else 0
        prev = key
        if run >= 2:
            dropped += 1
            continue
        out.append(s)
    return out, dropped


# --------------------------------- model / audio ----------------------------------
def load_model(device):
    if device == "cuda":
        model = WhisperModel(MODEL, device="cuda", compute_type="float16")
    else:
        model = WhisperModel(
            MODEL, device="cpu", compute_type="int8", cpu_threads=os.cpu_count() or 4
        )
    _state.update(device=device, model=model)
    log(f"  Model ready on {device.upper()}")


def ensure_model():
    if _state["model"] is None:
        try:
            has_gpu = ctranslate2.get_cuda_device_count() > 0
        except Exception:
            has_gpu = False
        try:
            load_model("cuda" if has_gpu else "cpu")
        except Exception as e:
            log(f"  GPU load failed ({e}); using CPU (much slower)")
            load_model("cpu")


def media_duration(path):
    """Duration in seconds, read from ffmpeg's header info (None if unknown)."""
    p = subprocess.run([FFMPEG, "-i", path], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.?\d*)", p.stderr)
    if not m:
        return None
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def extract_audio(media, wav_path):
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-err_detect", "ignore_err",
           "-i", media, "-vn", "-ac", "1", "-ar", "16000"]
    if AUDIO_CLEANUP:
        cmd += ["-af", AUDIO_FILTER]
    p = subprocess.run(cmd + [wav_path], capture_output=True, text=True)
    if p.returncode != 0:
        if "does not contain any stream" in p.stderr:
            raise RuntimeError("this file has no audio track")
        raise RuntimeError(p.stderr.strip().splitlines()[-1] if p.stderr.strip() else "ffmpeg failed")


# ------------------------------- transcription ------------------------------------
def run_transcription(wav_path, slide_status, partial_path, hint):
    segments, info = _state["model"].transcribe(
        wav_path,
        language=LANGUAGE,
        task=TASK,
        beam_size=5,
        vad_filter=True,
        vad_parameters=dict(min_silence_duration_ms=500),
        condition_on_previous_text=True,
        initial_prompt=hint or None,
    )
    total = max(info.duration, 1)
    segs, last_print, last_save, t_start = [], 0.0, time.time(), time.time()
    for seg in segments:
        segs.append({
            "start": seg.start, "end": seg.end, "text": seg.text.strip(),
            "lp": getattr(seg, "avg_logprob", 0.0),
        })
        now = time.time()
        if now - last_print > 2:
            elapsed = now - t_start
            eta = ""
            if elapsed > 30 and seg.end > 0:
                eta = f"  ~{(total - seg.end) / (seg.end / elapsed) / 60:.0f} min left"
            sys.stdout.write(
                f"\r  Transcribing {seg.end / total * 100:5.1f}%  "
                f"({ts(seg.end)} / {ts(total)}){eta}  [slides: {slide_status['state']}]      "
            )
            sys.stdout.flush()
            last_print = now
        if now - last_save > 180:  # safety copy every 3 minutes
            try:
                write_text(partial_path, "\n\n".join(build_paragraphs(segs)))
            except OSError:
                pass
            last_save = now
    sys.stdout.write(f"\r  Transcribing 100.0%  ({ts(total)} / {ts(total)})                    \n")
    return segs, info.duration


def transcribe(wav_path, slide_status, partial_path, hint):
    ensure_model()
    try:
        return run_transcription(wav_path, slide_status, partial_path, hint)
    except Exception as e:
        if _state["device"] == "cuda":
            sys.stdout.write("\n")
            log(f"  GPU failed ({e}); retrying on CPU (much slower)...")
            load_model("cpu")
            return run_transcription(wav_path, slide_status, partial_path, hint)
        raise


def write_transcript(segs, out_dir, base):
    txt_path = os.path.join(out_dir, f"{base}_transcript.txt")
    srt_path = os.path.join(out_dir, f"{base}.srt")
    write_text(srt_path, "\n".join(
        f"{i}\n{ts(s['start'], True)} --> {ts(s['end'], True)}\n{s['text']}\n"
        for i, s in enumerate(segs, 1)
    ))
    write_text(txt_path, "\n\n".join(build_paragraphs(segs)))  # written last = "done" marker
    return txt_path


# ---------------------------------- slides ----------------------------------------
def run_slides(media, out_dir, status):
    """Runs in a background thread while the GPU transcribes."""
    status["state"] = "working"
    try:
        _, _, kept, frames = extract_slides.extract(
            media, out_dir, SLIDE_EVERY, SLIDE_WINDOW, SLIDE_THRESHOLD,
            verbose=False, low_priority=True,
        )
        status.update(state="done", kept=kept, frames=frames)
    except Exception as e:
        status.update(state="failed", error=str(e))


# --------------------------------- study pack -------------------------------------
def parse_transcript(txt_path):
    """Read paragraphs back from the transcript file: [(seconds, text), ...]."""
    raw = open(txt_path, encoding="utf-8").read().strip()
    paras = []
    for block in re.split(r"\n\s*\n", raw):
        m = re.match(r"\[(\d+):(\d+):(\d+)\]", block)
        if m:
            t = int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
            paras.append((t, block.strip()))
    return paras


def list_slides(out_dir, base):
    """Read saved slides back from their file names: [(number, seconds, path), ...]."""
    folder = os.path.join(out_dir, f"{base}_slides")
    slides = []
    for f in sorted(glob.glob(os.path.join(folder, "slide_*.jpg"))):
        m = re.match(r"slide_(\d+)_(\d+)-(\d+)-(\d+)\.jpg", os.path.basename(f))
        if m:
            t = int(m.group(2)) * 3600 + int(m.group(3)) * 60 + int(m.group(4))
            slides.append((int(m.group(1)), t, f))
    return slides


def build_pack(out_dir, base):
    """Cut the lecture into parts: transcript with slide markers + that part's slides PDF."""
    paras = parse_transcript(os.path.join(out_dir, f"{base}_transcript.txt"))
    slides = list_slides(out_dir, base)
    pack = os.path.join(out_dir, f"{base}_for_claude")
    shutil.rmtree(pack, ignore_errors=True)
    os.makedirs(pack)

    items = [(t, 0, "slide", (n, f)) for n, t, f in slides]
    items += [(t, 1, "para", text) for t, text in paras]
    items.sort(key=lambda x: (x[0], x[1]))  # slide marker comes before text at the same time

    length = PART_MINUTES * 60
    parts = {}
    for t, _, kind, payload in items:
        parts.setdefault(int(t // length), []).append((t, kind, payload))

    for idx in sorted(parts):
        a, b = idx * PART_MINUTES, (idx + 1) * PART_MINUTES
        lines = [
            f"LECTURE: {base}",
            f"PART {idx + 1}: minutes {a}-{b} of the lecture",
            "Lines like '>>> SLIDE 7 appears here <<<' show when a new slide/board "
            "page came on screen. The matching slides are in the PDF for this part "
            "(each page is labelled with its slide number). No marker means the same "
            "slide is still on screen.",
            "[?] after a sentence means the speech recognizer was unsure about it: "
            "double-check names, numbers and formulas there against the slide.",
            "",
        ]
        pdf_pages = []
        for t, kind, payload in parts[idx]:
            if kind == "slide":
                n, f = payload
                lines.append(f">>> SLIDE {n} appears here ({hms(t)}) <<<\n")
                img = Image.open(f).convert("RGB")
                d = ImageDraw.Draw(img)
                d.rectangle([0, 0, 190, 22], fill=(0, 0, 0))
                d.text((6, 5), f"slide {n}   {hms(t)}", fill=(255, 255, 255))
                pdf_pages.append(img)
            else:
                lines.append(payload + "\n")
        stem = os.path.join(pack, f"part{idx + 1}_min{a}-{b}")
        if pdf_pages:
            pdf_pages[0].save(
                stem + ".pdf", format="PDF", save_all=True,
                append_images=pdf_pages[1:], resolution=100,
            )
        write_text(stem + ".txt", "\n".join(lines))
    return len(parts), pack


# ---------------------------------- per video -------------------------------------
def prepare(media, executor):
    """Start the CPU work (audio extraction + slides) in the background."""
    base = os.path.splitext(os.path.basename(media))[0]
    out_dir = os.path.join(PROJECT, base)
    os.makedirs(out_dir, exist_ok=True)
    is_audio = media.lower().endswith(AUDIO_ONLY)
    prep = {"slide_future": None, "audio_future": None,
            "slide_status": {"state": "skipped"}, "wav": None}

    if not is_audio and not os.path.exists(os.path.join(out_dir, f"{base}_slides.pdf")):
        prep["slide_status"] = {"state": "queued"}
        prep["slide_future"] = executor.submit(run_slides, media, out_dir, prep["slide_status"])
    if not os.path.exists(os.path.join(out_dir, f"{base}_transcript.txt")):
        prep["wav"] = os.path.join(out_dir, "_audio.wav")
        prep["audio_future"] = executor.submit(extract_audio, media, prep["wav"])
    return prep


def process(media, prep):
    name = os.path.basename(media)
    base = os.path.splitext(name)[0]
    out_dir = os.path.join(PROJECT, base)
    txt_path = os.path.join(out_dir, f"{base}_transcript.txt")
    partial = os.path.join(out_dir, f"{base}_PARTIAL_transcript.txt")
    is_audio = media.lower().endswith(AUDIO_ONLY)
    slide_status = prep["slide_status"]
    ok = True

    if not is_audio and prep["slide_future"] is None:
        log("  Slides already exist - skipping")

    # ---- transcript (GPU) ----
    if prep["audio_future"] is None:
        log("  Transcript already exists - skipping")
    else:
        wav = prep["wav"]
        try:
            log("  Preparing audio...")
            prep["audio_future"].result()  # raises if extraction failed
            hint = get_hint()
            if hint:
                log(f"  Using topic hint: {hint[:70]}{'...' if len(hint) > 70 else ''}")
            segs, dur = transcribe(wav, slide_status, partial, hint)
            segs, dropped = remove_loops(segs)
            if dropped:
                log(f"  Removed {dropped} repeated line(s) (Whisper got stuck repeating)")
            if not segs:
                raise RuntimeError("no speech was found in this file")
            write_transcript(segs, out_dir, base)
            if os.path.exists(partial):
                os.remove(partial)
            unsure = sum(1 for s in segs if s["lp"] < UNSURE_LOGPROB)
            full = media_duration(media)
            if full and dur < full * 0.95:
                log(
                    f"  WARNING: file is {hms(full)} long but only {hms(dur)} of audio "
                    f"was found. The file's audio may be damaged or cut short."
                )
            log(f"  Saved transcript ({len(segs)} segments, {unsure} marked [?] as uncertain)")
        except Exception as e:
            ok = False
            log(f"  TRANSCRIPT FAILED: {e}")
            if os.path.exists(partial):
                log(f"  A partial transcript was saved: {partial}")
            if not isinstance(e, RuntimeError):  # RuntimeError = expected problem
                log(traceback.format_exc())
        finally:
            if wav and os.path.exists(wav):
                try:
                    os.remove(wav)
                except OSError:
                    pass

    # ---- wait for slides (usually already done by now) ----
    if prep["slide_future"] is not None:
        if slide_status["state"] in ("queued", "working"):
            log("  Waiting for slides to finish...")
        prep["slide_future"].result()
        if slide_status["state"] == "done":
            log(f"  Saved {slide_status['kept']} slides (from {slide_status['frames']} frames)")
            if slide_status["kept"] > 150:
                log("  Tip: many pages - raise SLIDE_THRESHOLD in auto_process.py (e.g. 12)")
        else:
            ok = False
            log(f"  SLIDES FAILED: {slide_status.get('error')}")

    # ---- study pack (transcript parts with slide markers) ----
    if os.path.exists(txt_path):
        pack_dir = os.path.join(out_dir, f"{base}_for_claude")
        if glob.glob(os.path.join(pack_dir, "part*.txt")):
            log("  Study pack already exists - skipping")
        else:
            try:
                n_parts, pack = build_pack(out_dir, base)
                log(f"  Saved study pack: {n_parts} part(s) in {os.path.basename(pack)}")
            except Exception as e:
                ok = False
                log(f"  STUDY PACK FAILED: {e}")
                log(traceback.format_exc())
    return ok, out_dir


def main():
    os.makedirs(PROJECT, exist_ok=True)
    if not os.path.exists(HINT_PATH):
        try:
            open(HINT_PATH, "w", encoding="utf-8").close()  # empty: you can fill it in
        except OSError:
            pass
    files = sorted(
        f
        for f in glob.glob(os.path.join(PROJECT, "*"))
        if os.path.isfile(f) and f.lower().endswith(MEDIA_EXT)
    )
    log("=" * 60)
    log(" Lecture auto-processor (accurate)  " + time.strftime("(%d %b %Y, %H:%M)"))
    log(f" Watching folder: {PROJECT}")
    log("=" * 60)
    if not files:
        log("\nNo videos found. Put your lecture video(s) in the folder above")
        log("and double-click run.bat again.")
        return

    log(f"Found {len(files)} file(s). Your PC will stay awake until this finishes.\n")
    t0 = time.time()
    results = []
    keep_awake(True)
    try:
        with ThreadPoolExecutor(max_workers=2) as executor:
            preps = {0: prepare(files[0], executor)}
            for i, media in enumerate(files):
                if i + 1 < len(files):  # get the next file's CPU work going now
                    preps[i + 1] = prepare(files[i + 1], executor)
                log(f"[{i + 1}/{len(files)}] {os.path.basename(media)}")
                t1 = time.time()
                try:
                    ok, out_dir = process(media, preps.pop(i))
                except Exception as e:  # one bad file must not stop the rest
                    ok = False
                    out_dir = os.path.join(PROJECT, os.path.splitext(os.path.basename(media))[0])
                    log(f"  UNEXPECTED ERROR: {e}")
                    log(traceback.format_exc())
                results.append((os.path.basename(media), ok, out_dir))
                log(f"  Finished in {(time.time() - t1) / 60:.1f} min\n")
    except KeyboardInterrupt:
        log("\nStopped by you (Ctrl+C). Finished videos are saved; run again to continue.")
    finally:
        keep_awake(False)

    log("=" * 60)
    log(f" All done in {(time.time() - t0) / 60:.1f} min")
    for name, ok, out_dir in results:
        log(f"  {'OK    ' if ok else 'FAILED'} {name}  ->  {out_dir}")
    log("=" * 60)
    beep()


if __name__ == "__main__":
    main()
