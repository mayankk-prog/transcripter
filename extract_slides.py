"""
Extract slides / board snapshots from a lecture video.

Standalone usage (in the transcriber venv):
    python extract_slides.py "C:\\Users\\you\\Downloads\\segment_0.mp4"
Options:
    --every 15        take one frame every 15 seconds (default 15)
    --window 6        blend this many frames together (6 x 15s = 90s) so that
                      a moving teacher disappears and the still board remains
    --threshold 8     how different a blended image must be to count as a new
                      slide. Lower = more pages, higher = fewer pages
    --out FOLDER      where to save results (default: next to the video)

Output: <name>_slides/ (images) and <name>_slides.pdf (one page per slide).
Also used by auto_process.py.
"""

import argparse
import glob
import os
import re
import shutil
import subprocess

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()


def fmt(seconds):
    s = int(seconds)
    return f"{s // 3600:02d}-{(s % 3600) // 60:02d}-{s % 60:02d}"


def _duration(video):
    p = subprocess.run([FFMPEG, "-i", video], capture_output=True, text=True)
    m = re.search(r"Duration:\s*(\d+):(\d+):(\d+\.?\d*)", p.stderr)
    if not m:
        return None
    return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + float(m.group(3))


def _grab_frames(video, tmp_dir, every, fast, low_priority):
    """Save one small JPEG every `every` seconds. fast=True decodes keyframes only."""
    cmd = [FFMPEG, "-y", "-loglevel", "error", "-err_detect", "ignore_err"]
    if fast:
        cmd += ["-skip_frame", "nokey"]  # skip decoding most frames = much faster
    cmd += [
        "-i", video,
        "-vf", f"fps=1/{every},scale=1280:-2",
        "-q:v", "3", os.path.join(tmp_dir, "f_%05d.jpg"),
    ]
    kw = {}
    if low_priority and os.name == "nt":
        kw["creationflags"] = 0x00004000  # BELOW_NORMAL: keeps the PC responsive
    p = subprocess.run(cmd, capture_output=True, text=True, **kw)
    return p.returncode == 0, p.stderr


def extract(video, out_parent=None, every=15.0, window=6, threshold=8.0,
            verbose=True, low_priority=False):
    """Extract distinct slides. Returns (pdf_path, images_dir, n_kept, n_frames)."""
    say = print if verbose else (lambda *a, **k: None)

    video = os.path.abspath(video)
    if not os.path.exists(video):
        raise FileNotFoundError(f"File not found: {video}")

    base = os.path.splitext(os.path.basename(video))[0]
    out_parent = os.path.abspath(out_parent or os.path.dirname(video))
    os.makedirs(out_parent, exist_ok=True)
    out_dir = os.path.join(out_parent, f"{base}_slides")
    tmp_dir = os.path.join(out_dir, "_tmp")
    shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(tmp_dir)

    say("  Extracting frames...")
    dur = _duration(video)
    expected = int(dur / every) if dur else None

    ok, err = _grab_frames(video, tmp_dir, every, True, low_priority)
    files = sorted(glob.glob(os.path.join(tmp_dir, "f_*.jpg")))
    if not ok or not files or (expected and len(files) < expected * 0.6):
        # Fast keyframe mode didn't work well for this file: do the careful pass.
        for f in files:
            os.remove(f)
        ok, err = _grab_frames(video, tmp_dir, every, False, low_priority)
        files = sorted(glob.glob(os.path.join(tmp_dir, "f_*.jpg")))
        if not files:
            tail = err.strip().splitlines()[-1] if err.strip() else "no frames produced"
            raise RuntimeError(f"No frames could be extracted ({tail})")
    say(f"  Got {len(files)} frames. Picking distinct slides...")

    # Blend each window of frames with a per-pixel median: things that move
    # (the teacher) vanish, things that stay (the slide/board) remain.
    kept, last = [], None
    w = max(1, int(window))
    for start in range(0, len(files), w):
        chunk = files[start:start + w]
        stack = np.stack([np.asarray(Image.open(f).convert("RGB")) for f in chunk])
        med = np.median(stack, axis=0).astype(np.uint8)
        img = Image.fromarray(med)
        small = np.asarray(img.convert("L").resize((96, 54)), dtype=np.float32)
        if last is None or np.abs(small - last).mean() > threshold:
            kept.append((start * every, img))
            last = small

    pages = []
    for n, (t, img) in enumerate(kept, 1):
        img.save(os.path.join(out_dir, f"slide_{n:03d}_{fmt(t)}.jpg"), quality=92)
        label = img.copy()
        d = ImageDraw.Draw(label)
        d.rectangle([0, 0, 190, 22], fill=(0, 0, 0))
        d.text((6, 5), f"{fmt(t).replace('-', ':')}  (slide {n})", fill=(255, 255, 255))
        pages.append(label)

    pdf_path = os.path.join(out_parent, f"{base}_slides.pdf")
    tmp_pdf = pdf_path + ".tmp"
    pages[0].save(tmp_pdf, format="PDF", save_all=True, append_images=pages[1:], resolution=100)
    os.replace(tmp_pdf, pdf_path)  # only appears once fully written
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return pdf_path, out_dir, len(kept), len(files)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video")
    ap.add_argument("--every", type=float, default=15.0)
    ap.add_argument("--window", type=int, default=6)
    ap.add_argument("--threshold", type=float, default=8.0)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    pdf, images, kept, frames = extract(
        args.video, args.out, args.every, args.window, args.threshold
    )
    print(f"\nDone: {kept} slides kept out of {frames} frames.")
    print(f"PDF:    {pdf}")
    print(f"Images: {images}")
    if kept > 150:
        print("Tip: that's a lot of pages - try --threshold 12 for fewer.")
    if kept < 5:
        print("Tip: very few pages - try --threshold 5 to catch more changes.")


if __name__ == "__main__":
    main()
