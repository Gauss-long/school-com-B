#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
prep_audio.py
Batch transcode mixed audio (mp3/aac/...) to 16kHz mono PCM WAV using ffmpeg.
Keeps folder structure. Skips up-to-date files.

Usage:
  python prep_audio.py --in_root "<input_dir>" --out_root "<wav_dir>" \
      --sr 16000 --channels 1 --sample_fmt s16 --num_workers 4
"""
import argparse, os, sys, subprocess, pathlib, time
from concurrent.futures import ThreadPoolExecutor, as_completed

AUDIO_EXTS = {'.mp3', '.aac', '.m4a', '.wav', '.flac', '.ogg', '.wma', '.mp4', '.mkv', '.webm'}

def has_ffmpeg():
    try:
        subprocess.run(["ffmpeg", "-version"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return True
    except Exception:
        return False

def find_inputs(in_root):
    for root, _, files in os.walk(in_root):
        for fn in files:
            ext = os.path.splitext(fn)[1].lower()
            if ext in AUDIO_EXTS:
                yield os.path.join(root, fn)

def transcode(in_path, out_path, sr=16000, ch=1, fmt="s16", overwrite=False):
    out_dir = os.path.dirname(out_path)
    os.makedirs(out_dir, exist_ok=True)
    if (not overwrite) and os.path.exists(out_path):
        try:
            if os.path.getmtime(out_path) >= os.path.getmtime(in_path):
                return "skip"
        except Exception:
            pass
    cmd = [
        "ffmpeg", "-y",
        "-i", in_path,
        "-ac", str(ch),
        "-ar", str(sr),
        "-sample_fmt", fmt,
        out_path
    ]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=True)
        return "ok"
    except subprocess.CalledProcessError as e:
        return f"fail:{e}"
    except Exception as e:
        return f"fail:{e}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_root", required=True, help="Root dir of original audio (mp3/aac/...)")
    ap.add_argument("--out_root", required=True, help="Root dir to write WAVs")
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--channels", type=int, default=1)
    ap.add_argument("--sample_fmt", type=str, default="s16")
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    if not has_ffmpeg():
        print("ERROR: ffmpeg not found in PATH. Please install ffmpeg.", file=sys.stderr)
        sys.exit(1)

    inputs = list(find_inputs(args.in_root))
    if not inputs:
        print("No audio files found.", file=sys.stderr)
        sys.exit(2)

    print(f"Found {len(inputs)} files. Transcoding to WAV under: {args.out_root}")
    futures = []
    ok=sk=fail=0
    with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
        for ip in inputs:
            rel = os.path.relpath(ip, args.in_root)
            rel_wo_ext = os.path.splitext(rel)[0]
            op = os.path.join(args.out_root, rel_wo_ext + ".wav")
            futures.append(ex.submit(transcode, ip, op, args.sr, args.channels, args.sample_fmt, args.overwrite))
        for f in as_completed(futures):
            r = f.result()
            if r=="ok": ok+=1
            elif r=="skip": sk+=1
            else: fail+=1
    print(f"Done. ok={ok}, skip={sk}, fail={fail}")

if __name__ == "__main__":
    main()
