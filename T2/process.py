#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量将同目录下的 pre_dataset/ 内的 aac/mp3（也可支持常见音频）
转为 WAV 并输出到同级目录 dataset/。

默认保持原声道与采样率（可通过参数修改），输出为 16-bit PCM WAV。

用法：
  # 最常用：当前脚本同目录存在 pre_dataset/
  python preprocess_audio.py

  # 指定采样率为 44100、强制立体声、覆盖已有文件
  python preprocess_audio.py --sr 44100 --channels stereo --overwrite

  # 自定义输入/输出目录
  python preprocess_audio.py --in_dir ./pre_dataset --out_dir ./dataset

依赖：需要已安装 ffmpeg 可执行文件（建议系统 PATH 可直接找到）。
在 Windows 可安装 ffmpeg 并将 bin 目录加入 PATH；
macOS 可用 `brew install ffmpeg`；Linux 根据发行版使用包管理器安装。
"""
from __future__ import annotations
import os
import sys
import csv
import shutil
import argparse
import subprocess
from pathlib import Path
from typing import List, Tuple

try:
    import soundfile as sf  # 仅用于写完后的信息核对
except Exception:
    sf = None

SUPPORTED_IN_EXTS = {".aac", ".mp3", ".m4a", ".ogg", ".flac", ".wav"}


def have_ffmpeg() -> bool:
    return shutil.which("ffmpeg") is not None and shutil.which("ffprobe") is not None


def ffprobe_audio_info(path: str) -> Tuple[int, int, float]:
    """返回 (sr, channels, duration_sec)；若失败返回 (0,0,0.0)。"""
    if shutil.which("ffprobe") is None:
        return 0, 0, 0.0
    cmd = [
        "ffprobe", "-v", "error", "-select_streams", "a:0",
        "-show_entries", "stream=sample_rate,channels:format=duration",
        "-of", "default=nw=1:nk=1", path,
    ]
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.STDOUT)
        parts = out.decode("utf-8", errors="ignore").strip().splitlines()
        # 预期顺序：sample_rate, channels, duration
        sr = int(parts[0]) if len(parts) > 0 and parts[0].isdigit() else 0
        ch = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else 0
        dur = float(parts[2]) if len(parts) > 2 else 0.0
        return sr, ch, dur
    except Exception:
        return 0, 0, 0.0


def convert_one(src: Path, dst: Path, sr: int, channels: str, bit_depth: int, overwrite: bool) -> bool:
    dst.parent.mkdir(parents=True, exist_ok=True)

    # 选择采样格式
    if bit_depth == 16:
        pcm = "pcm_s16le"
    elif bit_depth == 24:
        pcm = "pcm_s24le"
    elif bit_depth == 32:
        pcm = "pcm_s32le"
    else:
        raise ValueError("bit_depth 仅支持 16/24/32")

    cmd = [
        "ffmpeg",
        "-hide_banner", "-loglevel", "error",
        "-y" if overwrite else "-n",
        "-i", str(src),
        "-vn",  # 去除视频流
        "-acodec", pcm,
    ]

    if sr > 0:
        cmd += ["-ar", str(sr)]

    if channels == "mono":
        cmd += ["-ac", "1"]
    elif channels == "stereo":
        cmd += ["-ac", "2"]
    # channels=="keep" 时不设置 -ac，让 ffmpeg 按源文件声道写入

    cmd += [str(dst)]

    try:
        subprocess.check_call(cmd)
        return True
    except subprocess.CalledProcessError as e:
        print(f"[ERR] 转换失败: {src} -> {dst} ({e})")
        return False


def main():
    ap = argparse.ArgumentParser(description="将 pre_dataset/ 批量转为 WAV 存到 dataset/")
    ap.add_argument("--in_dir", default="pre_dataset", help="输入目录（默认 pre_dataset）")
    ap.add_argument("--out_dir", default="dataset", help="输出目录（默认 dataset）")
    ap.add_argument("--sr", type=int, default=0, help="目标采样率，0 表示保持原始采样率")
    ap.add_argument("--channels", choices=["keep", "mono", "stereo"], default="keep",
                    help="目标声道：keep=保持原始，mono=单声道，stereo=双声道")
    ap.add_argument("--bit_depth", type=int, default=16, choices=[16,24,32], help="WAV 位深，默认 16")
    ap.add_argument("--overwrite", action="store_true", help="如已存在输出文件则覆盖")

    args = ap.parse_args()

    in_dir = Path(args.in_dir).resolve()
    out_dir = Path(args.out_dir).resolve()

    if not in_dir.exists() or not in_dir.is_dir():
        print(f"[ERR] 输入目录不存在：{in_dir}")
        sys.exit(1)

    if not have_ffmpeg():
        print("[ERR] 未检测到 ffmpeg/ffprobe。请先安装并保证在系统 PATH 中可用。")
        sys.exit(2)

    files: List[Path] = [p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in SUPPORTED_IN_EXTS]
    files.sort()

    if not files:
        print(f"[WARN] 在 {in_dir} 未发现可处理的音频文件：{', '.join(sorted(SUPPORTED_IN_EXTS))}")
        sys.exit(0)

    manifest_rows = []

    print(f"[INFO] 共 {len(files)} 个音频，开始转换 -> {out_dir}")
    ok = 0
    for i, src in enumerate(files, 1):
        dst = out_dir / (src.stem + ".wav")
        print(f"[{i}/{len(files)}] {src.name} -> {dst.name}")

        src_sr, src_ch, src_dur = ffprobe_audio_info(str(src))
        success = convert_one(src, dst, sr=args.sr, channels=args.channels, bit_depth=args.bit_depth, overwrite=args.overwrite)
        if not success:
            manifest_rows.append([src.name, str(src), src_sr, src_ch, f"{src_dur:.3f}", "FAIL", "", "", ""])
            continue

        out_sr = out_ch = out_dur = ""
        if sf is not None:
            try:
                info = sf.info(str(dst))
                out_sr = info.samplerate
                out_ch = info.channels
                out_dur = info.frames / info.samplerate if info.samplerate else 0.0
            except Exception:
                pass

        ok += 1
        manifest_rows.append([
            src.name, str(src), src_sr, src_ch, f"{src_dur:.3f}",
            "OK", str(dst), out_sr, out_ch if out_ch != "" else ""
        ])

    # 写出清单 CSV
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.csv"
    try:
        with open(manifest_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["filename", "src_path", "src_sr", "src_channels", "src_duration_sec",
                        "status", "dst_path", "dst_sr", "dst_channels"])
            w.writerows(manifest_rows)
        print(f"[OK] 转换完成：{ok}/{len(files)} 成功；清单 => {manifest_path}")
    except Exception as e:
        print(f"[WARN] 写入清单失败：{e}")


if __name__ == "__main__":
    main()
