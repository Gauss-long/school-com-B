#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_features_cnn.py
从 WAV 提取二维 log-Mel 频谱，并按滑窗切块保存为 .npy（形状 [1, n_mels, T]）
输出路径镜像 wav_root，文件名追加 .chunk{idx}.npy
"""
import argparse, os, sys, warnings
from pathlib import Path
import numpy as np
import librosa

warnings.filterwarnings("ignore")

def compute_logmel(y, sr, n_mels, n_fft, hop, fmin, fmax):
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, n_fft=n_fft,
                                       hop_length=hop, fmin=fmin, fmax=fmax, power=2.0)
    S = librosa.power_to_db(S, ref=np.max)
    return S.astype(np.float32)  # [n_mels, T]

def sliding_chunks(S, frames_win, frames_hop, min_frames=64):
    T = S.shape[1]
    if T < min_frames:
        return []
    chunks = []
    if T <= frames_win:
        pad_T = max(0, frames_win - T)
        if pad_T > 0:
            S2 = np.pad(S, ((0,0),(0,pad_T)), mode='edge')
            chunks.append(S2[:, :frames_win])
        else:
            chunks.append(S[:, :frames_win])
        return chunks
    for start in range(0, T - frames_win + 1, frames_hop):
        end = start + frames_win
        chunks.append(S[:, start:end])
    if (T - frames_win) % frames_hop != 0:
        chunks.append(S[:, -frames_win:])
    return chunks

def norm_per_chunk(X):
    # 逐块标准化（按频带），更稳
    mu = X.mean(axis=1, keepdims=True)
    sd = X.std(axis=1, keepdims=True) + 1e-6
    return ((X - mu) / sd).astype(np.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav_root", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--n_mels", type=int, default=128)
    ap.add_argument("--n_fft", type=int, default=1024)
    ap.add_argument("--hop", type=int, default=256)
    ap.add_argument("--fmin", type=float, default=20.0)
    ap.add_argument("--fmax", type=float, default=8000.0)
    ap.add_argument("--window_sec", type=float, default=4.0)
    ap.add_argument("--stride_sec", type=float, default=2.0)
    ap.add_argument("--min_frames", type=int, default=128)
    args = ap.parse_args()

    wav_root = Path(args.wav_root)
    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    wavs = sorted([p for p in wav_root.rglob("*.wav")])
    if not wavs:
        print("No WAV files found.", file=sys.stderr); sys.exit(2)

    frames_win = int(round(args.window_sec * args.sr / args.hop))
    frames_hop = int(round(args.stride_sec * args.sr / args.hop))

    total_chunks = 0
    for i, wp in enumerate(wavs):
        rel = wp.relative_to(wav_root)
        out_base = out_root / rel.with_suffix("")
        out_base.parent.mkdir(parents=True, exist_ok=True)
        try:
            y, sr = librosa.load(str(wp), sr=args.sr, mono=True)
            S = compute_logmel(y, sr, args.n_mels, args.n_fft, args.hop, args.fmin, args.fmax)
            chunks = sliding_chunks(S, frames_win, frames_hop, args.min_frames)
            for k, ck in enumerate(chunks):
                ck = norm_per_chunk(ck)
                arr = ck[None, :, :]  # [1, F, T]
                np.save(f"{out_base}.chunk{k:03d}.npy", arr.astype(np.float32))
                total_chunks += 1
        except Exception as e:
            print(f"[WARN] {rel}: {e}", file=sys.stderr)

        if (i+1) % 50 == 0:
            print(f"... {i+1}/{len(wavs)} wavs processed (chunks so far: {total_chunks})")

    print(f"Done. wavs={len(wavs)}, total_chunks={total_chunks}, out_root={out_root}")

if __name__ == "__main__":
    main()
