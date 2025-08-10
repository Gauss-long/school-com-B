#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
val_cnn.py
- 从同级目录导入 extract_features_cnn 的特征函数
- 读取训练导出的 runs/exp2/final_cnn.pt（由 train_cnn.py 生成）
- 对 val_music 目录下的 MP3/AAC 逐文件打分并导出 {team_id}_val.xlsx（“附件二”格式）

用法：
  python val_cnn.py --team_id T1234 --model_path runs/exp2/final_cnn.pt --in_dir val_music --device cuda
"""
import os, sys, argparse, warnings
from pathlib import Path
import numpy as np
import pandas as pd
import librosa
import torch
import torch.nn as nn
import torch.nn.functional as F

# —— 从同目录导入特征函数 —— #
try:
    from extract_features_cnn import compute_logmel, sliding_chunks, norm_per_chunk
except Exception as e:
    print(f"[FATAL] 无法导入 extract_features_cnn.py: {e}", file=sys.stderr)
    sys.exit(1)

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)

AUDIO_EXTS = {".mp3", ".aac"}

class SmallCNN(nn.Module):
    """需与 train_cnn.py 中的 SmallCNN 一致。"""
    def __init__(self, in_ch=1, base=32, dropout=0.2):
        super().__init__()
        def block(cin, cout):
            return nn.Sequential(
                nn.Conv2d(cin, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
                nn.MaxPool2d(2)
            )
        self.backbone = nn.Sequential(block(1, base), block(base, base*2), block(base*2, base*4))
        self.head = nn.Sequential(nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(dropout), nn.Linear(base*4, 1))
    def forward(self, x):  # x: [B,1,F,T]
        z = self.backbone(x)
        z = self.head(z).squeeze(1)  # logits
        return z

def list_audio(in_dir: Path):
    files = []
    for p in sorted(in_dir.iterdir(), key=lambda x: x.name):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            files.append(p)
    return files

def song_score(model, y, sr, ex_cfg, device):
    """
    根据 ckpt['extract'] 中的参数在线生成谱图->切块->模型打分->聚合
    ex_cfg 期望键：n_mels,n_fft,hop,window_sec,stride_sec,fmin,fmax
    """
    n_mels = ex_cfg.get("n_mels", 128)
    n_fft  = ex_cfg.get("n_fft", 1024)
    hop    = ex_cfg.get("hop", 256)
    fmin   = ex_cfg.get("fmin", 20.0)
    fmax   = ex_cfg.get("fmax", 8000.0)
    window_sec = ex_cfg.get("window_sec", 4.0)
    stride_sec = ex_cfg.get("stride_sec", 2.0)

    # 生成 log-Mel
    S = compute_logmel(y, sr, n_mels=n_mels, n_fft=n_fft, hop=hop, fmin=fmin, fmax=fmax)  # [F,T]

    # 切块
    frames_win = int(round(window_sec * sr / hop))
    frames_hop = int(round(stride_sec * sr / hop))
    chunks = sliding_chunks(S, frames_win, frames_hop, min_frames=max(frames_win, 8))
    if not chunks:  # 太短，兜底：右侧 pad 到窗口长度
        pad_T = max(0, frames_win - S.shape[1])
        if pad_T > 0:
            S = np.pad(S, ((0,0),(0,pad_T)), mode="edge")
        chunks = [S[:, :frames_win]]

    # 逐块标准化 + 模型前向
    xs = [norm_per_chunk(c)[None, ...] for c in chunks]  # list of [1,F,T]
    X = np.stack(xs, axis=0).astype(np.float32)          # [N,1,F,T]
    with torch.no_grad():
        xb = torch.from_numpy(X).to(device)
        logits = model(xb)                 # [N]
        probs = torch.sigmoid(logits).float().cpu().numpy()
    return probs  # per-chunk scores

def aggregate(scores, mode="mean", topk=5):
    if mode == "mean":
        return float(np.mean(scores))
    elif mode == "topk":
        k = min(topk, len(scores))
        return float(np.mean(sorted(scores, reverse=True)[:k]))
    else:
        raise ValueError("agg must be 'mean' or 'topk'")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team_id", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--in_dir", default="val_music")
    ap.add_argument("--device", default="cuda", choices=["cuda","cpu"])
    ap.add_argument("--sr", type=int, default=16000)
    ap.add_argument("--out", default=None, help="输出xlsx路径，默认 {team_id}_val.xlsx")
    args = ap.parse_args()

    in_dir = Path(args.in_dir)
    if not in_dir.exists():
        print(f"[FATAL] 找不到目录：{in_dir}", file=sys.stderr); sys.exit(2)

    ckpt = torch.load(args.model_path, map_location="cpu")
    arch = ckpt.get("arch", {"in_ch":1,"base":32,"dropout":0.2})
    ex_cfg = ckpt.get("extract", {"n_mels":128,"n_fft":1024,"hop":256,"window_sec":4,"stride_sec":2,"fmin":20,"fmax":8000})
    agg   = ckpt.get("agg", "mean")
    topk  = ckpt.get("topk", 5)

    device = torch.device(args.device if (args.device=="cuda" and torch.cuda.is_available()) else "cpu")
    model = SmallCNN(**arch).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    files = list_audio(in_dir)
    if not files:
        print(f"[FATAL] {in_dir} 下没有 mp3/aac", file=sys.stderr); sys.exit(2)

    rows = []
    for i, p in enumerate(files, 1):
        stem = p.stem
        try:
            # 读音频（自动降采样到 sr）
            y, sr = librosa.load(str(p), sr=args.sr, mono=True)
            if y is None or y.size == 0:
                raise RuntimeError("解码为空")
            # 打分
            sc_chunks = song_score(model, y, sr, ex_cfg, device)
            sc = aggregate(sc_chunks, mode=agg, topk=topk)
            pred = 1 if sc >= 0.5 else 0  # 无阈值时默认0.5
            rows.append({"编号": stem, "预测": pred})
        except Exception as e:
            print(f"[WARN] {p.name}: {e}", file=sys.stderr)
            rows.append({"编号": stem, "预测": 0})
        if i % 20 == 0:
            print(f"... {i}/{len(files)} processed")

    df = pd.DataFrame(rows)
    out_xlsx = args.out if args.out else f"{args.team_id}_val.xlsx"
    try:
        with pd.ExcelWriter(out_xlsx, engine="xlsxwriter") as writer:
            df.to_excel(writer, index=False, sheet_name="Sheet1")
        print(f"[OK] 写出：{Path(out_xlsx).resolve()}")
    except Exception as e:
        print(f"ERROR: 写入 Excel 失败：{e}", file=sys.stderr)
        print("提示：pip install xlsxwriter", file=sys.stderr)
        sys.exit(3)

if __name__ == "__main__":
    main()
