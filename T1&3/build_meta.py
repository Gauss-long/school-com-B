#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
build_meta.py
用途：
  扫描与脚本同级的目录： ./附件六：训练数据/
  为每个音频生成一行 meta（path,label,group,split），并按“歌手内随机抽取比例”划分 holdout。

标签规则（按顶层文件夹=歌手）：
  AI=1：alice, china_vocaloid, game, gugugaga, ikun, manbo, yiwu
  人类=0：hanser, tianyi_daddy, xiangsi, xiexiemiao~

默认：
  holdout_ratio = 0.15  （每个歌手内随机抽 15% 作为 holdout）
  随机种子 = 42

用法：
  python build_meta.py
  python build_meta.py --data_root "附件六：训练数据" --out_csv "meta.csv" --holdout_ratio 0.2 --seed 123

输出：
  meta.csv  (UTF-8-SIG，方便 Excel 打开)
  列：path,label,group,split
"""
import argparse
import csv
import random
from pathlib import Path

# ===== 你提供的固定映射（歌手=顶层文件夹名） =====
AI_FOLDERS = {
    "alice",
    "china_vocaloid",
    "game",
    "gugugaga",
    "ikun",
    "manbo",
    "yiwu",
}
HUMAN_FOLDERS = {
    "hanser",
    "tianyi_daddy",
    "xiangsi",
    "xiexiemiao~",
}

AUDIO_EXTS = {".mp3", ".aac", ".m4a", ".wav", ".flac", ".ogg"}  # 扫描范围（原始主要是 mp3/aac）

def scan_data(root: Path):
    """
    返回 {singer: [Path,...]} 的字典，仅收集支持的音频后缀。
    """
    buckets = {}
    for top in root.iterdir():
        if not top.is_dir():
            continue
        singer = top.name
        # 仅处理在映射表中的 11 个文件夹（避免误扫其它文件夹）
        if singer not in AI_FOLDERS and singer not in HUMAN_FOLDERS:
            continue
        files = []
        for p in top.rglob("*"):
            if p.is_file() and p.suffix.lower() in AUDIO_EXTS and not p.name.startswith("._"):
                files.append(p)
        if files:
            buckets[singer] = sorted(files)
    return buckets

def decide_label(singer: str) -> int:
    if singer in AI_FOLDERS:
        return 1
    if singer in HUMAN_FOLDERS:
        return 0
    raise ValueError(f"未知歌手（不在映射里）: {singer}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", type=str, default="附件六：训练数据",
                    help="包含 11 个歌手子文件夹的根目录（默认与脚本同级的“附件六：训练数据”）")
    ap.add_argument("--out_csv", type=str, default="meta.csv",
                    help="输出 CSV 文件名（默认 meta.csv）")
    ap.add_argument("--holdout_ratio", type=float, default=0.15,
                    help="每个歌手内抽取到 holdout 的比例（0~1），默认 0.15")
    ap.add_argument("--seed", type=int, default=42, help="随机种子")
    args = ap.parse_args()

    data_root = Path(args.data_root).resolve()
    if not data_root.exists():
        raise SystemExit(f"未找到数据目录：{data_root}")

    # 扫描
    buckets = scan_data(data_root)
    if not buckets:
        raise SystemExit("未扫描到任何音频文件，请检查目录结构与后缀。")

    # 统计
    total_files = sum(len(v) for v in buckets.values())
    print(f"[INFO] 歌手文件夹数：{len(buckets)}，音频总数：{total_files}")

    # 随机性
    rng = random.Random(args.seed)

    rows = []
    for singer, files in buckets.items():
        label = decide_label(singer)
        n = len(files)
        k = max(1, int(round(n * args.holdout_ratio))) if 0 < args.holdout_ratio < 1 else 0

        # 生成索引并抽样 holdout
        idxs = list(range(n))
        rng.shuffle(idxs)
        hold_idx = set(idxs[:k])

        # 逐条写行
        for i, p in enumerate(files):
            # 相对路径（相对于 data_root），统一用正斜杠
            rel = p.relative_to(data_root).as_posix()
            split = "holdout" if i in hold_idx else "train"
            rows.append({
                "path": rel,
                "label": label,
                "group": singer,
                "split": split
            })

        print(f"[OK] {singer:15s} | label={label} | files={n} | holdout={k}")

    # 写 CSV（UTF-8-SIG 便于 Excel）
    out_csv = Path(args.out_csv).resolve()
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["path", "label", "group", "split"])
        w.writeheader()
        for r in rows:
            w.writerow(r)

    print(f"[DONE] 已写出：{out_csv}")
    print("       列：path,label,group,split")
    print("下一步：")
    print("  1) 转码：python prep_audio.py --in_root \"附件六：训练数据\" --out_root data/wav16k --meta_csv meta.csv --list_col path")
    print("  2) 特征：python extract_features.py --wav_root data/wav16k --out_root data/features --meta_csv meta.csv --list_col path --use_wavlm")
    print("  3) 训练：python train_eval.py --feat_root data/features --meta_csv meta.csv --out_dir runs/exp1 --models LR LinearSVM XGB MLP")

if __name__ == "__main__":
    main()
