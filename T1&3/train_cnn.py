#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_cnn.py
读取 features_cnn/*.chunk*.npy（[1, F, T]），训练轻量 CNN，按 group 做 CV；
块级分数聚合为歌级分数（mean 或 top-k），输出 runs/exp2/final_cnn.pt 与 summary.json
"""
import argparse, os, sys, json, math, random, glob
from pathlib import Path
import numpy as np
import pandas as pd
from collections import defaultdict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torch.cuda.amp import autocast, GradScaler
from tqdm import tqdm

from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit, LeaveOneGroupOut
from sklearn.metrics import roc_auc_score, roc_curve, f1_score, accuracy_score

# ---- 加速：cuDNN 卷积算法寻优 ----
torch.backends.cudnn.benchmark = True

def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)

def list_chunks_for_song(feat_root, rel_path):
    base = os.path.join(feat_root, os.path.splitext(rel_path)[0])
    return sorted(glob.glob(base + ".chunk*.npy"))

class ChunkDataset(Dataset):
    def __init__(self, rows, feat_root, specaugment_p=0.0):
        self.items = []
        for r in rows:
            chunks = list_chunks_for_song(feat_root, r["path"])
            for cp in chunks:
                self.items.append({"cp": cp, "label": int(r["label"]), "group": str(r["group"]), "song": str(r["path"])})
        self.specaugment_p = specaugment_p

    def __len__(self): return len(self.items)

    def _specaugment(self, x):
        if random.random() > self.specaugment_p: return x
        x = x.copy()           # [1,F,T]
        F, T = x.shape[1], x.shape[2]
        f = random.randint(8, 16); f0 = random.randint(0, max(0, F-f)); x[:, f0:f0+f, :] = 0
        t = random.randint(16, 32); t0 = random.randint(0, max(0, T-t)); x[:, :, t0:t0+t] = 0
        return x

    def __getitem__(self, idx):
        it = self.items[idx]
        x = np.load(it["cp"]).astype(np.float32)  # [1,F,T]
        x = self._specaugment(x)
        y = np.array([it["label"]], dtype=np.float32)
        return torch.from_numpy(x), torch.from_numpy(y), it["group"], it["song"]

class SmallCNN(nn.Module):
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
    def forward(self, x):  # x:[B,1,F,T]
        z = self.backbone(x)
        z = self.head(z).squeeze(1)
        return z  # logits

def safe_auc(y_true, y_score):
    u = np.unique(y_true)
    if len(u) < 2: return float("nan")
    return float(roc_auc_score(y_true, y_score))

def compute_eer(y_true, y_score):
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return float("nan"), float("nan")
    fpr, tpr, thr = roc_curve(y_true, y_score)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    return float((fpr[idx] + fnr[idx]) / 2), float(thr[idx])

def youden_thr(y_true, y_score):
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2: return 0.5
    fpr, tpr, thr = roc_curve(y_true, y_score); j = tpr - fpr; k = int(np.argmax(j))
    return float(thr[k])

def build_cv(df, strategy="sgkf", folds=3, repeats=10, val_size=0.25, safe=True, seed=42):
    X = np.zeros((len(df),1)); y = df["label"].astype(int).values; g = df["group"].astype(str).values
    splits = []; rng = np.random.RandomState(seed)
    if strategy == "sgkf":
        tries = 0
        while True:
            tmp, bad = [], False
            cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=rng.randint(0,10**9))
            for tr, va in cv.split(X, y, g):
                if safe and (len(np.unique(y[va]))<2 or len(np.unique(y[tr]))<2): bad=True; break
                tmp.append((tr, va))
            if not bad or tries>200: splits = tmp; break
            tries += 1
    elif strategy == "gss":
        gss = GroupShuffleSplit(n_splits=repeats, test_size=val_size, random_state=seed)
        for tr, va in gss.split(X, y, g):
            if safe and (len(np.unique(y[va]))<2 or len(np.unique(y[tr]))<2): continue
            splits.append((tr, va))
        if not splits:
            splits = [(tr, va) for tr, va in gss.split(X, y, g)]
    else:
        logo = LeaveOneGroupOut()
        for tr, va in logo.split(X, y, g):
            if safe and (len(np.unique(y[va]))<2 or len(np.unique(y[tr]))<2): continue
            splits.append((tr, va))
    return splits

def aggregate_song(scores, songs, agg="mean", topk=5):
    by_song = defaultdict(list)
    for s, sg in zip(scores, songs):
        by_song[sg].append(float(s))
    song_scores = {}
    for sg, arr in by_song.items():
        if agg == "mean":
            song_scores[sg] = float(np.mean(arr))
        elif agg == "topk":
            k = min(topk, len(arr)); song_scores[sg] = float(np.mean(sorted(arr, reverse=True)[:k]))
        else:
            raise ValueError("agg must be 'mean' or 'topk'")
    return song_scores

def eval_song_level(model, dl, device, agg="mean", topk=5):
    model.eval()
    all_scores, all_songs, all_labels = [], [], {}
    with torch.no_grad():
        for xb, yb, _, songs in dl:
            xb = xb.to(device, non_blocking=True); yb = yb.to(device, non_blocking=True).view(-1)
            logits = model(xb)
            sc = torch.sigmoid(logits).float().cpu().numpy().tolist()
            all_scores.extend(sc); all_songs.extend(songs)
            for i, sg in enumerate(songs):
                all_labels[sg] = int(yb[i].item())
    song_scores = aggregate_song(all_scores, all_songs, agg=agg, topk=topk)
    sid = sorted(song_scores.keys())
    y_true = [all_labels[s] for s in sid]
    y_score = [song_scores[s] for s in sid]
    auc = safe_auc(y_true, y_score)
    thr = youden_thr(y_true, y_score)
    y_hat = [1 if s>=thr else 0 for s in y_score]
    acc = float(accuracy_score(y_true, y_hat))
    f1 = float(f1_score(y_true, y_hat, zero_division=0))
    eer, thr_eer = compute_eer(y_true, y_score)
    return {"auc": auc, "f1": f1, "acc": acc, "eer": eer, "thr_youden": thr, "thr_eer": thr_eer}, {"scores": song_scores, "labels": all_labels}

def train_one_fold(model, dl_tr, dl_va, epochs, device, lr, wd, agg, topk, use_amp: bool, fold_idx: int):
    model = model.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    scaler = GradScaler(enabled=use_amp)
    best = {"auc": -1, "state": None}

    for ep in range(epochs):
        model.train()
        for xb, yb, _, _ in tqdm(dl_tr, desc=f"[Fold {fold_idx}] Epoch {ep+1}/{epochs}", leave=False):
            xb = xb.to(device, non_blocking=True); yb = yb.to(device, non_blocking=True).view(-1)
            opt.zero_grad(set_to_none=True)
            with autocast(enabled=use_amp):
                logits = model(xb)
                loss = F.binary_cross_entropy_with_logits(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

        # 验证：选 AUC 最好的权重
        res_va, _ = eval_song_level(model, dl_va, device, agg=agg, topk=topk)
        if not math.isnan(res_va["auc"]) and res_va["auc"] > best["auc"]:
            best["auc"] = res_va["auc"]
            best["state"] = {k: v.cpu() for k,v in model.state_dict().items()}
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    return model

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_root", required=True)
    ap.add_argument("--meta_csv", required=True)
    ap.add_argument("--out_dir", required=True)

    ap.add_argument("--cv_strategy", choices=["sgkf","gss","logo"], default="sgkf")
    ap.add_argument("--cv_folds", type=int, default=3)
    ap.add_argument("--cv_repeats", type=int, default=10)
    ap.add_argument("--gss_val_size", type=float, default=0.25)
    ap.add_argument("--cv_safe", action="store_true")

    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight_decay", type=float, default=1e-4)
    ap.add_argument("--specaugment_p", type=float, default=0.5)
    ap.add_argument("--agg", choices=["mean","topk"], default="mean")
    ap.add_argument("--topk", type=int, default=5)

    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda")

    # ---- 加速相关新参数 ----
    ap.add_argument("--num_workers", type=int, default=2)
    ap.add_argument("--prefetch_factor", type=int, default=2)
    ap.add_argument("--amp", action="store_true")

    args = ap.parse_args()
    set_seed(args.seed)
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(args.meta_csv)
    if "group" not in df.columns:
        df["group"] = df["path"].astype(str).apply(lambda p: os.path.dirname(p).split("/")[0].split("\\")[0])
    if "split" not in df.columns:
        df["split"] = "train"

    df_tr = df[df["split"].astype(str).str.lower()=="train"].copy().reset_index(drop=True)
    df_h  = df[df["split"].astype(str).str.lower()=="holdout"].copy().reset_index(drop=True)

    # 过滤无 chunk 的样本
    has_feat = lambda r: len(list_chunks_for_song(args.feat_root, r["path"]))>0
    df_tr = df_tr[df_tr.apply(has_feat, axis=1)]
    df_h  = df_h[df_h.apply(has_feat, axis=1)]

    # CV：基于歌的 stratified-group
    if args.cv_strategy == "sgkf":
        splits = build_cv(df_tr, "sgkf", args.cv_folds, safe=args.cv_safe, seed=args.seed)
    elif args.cv_strategy == "gss":
        splits = build_cv(df_tr, "gss", args.cv_folds, repeats=args.cv_repeats, val_size=args.gss_val_size, safe=args.cv_safe, seed=args.seed)
    else:
        splits = build_cv(df_tr, "logo", args.cv_folds, safe=args.cv_safe, seed=args.seed)

    # ---- DataLoader 构造器（并行 + 预取 + 固定 worker）----
    def make_loader(ds, shuffle):
        return DataLoader(
            ds,
            batch_size=args.batch_size,
            shuffle=shuffle,
            num_workers=args.num_workers,
            pin_memory=True,
            persistent_workers=(args.num_workers > 0),
            prefetch_factor=(args.prefetch_factor if args.num_workers > 0 else None)
        )

    fold_summaries = []
    device = torch.device(args.device if torch.cuda.is_available() and args.device=="cuda" else "cpu")

    for fold_id, (tr_idx, va_idx) in enumerate(splits, 1):
        tr_rows = df_tr.iloc[tr_idx][["path","label","group"]].to_dict(orient="records")
        va_rows = df_tr.iloc[va_idx][["path","label","group"]].to_dict(orient="records")

        ds_tr = ChunkDataset(tr_rows, args.feat_root, specaugment_p=args.specaugment_p)
        ds_va = ChunkDataset(va_rows, args.feat_root, specaugment_p=0.0)
        dl_tr = make_loader(ds_tr, shuffle=True)
        dl_va = make_loader(ds_va, shuffle=False)

        model = SmallCNN()
        model = train_one_fold(model, dl_tr, dl_va, args.epochs, device, args.lr, args.weight_decay, args.agg, args.topk, use_amp=args.amp, fold_idx=fold_id)
        res_va, _ = eval_song_level(model, dl_va, device, agg=args.agg, topk=args.topk)
        print(f"[CV Fold {fold_id}] {json.dumps(res_va, ensure_ascii=False)}")
        fold_summaries.append(res_va)

    # 汇总
    def mean_of(key):
        vals = [r[key] for r in fold_summaries if not math.isnan(r[key])]
        return float(np.mean(vals)) if vals else float("nan")
    cv_summary = {
        "auc_mean": mean_of("auc"),
        "f1_mean": mean_of("f1"),
        "acc_mean": mean_of("acc"),
        "eer_mean": mean_of("eer"),
        "folds": len(fold_summaries),
        "agg": args.agg,
        "topk": args.topk,
    }
    print("\n=== CV summary ==="); print(json.dumps(cv_summary, indent=2, ensure_ascii=False))

    # 全量 train 重训
    ds_full = ChunkDataset(df_tr[["path","label","group"]].to_dict(orient="records"), args.feat_root, specaugment_p=args.specaugment_p)
    dl_full = make_loader(ds_full, shuffle=True)

    model_final = SmallCNN().to(device)
    opt = torch.optim.AdamW(model_final.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scaler = GradScaler(enabled=args.amp)
    for ep in range(args.epochs):
        model_final.train()
        for xb, yb, _, _ in tqdm(dl_full, desc=f"[Full] Epoch {ep+1}/{args.epochs}", leave=False):
            xb = xb.to(device, non_blocking=True); yb = yb.to(device, non_blocking=True).view(-1)
            opt.zero_grad(set_to_none=True)
            with autocast(enabled=args.amp):
                logits = model_final(xb)
                loss = F.binary_cross_entropy_with_logits(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()

    # holdout
    holdout_report = None
    if len(df_h)>0:
        ds_h = ChunkDataset(df_h[["path","label","group"]].to_dict(orient="records"), args.feat_root, specaugment_p=0.0)
        dl_h = make_loader(ds_h, shuffle=False)
        holdout_report, _ = eval_song_level(model_final, dl_h, device, agg=args.agg, topk=args.topk)
        print("\n=== Holdout report ==="); print(json.dumps(holdout_report, indent=2, ensure_ascii=False))

    # 保存
    torch.save({
        "state_dict": model_final.state_dict(),
        "arch": {"in_ch":1, "base":32, "dropout":0.2},
        "extract": {"n_mels":128, "n_fft":1024, "hop":256, "window_sec":4, "stride_sec":2, "fmin":20, "fmax":8000},
        "agg": args.agg, "topk": args.topk
    }, os.path.join(args.out_dir, "final_cnn.pt"))
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({"cv": cv_summary, "folds": fold_summaries, "holdout": holdout_report}, f, indent=2, ensure_ascii=False)
    print(f"\nSaved: {os.path.join(args.out_dir, 'final_cnn.pt')}")
    print(f"      {os.path.join(args.out_dir, 'summary.json')}")

if __name__ == "__main__":
    main()
