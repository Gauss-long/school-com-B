#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
fix_meta_groups.py
把 meta.csv 重写为“按组不重叠”的 train/holdout 划分，防止组泄漏。

默认做法：
- 忽略原有 split，按 label=0/1 分层，从各自的组集合里抽取一部分组做 holdout（--holdout_frac）。
- 也可用 --by files 按“文件数量”近似达到目标占比。
- 也可用 --holdout_groups 手动指定 holdout 组（逗号分隔），覆盖自动抽样。

用法示例（自动分层抽样，约 20% 组进 holdout）：
  python fix_meta_groups.py --in_csv meta.csv --out_csv meta_groupdisjoint.csv --holdout_frac 0.2 --seed 42

用法示例（手动指定 holdout 的组）：
  python fix_meta_groups.py --in_csv meta.csv --out_csv meta_groupdisjoint.csv --holdout_groups alice,hanser,game
"""
import argparse, sys, os, math, json, random
import numpy as np
import pandas as pd

def infer_group_from_path(p):
    # 顶层目录名为 group（兼容 / 和 \ ）
    p = str(p)
    parts = p.replace("\\", "/").split("/")
    return parts[0] if parts else p

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in_csv", required=True)
    ap.add_argument("--out_csv", required=True)
    ap.add_argument("--holdout_frac", type=float, default=0.2, help="按组抽样时的目标比例（0~1）")
    ap.add_argument("--by", choices=["groups","files"], default="groups", help="抽样基准：按组数量 or 按文件数量近似")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--holdout_groups", type=str, default="", help="手动指定 holdout 的组（逗号分隔），指定后覆盖自动抽样")
    args = ap.parse_args()

    rng = np.random.RandomState(args.seed)
    df = pd.read_csv(args.in_csv)

    # 必要列检查与补齐
    if "path" not in df.columns or "label" not in df.columns:
        raise ValueError("meta.csv 必须包含列：path, label")
    if "group" not in df.columns:
        df["group"] = df["path"].apply(infer_group_from_path)

    # 组 -> label（若组内有混合标签，取多数并警告）
    gstats = (df.groupby(["group","label"])["path"].count()
                .reset_index(name="n"))
    # 每组选择多数标签
    maj = (gstats.sort_values(["group","n"], ascending=[True,False])
                  .drop_duplicates("group"))
    group2label = dict(zip(maj["group"], maj["label"]))
    # 检查是否存在组内混合标签
    mixed_groups = (gstats.groupby("group")["label"].nunique()>1)
    mixed_groups = mixed_groups[mixed_groups].index.tolist()
    if mixed_groups:
        print(f"[WARN] 发现 {len(mixed_groups)} 个组存在混合标签，将按多数标签处理，例如：{mixed_groups[:5]}...", file=sys.stderr)

    all_groups = sorted(df["group"].unique())
    groups_pos = [g for g in all_groups if group2label.get(g,1)==1]
    groups_neg = [g for g in all_groups if group2label.get(g,0)==0]

    # 如果手动指定 holdout 组，直接使用
    if args.holdout_groups.strip():
        manual = [g.strip() for g in args.holdout_groups.split(",") if g.strip()]
        unknown = [g for g in manual if g not in all_groups]
        if unknown:
            raise ValueError(f"--holdout_groups 包含未知组：{unknown}")
        hold_groups = set(manual)
    else:
        # 自动抽样：按 label 分层
        if args.by == "groups":
            n_pos = max(1, int(round(len(groups_pos)*args.holdout_frac))) if len(groups_pos)>0 else 0
            n_neg = max(1, int(round(len(groups_neg)*args.holdout_frac))) if len(groups_neg)>0 else 0
            pos_sel = rng.choice(groups_pos, size=min(n_pos, len(groups_pos)), replace=False).tolist() if len(groups_pos)>0 else []
            neg_sel = rng.choice(groups_neg, size=min(n_neg, len(groups_neg)), replace=False).tolist() if len(groups_neg)>0 else []
            hold_groups = set(pos_sel + neg_sel)
        else:
            # by files: 目标文件占比，贪心抽组直到达到目标
            total_files = len(df)
            target = total_files * args.holdout_frac
            # 分开正负组，随机顺序，再贪心累加组文件数
            df_counts = df.groupby("group")["path"].count().to_dict()
            rng.shuffle(groups_pos); rng.shuffle(groups_neg)
            sel = []
            s = 0
            # 先尽量平衡从正负里各取
            pos_i=neg_i=0
            while s < target and (pos_i < len(groups_pos) or neg_i < len(groups_neg)):
                take_pos = (pos_i < len(groups_pos))
                take_neg = (neg_i < len(groups_neg))
                if take_pos: 
                    g = groups_pos[pos_i]; pos_i+=1; sel.append(g); s += df_counts[g]
                if s>=target: break
                if take_neg:
                    g = groups_neg[neg_i]; neg_i+=1; sel.append(g); s += df_counts[g]
            hold_groups = set(sel)

    # 生成新的 split
    df["split"] = df["group"].apply(lambda g: "holdout" if g in hold_groups else "train")

    # 汇总与自检
    tr_groups = set(df[df["split"]=="train"]["group"].unique())
    ho_groups = set(df[df["split"]=="holdout"]["group"].unique())
    overlap = sorted(tr_groups & ho_groups)
    if overlap:
        raise RuntimeError(f"逻辑错误：train/holdout 仍有组重叠：{overlap}")

    # 打印报告
    rep = {
        "groups_total": len(all_groups),
        "groups_pos": len(groups_pos),
        "groups_neg": len(groups_neg),
        "holdout_groups": sorted(list(hold_groups)),
        "n_holdout_groups": len(hold_groups),
        "n_train_files": int((df["split"]=="train").sum()),
        "n_holdout_files": int((df["split"]=="holdout").sum()),
        "class_dist_train": df[df["split"]=="train"]["label"].value_counts().to_dict(),
        "class_dist_holdout": df[df["split"]=="holdout"]["label"].value_counts().to_dict(),
    }
    print(json.dumps(rep, ensure_ascii=False, indent=2))

    # 保存
    df.to_csv(args.out_csv, index=False, encoding="utf-8-sig")
    print(f"[DONE] 写出：{args.out_csv}")

if __name__ == "__main__":
    main()
