#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
train_eval.py  —  group-aware, safer CV, group-macro reporting

功能要点：
1) 读取 song-level .npy 特征与 meta.csv（列：path,label,group,split）
2) 仅用 split=="train" 做交叉验证选模型与阈值；再在全 train 重训最佳
3) 在 split=="holdout" 上做外部评估（含按组汇总 & 组宏平均）
4) 防泄漏：按 group 进行 CV；可选策略：
   - sgkf: StratifiedGroupKFold（默认）
   - gss : GroupShuffleSplit 重复多次（--cv_repeats）
   - logo: LeaveOneGroupOut（注意：如果每组只有单一标签，会导致验证集单类，指标可能无效）
5) --cv_safe：强制每折 train/val 都同时包含两类，不满足就重抽（最多若干次）
6) --max_per_group：限制每组用于训练的样本上限（缓和大组主导）
7) --report_group_macro：对 holdout 输出按组宏平均指标（避免被大组淹没）

用法示例：
  python train_eval.py --feat_root data/features --meta_csv meta.csv \
      --out_dir runs/exp1 --models LR LinearSVM XGB MLP \
      --cv_strategy sgkf --cv_folds 3 --cv_safe --report_group_macro \
      --max_per_group 120 --seed 42
"""
import argparse, os, sys, json, math, warnings, random
import numpy as np
import pandas as pd
from collections import defaultdict, Counter

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC, SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit, LeaveOneGroupOut
from sklearn.metrics import roc_auc_score, roc_curve, f1_score, accuracy_score
from sklearn.calibration import CalibratedClassifierCV
from joblib import dump

# 可选 XGBoost
try:
    from xgboost import XGBClassifier
    HAS_XGB = True
except Exception:
    HAS_XGB = False

# --------------------- 基础工具 --------------------- #
def set_seed(seed: int):
    if seed is None:
        return
    random.seed(seed)
    np.random.seed(seed)

def load_feature(feat_root, path_or_id):
    """把 meta 里的 path 映射到 .npy 文件并加载为 1D 向量。"""
    rel = os.path.splitext(str(path_or_id))[0].replace("\\", "/")
    p = os.path.join(feat_root, rel + ".npy")
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    return np.load(p)

def load_matrix(feat_root, rel_paths, labels=None, groups=None):
    """批量加载特征，自动跳过缺失项，返回对齐后的 X,y,g,paths。"""
    X, y2, g2, keep_paths = [], [], [], []
    missing = []
    for i, rp in enumerate(rel_paths):
        try:
            x = load_feature(feat_root, rp)
            X.append(x)
            if labels is not None: y2.append(int(labels[i]))
            if groups is not None: g2.append(str(groups[i]))
            keep_paths.append(rp)
        except Exception as e:
            missing.append((rp, str(e)))
    if missing:
        print(f"[WARN] missing features: {len(missing)} items (skipped)", file=sys.stderr)
        for k, (rp, msg) in enumerate(missing[:10]):
            print(f"   - {rp}: {msg}", file=sys.stderr)
        if len(missing) > 10:
            print("   ...", file=sys.stderr)
    X = np.vstack(X) if len(X)>0 else np.empty((0,0))
    y2 = np.array(y2) if labels is not None else None
    g2 = np.array(g2, dtype=object) if groups is not None else None
    return X, y2, g2, keep_paths

def safe_roc(y_true, y_score):
    """AUC 安全计算：单类返回 (nan)"""
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, y_score))

def compute_eer(y_true, y_score):
    """EER 安全计算：单类返回 (nan, nan)"""
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return float("nan"), float("nan")
    fpr, tpr, thr = roc_curve(y_true, y_score)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fpr - fnr))
    eer = (fpr[idx] + fnr[idx]) / 2
    eer_thr = thr[idx]
    return float(eer), float(eer_thr)

def youden_threshold(y_true, y_score):
    """Youden 阈值（单类时回退到 0.5）"""
    y_true = np.asarray(y_true)
    if len(np.unique(y_true)) < 2:
        return 0.5
    fpr, tpr, thr = roc_curve(y_true, y_score)
    j = tpr - fpr
    k = int(np.argmax(j))
    return float(thr[k])

def make_models(names):
    out = []
    for name in names:
        n = name.lower()
        if n == "lr":
            m = LogisticRegression(max_iter=2000, class_weight="balanced", C=1.0)
            out.append(("LR", m))
        elif n == "linearsvm":
            base = LinearSVC(C=1.0, class_weight="balanced")
            m = CalibratedClassifierCV(base, method="sigmoid", cv=3)
            out.append(("LinearSVM", m))
        elif n == "svmrbf":
            m = SVC(C=2.0, gamma="scale", class_weight="balanced", probability=True)
            out.append(("SVMRBF", m))
        elif n == "xgb":
            if not HAS_XGB:
                print("[WARN] xgboost 未安装，跳过 XGB", file=sys.stderr)
                continue
            m = XGBClassifier(
                n_estimators=600, max_depth=5, learning_rate=0.07,
                subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
                objective="binary:logistic", eval_metric="logloss",
                tree_method="hist", n_jobs=0
            )
            out.append(("XGB", m))
        elif n == "mlp":
            m = MLPClassifier(hidden_layer_sizes=(512,128), activation="relu",
                              batch_size=128, learning_rate_init=1e-3,
                              max_iter=50, early_stopping=True, n_iter_no_change=5)
            out.append(("MLP", m))
    return out

# --------------------- CV 相关 --------------------- #
def has_both_classes(y):
    u = np.unique(y)
    return (len(u) >= 2)

def build_cv_splits(X, y, groups, strategy="sgkf", folds=3, repeats=10,
                    val_size=0.25, safe=False, seed=42, max_retry=200):
    """
    返回 list[(train_idx, val_idx)]
    - sgkf: StratifiedGroupKFold
    - gss : GroupShuffleSplit 重复 'repeats' 次（每次随机 group 划分）
    - logo: LeaveOneGroupOut（注意：每组单标签会导致 val 单类）
    若 safe=True：强制 train/val 都包含两类；不满足则重抽（部分策略）。
    """
    rng = np.random.RandomState(seed)
    splits = []

    if strategy == "sgkf":
        tries = 0
        while True:
            cv = StratifiedGroupKFold(n_splits=folds, shuffle=True, random_state=rng.randint(0, 10**9))
            tmp = []
            bad = False
            for tr_idx, va_idx in cv.split(X, y, groups):
                if safe:
                    if not has_both_classes(y[va_idx]) or not has_both_classes(y[tr_idx]):
                        bad = True
                        break
                tmp.append((tr_idx, va_idx))
            if not bad:
                splits = tmp
                break
            tries += 1
            if tries >= max_retry:
                print("[WARN] sgkf: 达到最大重试次数，仍无法保证每折双类，退而使用当前最好划分（可能包含单类折）", file=sys.stderr)
                splits = tmp  # 可能含单类
                break

    elif strategy == "gss":
        gss = GroupShuffleSplit(n_splits=repeats, test_size=val_size, random_state=seed)
        for tr_idx, va_idx in gss.split(X, y, groups):
            if safe and (not has_both_classes(y[va_idx]) or not has_both_classes(y[tr_idx])):
                continue
            splits.append((tr_idx, va_idx))
        if len(splits) == 0:
            print("[WARN] gss: 无可用划分（safe 限制过严？），尝试放宽 safe", file=sys.stderr)
            gss = GroupShuffleSplit(n_splits=repeats, test_size=val_size, random_state=seed)
            splits = [(tr, va) for tr, va in gss.split(X, y, groups)]

    elif strategy == "logo":
        logo = LeaveOneGroupOut()
        for tr_idx, va_idx in logo.split(X, y, groups):
            # 一般会出现 val 单类；这里不阻止，但后续会跳过无法计算的指标
            splits.append((tr_idx, va_idx))
        if safe:
            # 强行过滤掉 val 单类的折（很多会被丢弃）
            splits = [(tr, va) for tr, va in splits if has_both_classes(y[va]) and has_both_classes(y[tr])]
            if not splits:
                print("[WARN] logo: safe 后没有可用折；请改用 sgkf 或 gss。", file=sys.stderr)
    else:
        raise ValueError(f"Unknown cv_strategy: {strategy}")

    return splits

# --------------------- 指标：组宏平均（用于 holdout 报告） --------------------- #
def per_group_metrics(y_true, scores, groups, threshold):
    """
    返回：
      - by_group: dict[group] = {n, acc, f1, auc or nan}
      - macro: {acc, f1, auc_macro}  # auc 宏平均仅统计“该组两类均出现”的组
    """
    y_true = np.asarray(y_true)
    scores = np.asarray(scores)
    groups = np.asarray(groups)

    uniq = sorted(np.unique(groups).tolist())
    by_group = {}
    f1_list = []
    acc_list = []
    auc_list = []

    for g in uniq:
        mask = (groups == g)
        yt = y_true[mask]
        sc = scores[mask]
        yh = (sc >= threshold).astype(int)

        acc = accuracy_score(yt, yh)
        # F1：若组内只有一类，F1 依然可算（另一类的 P/R=0），这里照常计算
        f1 = f1_score(yt, yh, zero_division=0)

        # AUC：只有两类都出现才有意义
        auc = safe_roc(yt, sc)

        by_group[g] = {
            "n": int(mask.sum()),
            "acc": float(acc),
            "f1": float(f1),
            "auc": auc,
        }
        acc_list.append(acc)
        f1_list.append(f1)
        if not math.isnan(auc):
            auc_list.append(auc)

    macro = {
        "acc_macro": float(np.mean(acc_list)) if acc_list else float("nan"),
        "f1_macro": float(np.mean(f1_list)) if f1_list else float("nan"),
        "auc_macro": float(np.mean(auc_list)) if auc_list else float("nan"),  # 只对可算 AUC 的组取平均
    }
    return by_group, macro

# --------------------- 主流程 --------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feat_root", required=True, help="特征根目录（.npy）")
    ap.add_argument("--meta_csv", required=True, help="包含 path/label/group/split")
    ap.add_argument("--out_dir", required=True, help="输出目录")
    ap.add_argument("--models", nargs="+", default=["LR","LinearSVM","XGB","MLP"])

    # CV 控制
    ap.add_argument("--cv_strategy", choices=["sgkf","gss","logo"], default="sgkf")
    ap.add_argument("--cv_folds", type=int, default=3, help="sgkf/logo 的折数（logo 实际为组数，忽略此参数）")
    ap.add_argument("--cv_repeats", type=int, default=10, help="gss 的重复次数")
    ap.add_argument("--gss_val_size", type=float, default=0.25, help="gss 验证占比")
    ap.add_argument("--cv_safe", action="store_true", help="强制每折 train/val 含双类（尽量满足）")

    # 训练集样本控制
    ap.add_argument("--max_per_group", type=int, default=0, help="每组在训练集中最多取多少条（0 表示不限）")

    # 报告
    ap.add_argument("--report_group_macro", action="store_true", help="在 holdout 上输出按组宏平均指标")

    # 其他
    ap.add_argument("--seed", type=int, default=42)

    args = ap.parse_args()
    set_seed(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    # 读取 meta
    df = pd.read_csv(args.meta_csv)
    if "path" not in df.columns or "label" not in df.columns:
        raise ValueError("meta.csv 必须包含列：path, label")
    if "group" not in df.columns:
        df["group"] = df["path"].astype(str).apply(
            lambda p: os.path.dirname(p).split("/")[0].split("\\")[0]
        )
    if "split" not in df.columns:
        print("[WARN] meta.csv 无 split 列，默认全部当作 train", file=sys.stderr)
        df["split"] = "train"

    # 划分
    df_train = df[df["split"].astype(str).str.lower()=="train"].copy()
    df_hold  = df[df["split"].astype(str).str.lower()=="holdout"].copy()

    # 训练集可选下采样（每组最多 N 条）
    if args.max_per_group and args.max_per_group > 0:
        pieces = []
        for g, gdf in df_train.groupby("group"):
            if len(gdf) > args.max_per_group:
                pieces.append(gdf.sample(args.max_per_group, random_state=args.seed))
            else:
                pieces.append(gdf)
        df_train = pd.concat(pieces, axis=0).sample(frac=1.0, random_state=args.seed).reset_index(drop=True)

    # 加载 train 特征
    Xtr, ytr, gtr, rptr = load_matrix(
        args.feat_root,
        df_train["path"].astype(str).tolist(),
        df_train["label"].astype(int).tolist(),
        df_train["group"].astype(str).tolist()
    )
    if Xtr.size == 0:
        raise RuntimeError("没有可用的 train 特征（检查路径/特征生成）")

    # 简报
    groups_total = len(gtr)
    uniq_groups = len(np.unique(gtr))
    pos_groups = len(set(g for g,lab in zip(gtr, ytr) if lab==1))
    neg_groups = len(set(g for g,lab in zip(gtr, ytr) if lab==0))
    print(f"[INFO] Train set: X={Xtr.shape}, y={ytr.shape}, groups_total={groups_total}, groups_unique={uniq_groups}")
    if args.cv_strategy == "sgkf":
        print(f"[INFO] Using {args.cv_folds}-fold StratifiedGroupKFold (pos_groups={pos_groups}, neg_groups={neg_groups})")
    elif args.cv_strategy == "gss":
        print(f"[INFO] Using GroupShuffleSplit repeats={args.cv_repeats}, val_size={args.gss_val_size} (pos_groups={pos_groups}, neg_groups={neg_groups})")
    else:
        print(f"[INFO] Using LeaveOneGroupOut (groups={uniq_groups})")

    # 准备模型
    models = make_models(args.models)
    if not models:
        raise RuntimeError("未选择有效的模型 (--models)")

    # 构造 CV 划分
    splits = build_cv_splits(
        Xtr, ytr, gtr,
        strategy=args.cv_strategy,
        folds=args.cv_folds,
        repeats=args.cv_repeats,
        val_size=args.gss_val_size,
        safe=args.cv_safe,
        seed=args.seed
    )
    if len(splits) == 0:
        raise RuntimeError("没有可用的 CV 划分（请调整 --cv_strategy / --cv_safe / 折数）")

    # 逐模型 CV
    summary = []
    for name, clf in models:
        print(f"\n=== Model: {name} ===")
        aucs, eers, f1s, accs = [], [], [], []
        fold_thresholds = []
        folds_used = 0
        folds_skipped = 0

        for tr_idx, va_idx in splits:
            X_tr, X_va = Xtr[tr_idx], Xtr[va_idx]
            y_tr, y_va = ytr[tr_idx], ytr[va_idx]

            # 若验证集单类，很多指标无意义——跳过
            if not has_both_classes(y_va):
                folds_skipped += 1
                print("[WARN] skip a fold: validation set has single class", file=sys.stderr)
                continue

            scaler = StandardScaler(with_mean=True, with_std=True)
            X_tr_s = scaler.fit_transform(X_tr)
            X_va_s = scaler.transform(X_va)

            clf_fold = clf
            clf_fold.fit(X_tr_s, y_tr)

            # 分数
            if hasattr(clf_fold, "predict_proba"):
                s = clf_fold.predict_proba(X_va_s)[:,1]
            elif hasattr(clf_fold, "decision_function"):
                s = clf_fold.decision_function(X_va_s)
            else:
                s = clf_fold.predict(X_va_s)

            auc = safe_roc(y_va, s)
            eer, thr_eer = compute_eer(y_va, s)
            thr_youden = youden_threshold(y_va, s)
            y_hat = (s >= thr_youden).astype(int)
            f1 = f1_score(y_va, y_hat, zero_division=0)
            acc = accuracy_score(y_va, y_hat)

            if not math.isnan(auc): aucs.append(auc)
            if not math.isnan(eer): eers.append(eer)
            f1s.append(f1); accs.append(acc)
            fold_thresholds.append({"eer": float(thr_eer) if not math.isnan(eer) else None,
                                    "youden": float(thr_youden)})
            folds_used += 1

        # 汇总（若某些列表为空则报 nan）
        res = {
            "model": name,
            "auc_mean": float(np.mean(aucs)) if aucs else float("nan"),
            "auc_std": float(np.std(aucs)) if aucs else float("nan"),
            "eer_mean": float(np.mean(eers)) if eers else float("nan"),
            "eer_std": float(np.std(eers)) if eers else float("nan"),
            "f1_mean": float(np.mean(f1s)) if f1s else float("nan"),
            "f1_std": float(np.std(f1s)) if f1s else float("nan"),
            "acc_mean": float(np.mean(accs)) if accs else float("nan"),
            "acc_std": float(np.std(accs)) if accs else float("nan"),
            "thresholds": fold_thresholds,
            "n_train": int(Xtr.shape[0]),
            "folds_used": int(folds_used),
            "folds_skipped": int(folds_skipped),
        }
        summary.append(res)
        print(json.dumps(res, indent=2, ensure_ascii=False))

    # 选最佳（先比 EER 越小越好，再比 AUC 越大；若 EER 全 nan，则退化为 AUC 最大）
    def sort_key(r):
        eer = r["eer_mean"]
        auc = r["auc_mean"]
        # nan 排到最后
        eer_key = (1, 0.0) if math.isnan(eer) else (0, eer)
        auc_key = (1, 0.0) if math.isnan(auc) else (0, -auc)
        return (eer_key, auc_key)

    summary_sorted = sorted(summary, key=sort_key)
    best = summary_sorted[0]
    best_name = best["model"]
    print("\n=== Best (by EER then AUC) ===")
    print(json.dumps(best, indent=2, ensure_ascii=False))

    # 在全部 train 上重训最佳
    def _make_one(name):
        return dict(make_models([name]))[name]
    best_clf = _make_one(best_name)
    scaler = StandardScaler(with_mean=True, with_std=True).fit(Xtr)
    Xtr_s = scaler.transform(Xtr)
    best_clf.fit(Xtr_s, ytr)

    # 全 train 上的 Youden 阈值
    if hasattr(best_clf, "predict_proba"):
        s_tr = best_clf.predict_proba(Xtr_s)[:,1]
    elif hasattr(best_clf, "decision_function"):
        s_tr = best_clf.decision_function(Xtr_s)
    else:
        s_tr = best_clf.predict(Xtr_s)
    thr_global = youden_threshold(ytr, s_tr)
    eer_global, thr_eer_global = compute_eer(ytr, s_tr)

    # --------------------- holdout 外部评估 --------------------- #
    holdout_report = None
    holdout_by_group = None
    holdout_group_macro = None

    if len(df_hold) > 0:
        Xh, yh, gh, rph = load_matrix(
            args.feat_root,
            df_hold["path"].astype(str).tolist(),
            df_hold["label"].astype(int).tolist(),
            df_hold["group"].astype(str).tolist()
        )
        if Xh.size > 0:
            Xh_s = scaler.transform(Xh)
            if hasattr(best_clf, "predict_proba"):
                s_h = best_clf.predict_proba(Xh_s)[:,1]
            elif hasattr(best_clf, "decision_function"):
                s_h = best_clf.decision_function(Xh_s)
            else:
                s_h = best_clf.predict(Xh_s)

            auc_h = safe_roc(yh, s_h)
            eer_h, thr_eer_h = compute_eer(yh, s_h)
            yhat_h = (s_h >= thr_global).astype(int)
            f1_h = f1_score(yh, yhat_h, zero_division=0)
            acc_h = accuracy_score(yh, yhat_h)

            # 按组统计 & 宏平均（可选）
            by_group, macro = per_group_metrics(yh, s_h, gh, thr_global)
            holdout_by_group = by_group
            if args.report_group_macro:
                holdout_group_macro = macro

            holdout_report = {
                "n_holdout": int(Xh.shape[0]),
                "auc": float(auc_h) if not math.isnan(auc_h) else None,
                "eer": float(eer_h) if not math.isnan(eer_h) else None,
                "f1_at_train_thr": float(f1_h),
                "acc_at_train_thr": float(acc_h),
                "eer_thr": float(thr_eer_h) if not math.isnan(eer_h) else None,
                "train_thr_global": float(thr_global)
            }

            print("\n=== Holdout report ===")
            print(json.dumps(holdout_report, indent=2, ensure_ascii=False))

            print("\n=== Holdout by group (sorted by name) ===")
            rows = []
            for g in sorted(holdout_by_group.keys()):
                r = holdout_by_group[g]
                rows.append(f"{g:16s} n={r['n']:3d}   acc={r['acc']:.3f} f1={r['f1']:.3f} auc={r['auc'] if not math.isnan(r['auc']) else 'nan'}")
            print("\n".join(rows))

            if args.report_group_macro:
                print("\n=== Holdout group-macro ===")
                print(json.dumps(holdout_group_macro, indent=2, ensure_ascii=False))

        else:
            print("[WARN] holdout 中没有可用特征，跳过外部评估", file=sys.stderr)
    else:
        print("[INFO] meta.csv 中没有 holdout 行，跳过外部评估")

    # --------------------- 保存模型与摘要 --------------------- #
    pack = {
        "scaler": scaler,
        "model": best_clf,
        "threshold": float(thr_global),
        "threshold_eer_on_train": float(thr_eer_global) if not math.isnan(eer_global) else None,
        "best_cv_summary": best,
        "all_models_cv": summary_sorted,
        "holdout_report": holdout_report,
        "holdout_by_group": holdout_by_group,
        "holdout_group_macro": holdout_group_macro,
        "cv_config": {
            "strategy": args.cv_strategy,
            "folds": args.cv_folds,
            "repeats": args.cv_repeats,
            "val_size": args.gss_val_size,
            "safe": args.cv_safe,
            "max_per_group": args.max_per_group,
            "seed": args.seed
        }
    }
    dump_path = os.path.join(args.out_dir, "final_model.joblib")
    dump(pack, dump_path)
    with open(os.path.join(args.out_dir, "summary.json"), "w", encoding="utf-8") as f:
        json.dump({
            "best_cv": best,
            "all_models_cv": summary_sorted,
            "holdout_report": holdout_report,
            "holdout_by_group": holdout_by_group,
            "holdout_group_macro": holdout_group_macro,
            "cv_config": pack["cv_config"]
        }, f, indent=2, ensure_ascii=False)

    print(f"\nSaved: {dump_path}")
    print(f"      {os.path.join(args.out_dir, 'summary.json')}")
    print("说明：推理时以 pack['threshold'] 为阈值，>=阈值判为 AI(1)，否则真人(0)。")

if __name__ == "__main__":
    main()
