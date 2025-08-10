# -*- coding: utf-8 -*-
import os, sys, argparse, warnings
import numpy as np
import soundfile as sf
from sklearn.preprocessing import normalize as sk_normalize

# 复用你已有的特征函数
from extract_features import compute_logmel, compute_cqcc, compute_ssl
import joblib

warnings.filterwarnings("ignore", message=".*key_padding_mask.*")
warnings.filterwarnings("ignore", message="Wavelet basis.*")

def score_with_model(clf, X2d):
    """返回一维分数数组，接口与 train_eval.py 保持一致"""
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X2d)[:, 1]
    if hasattr(clf, "decision_function"):
        return clf.decision_function(X2d)
    # 兜底（少见）
    return clf.predict(X2d).astype(float)

def infer_one(path, args, pack, need_dim, verbose=False):
    try:
        # 读音频
        y, sr = sf.read(path)
        if y.ndim > 1:
            y = y.mean(axis=1)

        # —— 三路特征，参数与训练一致 ——
        a_vec = compute_logmel(y, sr, n_mels=args.n_mels, add_2ddct=args.add_2ddct)
        b_vec = compute_cqcc(y, sr, bins_per_octave=args.bins_per_octave,
                             fmin=20.0, fmax=-1.0, num_ceps=args.cqcc_ceps)
        c_vec = compute_ssl(y, sr, model_name=args.wavlm_model, device=args.device,
                            layers=tuple(args.wavlm_layers), max_sec=args.wavlm_max_sec)

        # 拼接 → 整体 L2 归一化（与 extract_features.py 保持一致）
        x = np.concatenate([a_vec, b_vec, c_vec], axis=0).astype(np.float32)
        x = sk_normalize(x.reshape(1, -1))[0]

        if x.size != need_dim:
            if verbose:
                print(f"[WARN] {os.path.basename(path)}: dim {x.size} != need {need_dim}; force 0")
            return 0

        # 标准化（用训练时保存的 scaler）
        Xs = pack["scaler"].transform(x.reshape(1, -1))

        # 打分
        s = float(score_with_model(pack["model"], Xs)[0])

        # 用训练时保存的阈值判别
        yhat = 1 if s >= pack["threshold"] else 0
        return yhat

    except Exception as e:
        if verbose:
            print(f"[ERR] {os.path.basename(path)}: {e}")
        return 0

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--team_id", required=True)
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--val_dir", default="val_music")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--verbose", action="store_true")

    # —— 与训练一致的默认参数 —— #
    ap.add_argument("--n_mels", type=int, default=128)
    ap.add_argument("--add_2ddct", action="store_true", default=True)
    ap.add_argument("--bins_per_octave", type=int, default=96)
    ap.add_argument("--cqcc_ceps", type=int, default=48)
    ap.add_argument("--wavlm_model", default="models/wavlm-base-plus")
    ap.add_argument("--wavlm_layers", type=int, nargs="+", default=[6, 12])
    ap.add_argument("--wavlm_max_sec", type=float, default=20.0)

    args = ap.parse_args()

    # 读取训练打包的 pack（train_eval.py 保存的）
    pack = joblib.load(args.model_path)
    # 用 scaler 的维度做一致性检查（比直接从模型上取更稳）
    need_dim = int(pack["scaler"].mean_.shape[0])

    # 收集音频
    wavs = []
    for root, _, files in os.walk(args.val_dir):
        for f in files:
            if f.lower().endswith((".wav", ".flac", ".mp3", ".m4a", ".ogg")):
                wavs.append(os.path.join(root, f))
    wavs.sort()

    # 推理
    for p in wavs:
        pred = infer_one(p, args, pack, need_dim, verbose=args.verbose)
        print(f"{args.team_id},{os.path.basename(p)},{pred}")

if __name__ == "__main__":
    main()
