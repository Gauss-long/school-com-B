#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
AIMEQ 百分制评分脚本 · Full 版（含自动校准 / 对比度 / 分位数映射）
================================================================
目标：在不改动基础打分逻辑的前提下，**显著提高整体均分**并**提升区分度**，可按需切换：
- none     : 只输出基础分（0..100），用于对照；
- contrast : 通过对比度 + 抬升 + gamma，快速拉高均分并放大差异；
- zscore   : 基于数据集的均值/方差做线性对齐（推荐用于批量评分，能精准命中目标均值与标准差）；
- quantile : 以分位点(P10/P50/P90)做单调分段映射，提升两端区分度且控制中位落点。

特别说明：
1) **自动在线校准**：当你对一个目录评分时，若未提供 `--config` 中的 `mu/sigma`，脚本会先扫描并计算所有基础分(base)的
   分布，然后按你指定的目标（默认：均值 0.82、标准差 0.08）进行 zscore 对齐，再输出最终分。
2) 单文件时无法在线估计分布，默认使用 `contrast` 映射（也可用 `--calib` 指定）。
3) 代码兼容 librosa 0.9.x 与 0.10+ 的 `tempo` API，且在日志中**明确打印** `base -> final`，便于确认校准生效。

依赖：
  pip install -U numpy scipy librosa soundfile matplotlib pyyaml

典型用法：
  # 批量评分（自动在线 zscore 到 82±8 分），并输出报告与图表
  python aimeq_score_full_fixed.py ./dataset --recursive --report out/report.md --figs out/figs

  # 单文件评分（默认 contrast），或强制指定模式
  python aimeq_score_full_fixed.py song.wav --calib contrast --report out/single.md --figs out/figs

  # 预先离线拟合 zscore（将 mu/sigma 保存到校准配置）
  python aimeq_score_full_fixed.py --fit-calib ./dataset --recursive --target-mean 0.82 --target-std 0.08 --save-calib calib.yml
  # 之后使用
  python aimeq_score_full_fixed.py ./dataset --recursive --config calib.yml --report out/report.md

  # 预先离线拟合分位数映射（P10/50/90 -> 目标节点）
  python aimeq_score_full_fixed.py --fit-quantile ./dataset --recursive --q-target 0.70 0.82 0.94 --save-calib qcalib.yml

文件名建议：保存为 `aimeq_score_full_fixed.py`。
"""
from __future__ import annotations
import os
import io
import sys
import math
import pickle
import argparse
from dataclasses import dataclass
from datetime import datetime
from typing import List, Tuple, Optional, Dict, Sequence

import numpy as np
import soundfile as sf
from scipy.signal import correlate

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -----------------------------------------------------------------------------
# Librosa 兼容处理（0.9.x vs 0.10+）
# -----------------------------------------------------------------------------
try:
    import librosa
    try:
        from librosa.feature import rhythm as _rhythm
        _HAS_RHYTHM = True
    except Exception:
        _HAS_RHYTHM = False
except Exception:
    print("[ERR] librosa 未安装：pip install librosa", file=sys.stderr)
    raise

# -----------------------------------------------------------------------------
# 默认配置（偏宽松）
# -----------------------------------------------------------------------------
DEFAULT_CONFIG = {
    'audio': {
        'mono_analysis_sr': 22050,
        'min_duration_sec': 20,
    },
    'weights': {  # 聚合权重（Vocal 会按 p_v 自适应缩放）
        'tech': 0.10,
        'music': 0.40,
        'vocal': 0.20,
        'prod': 0.20,
        'orig': 0.10,
    },
    'tech': {
        'bitrate_good_kbps': 192,
        'bitrate_poor_kbps': 64,
        'clip_bad_ratio': 0.02,
        'crest_good_db_range': (5.0, 14.0),
    },
    'music': {
        'bpm_std_tau': 9.0,                # 节奏波动容忍度（越大越宽松）
        'segments_good_range': (3, 7),     # 结构段落的理想区间
        'loop_penalty': {
            'rmax_trigger': 0.80,          # 自动相关峰触发阈值（越高越不易触发）
            'max_penalty': 0.10,           # 最高惩罚（越低越宽松）
        },
    },
    'vocal': {
        'f0_min_hz': 80.0,
        'f0_max_hz': 500.0,
        'vib_center_hz': 6.0,
        'vib_sigma': 2.0,                  # 允许更宽的颤音频率波动
        'hnr_good_db': 12.0,               # HNR 合格阈值略放宽
    },
    'prod': {
        'band_edges_hz': (20.0, 250.0, 4000.0, 16000.0),
        'lufs_var_good_range': (0.5, 6.0), # 响度方差合格区间更宽
        'ms_ratio_good_range': (0.5, 1.8), # 立体声中侧能量比合格区间更宽
    },
    'originality': {
        'sim_good': 0.72,
        'sim_bad': 0.96,
    },
    'short_clip_adjust': {
        'enable': True,
        'duration_thresh_sec': 30,
        'scale': {'music': 0.8, 'tech': 1.1, 'prod': 1.1},
    },
    # 校准参数（默认使用 auto：目录=online zscore；单文件=contrast）
    'calibration': {
        'mode': 'auto',            # auto | none | contrast | zscore | quantile
        'target_mean': 0.82,       # zscore 目标均值（0..1）
        'target_std': 0.08,        # zscore 目标标准差（0..1）
        'contrast': {
            'lift': 0.12,          # 抬升幅度（≈+12 分）
            'contrast': 1.20,      # 对比度（>1 放大差异）
            'gamma': 0.95,         # <1 抬高中段；>1 压低中段
            'floor': 0.00,         # 最低值（0 不设底座）
            'ceil': 0.995,
        },
        'zscore': {
            'mu': None,            # 若 None，目录评分时在线估计
            'sigma': None,
        },
        'quantile': {
            'knots_src': [0.10, 0.50, 0.90],  # 源分布分位点
            'knots_tgt': [0.70, 0.82, 0.94],  # 目标映射节点（单调分段线性）
        },
    },
}

# -----------------------------------------------------------------------------
# 小工具
# -----------------------------------------------------------------------------

def linear_map_clip(x: float, lo: float, hi: float, out_lo: float, out_hi: float) -> float:
    if hi == lo:
        return out_lo
    t = (x - lo) / (hi - lo)
    t = max(0.0, min(1.0, t))
    return out_lo + t * (out_hi - out_lo)


def crest_factor_db(y: np.ndarray) -> float:
    rms = np.sqrt(np.mean(y ** 2) + 1e-12)
    peak = np.max(np.abs(y) + 1e-12)
    return float(20.0 * np.log10(peak / rms + 1e-12))


def exp_decay_score(x: float, tau: float) -> float:
    return float(np.exp(-max(0.0, x) / max(1e-6, tau)))


def tri_score_centered(x: float, lo: float, hi: float) -> float:
    if lo >= hi:
        return 0.0
    if x <= lo or x >= hi:
        return 0.0
    mid = 0.5 * (lo + hi)
    return (x - lo) / (mid - lo) if x < mid else (hi - x) / (hi - mid)


def estimate_bitrate_kbps(info: sf.SoundFile) -> float:
    sr = info.samplerate
    ch = info.channels
    bits = 16
    st = (info.subtype or "").upper()
    if "24" in st:
        bits = 24
    elif "32" in st:
        bits = 32
    elif "PCM_U8" in st or "PCM_S8" in st or "U8" in st:
        bits = 8
    return float(sr * ch * bits / 1000.0)


def lufs_variance(y: np.ndarray, sr: int, win_sec: float = 1.0) -> float:
    hop = int(win_sec * sr) or sr
    frames = []
    for i in range(0, len(y), hop):
        seg = y[i:i + hop]
        if len(seg) < hop // 2:
            continue
        rms = np.sqrt(np.mean(seg ** 2) + 1e-12)
        frames.append(20 * np.log10(rms + 1e-12))
    return float(np.var(frames)) if len(frames) >= 2 else 0.0


def ms_ratio(y_stereo: Optional[np.ndarray]) -> float:
    if y_stereo is None or y_stereo.ndim == 1 or y_stereo.shape[0] == 1:
        return 1.0
    if y_stereo.shape[0] > y_stereo.shape[1]:
        y_stereo = y_stereo.T
    L, R = y_stereo[0], y_stereo[1]
    M = (L + R) / 2.0
    S = (L - R) / 2.0
    eM = np.mean(M ** 2) + 1e-12
    eS = np.mean(S ** 2) + 1e-12
    return float(eM / eS)


def band_energy_ratios(y: np.ndarray, sr: int, edges: Tuple[float, float, float, float]) -> Tuple[float, float, float]:
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512)) ** 2
    freqs = librosa.fft_frequencies(sr=sr, n_fft=2048)
    lo1, lo2, lo3, hi3 = edges
    idx1 = np.where((freqs >= lo1) & (freqs < lo2))[0]
    idx2 = np.where((freqs >= lo2) & (freqs < lo3))[0]
    idx3 = np.where((freqs >= lo3) & (freqs < hi3))[0]
    b1 = float(np.mean(S[idx1, :])) if len(idx1) > 0 else 0.0
    b2 = float(np.mean(S[idx2, :])) if len(idx2) > 0 else 0.0
    b3 = float(np.mean(S[idx3, :])) if len(idx3) > 0 else 0.0
    total = b1 + b2 + b3 + 1e-12
    return b1 / total, b2 / total, b3 / total


def spectral_balance_score(low: float, mid: float, high: float) -> float:
    p = np.array([max(1e-9, low), max(1e-9, mid), max(1e-9, high)])
    p = p / p.sum()
    H = -np.sum(p * np.log(p))
    Hmax = np.log(3.0)
    return float(H / Hmax)

# -----------------------------------------------------------------------------
# 节奏 / 结构 / 和声 / 人声特征
# -----------------------------------------------------------------------------

def tempo_features(y: np.ndarray, sr: int) -> Tuple[float, float, float]:
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tg = librosa.feature.tempogram(onset_envelope=onset_env, sr=sr)
    if _HAS_RHYTHM:
        global_tempo = _rhythm.tempo(onset_envelope=onset_env, sr=sr, aggregate=np.median).item()
        tempo_frequencies = _rhythm.tempo_frequencies(tg.shape[0], sr=sr, hop_length=512)
    else:
        global_tempo = float(np.asarray(librosa.beat.tempo(onset_envelope=onset_env, sr=sr, aggregate=np.median)).ravel()[0])
        tempo_frequencies = librosa.tempo_frequencies(tg.shape[0], sr=sr, hop_length=512)
    bpm_seq = tempo_frequencies[np.argmax(tg, axis=0)]
    bpm_seq = bpm_seq[np.isfinite(bpm_seq)] if len(bpm_seq) else np.array([global_tempo])
    bpm_mean = float(np.mean(bpm_seq))
    bpm_std = float(np.std(bpm_seq))
    return bpm_mean, bpm_std, bpm_std


def loop_penalty(y: np.ndarray, sr: int, rmax_trigger: float, max_penalty: float) -> Tuple[float, float]:
    hop = int(0.05 * sr) or max(1, sr // 20)
    rms = librosa.feature.rms(y=y, frame_length=2048, hop_length=hop)[0]
    rms = (rms - rms.mean()) / (rms.std() + 1e-8)
    ac = correlate(rms, rms, mode='full')
    ac = ac[len(ac) // 2 + 1:]
    ac = ac / (np.max(ac) + 1e-8)
    lo = int(1.0 * sr / hop)
    hi = len(ac) // 2
    if hi <= lo:
        return 0.0, 0.0
    r_max = float(np.max(ac[lo:hi]))
    if r_max <= rmax_trigger:
        return r_max, 0.0
    return r_max, linear_map_clip(r_max, rmax_trigger, 1.0, 0.0, max_penalty)


def chord_change_rate(y: np.ndarray, sr: int) -> float:
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
    cls = np.argmax(chroma, axis=0)
    return float(np.sum(cls[1:] != cls[:-1]) / max(1, len(cls) - 1))


def structure_segment_count(y: np.ndarray, sr: int) -> int:
    S = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    flux = np.maximum(0.0, np.diff(S, axis=1)).mean(axis=0)
    flux = np.concatenate([[0.0], flux])
    flux = (flux - flux.mean()) / (flux.std() + 1e-8)
    thr = flux.mean() + 0.8 * flux.std()
    peaks = np.where((flux[1:-1] > thr) & (flux[1:-1] > flux[:-2]) & (flux[1:-1] > flux[2:]))[0]
    return max(1, int(len(peaks) + 1))


def voiced_f0_features(y: np.ndarray, sr: int, f0_min: float, f0_max: float) -> Tuple[float, float, float, float, float]:
    f0, vflag, _ = librosa.pyin(y, fmin=f0_min, fmax=f0_max, sr=sr)
    vflag = np.nan_to_num(vflag.astype(float), nan=0.0)
    p_v = float(np.mean(vflag))
    valid = np.isfinite(f0)
    f0_cov = float(np.mean(valid))
    f0_use = f0.copy()
    f0_use[~valid] = np.nan
    if np.sum(valid) >= 2:
        idx = np.arange(len(f0_use))
        f = np.interp(idx, idx[valid], f0_use[valid])
        cents = 1200.0 * np.abs(np.diff(np.log2(np.maximum(1e-6, f))))
        f0_jump_cents = float(np.median(cents))
    else:
        f0_jump_cents = 1200.0
    vib_rate_hz = 0.0
    if np.sum(valid) >= 16:
        f = f0_use[valid]
        f = f - np.nanmedian(f)
        f = f - np.mean(f)
        F = np.fft.rfft(f)
        freqs = np.fft.rfftfreq(len(f), d=512/sr)
        mask = (freqs >= 2.0) & (freqs <= 10.0)
        if np.any(mask):
            vib_rate_hz = float(freqs[mask][np.argmax(np.abs(F)[mask])])
    y_h, y_p = librosa.effects.hpss(y)
    Eh = np.mean(y_h ** 2) + 1e-12
    En = np.mean(y_p ** 2) + 1e-12
    hnr_db = float(10.0 * np.log10(Eh / En))
    return p_v, f0_cov, f0_jump_cents, vib_rate_hz, hnr_db

# -----------------------------------------------------------------------------
# 相似度索引（可选）
# -----------------------------------------------------------------------------

def mfcc_mean_feature(y: np.ndarray, sr: int) -> np.ndarray:
    return np.mean(librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20), axis=1)


def build_ref_index(music_dir: str, out_path: str, sr: int = 22050) -> None:
    exts = {'.wav', '.flac', '.mp3', '.m4a', '.aac', '.ogg'}
    feats, files = [], []
    for root, _, fs in os.walk(music_dir):
        for f in fs:
            if os.path.splitext(f)[1].lower() in exts:
                path = os.path.join(root, f)
                try:
                    y, _ = librosa.load(path, sr=sr, mono=True)
                    if len(y) < sr * 5:
                        continue
                    feats.append(mfcc_mean_feature(y, sr).astype(np.float32))
                    files.append(path)
                    print(f"[INDEX] {len(files)} {path}")
                except Exception as e:
                    print(f"[INDEX][WARN] {path}: {e}")
    data = {
        'files': files,
        'feats': np.stack(feats) if feats else np.zeros((0, 20), dtype=np.float32)
    }
    with open(out_path, 'wb') as f:
        pickle.dump(data, f)
    print(f"[INDEX] saved -> {out_path} ({len(files)} items)")


def max_similarity_to_index(y: np.ndarray, sr: int, ref_index_path: Optional[str]) -> float:
    if not ref_index_path or not os.path.exists(ref_index_path):
        return 0.5
    try:
        with open(ref_index_path, 'rb') as f:
            data = pickle.load(f)
        feats = data['feats']
        if feats.shape[0] == 0:
            return 0.5
        q = mfcc_mean_feature(y, sr)
        q = q / (np.linalg.norm(q) + 1e-9)
        sims = feats @ q
        sims = sims / (np.linalg.norm(feats, axis=1) + 1e-9)
        return float(np.max(sims))
    except Exception as e:
        print(f"[SIM][WARN] {e}")
        return 0.5

# -----------------------------------------------------------------------------
# 校准映射（none / contrast / zscore / quantile）
# -----------------------------------------------------------------------------

def apply_contrast(base: np.ndarray, params: Dict[str, float]) -> np.ndarray:
    lift = float(params.get('lift', 0.12))
    c = float(params.get('contrast', 1.20))
    gamma = float(params.get('gamma', 0.95))
    floor = float(params.get('floor', 0.0))
    ceil = float(params.get('ceil', 0.995))
    y = (base - 0.5) * c + 0.5
    y = y + lift
    y = np.clip(y, 1e-6, 1.0)
    if abs(gamma - 1.0) > 1e-9:
        y = np.power(y, gamma)
    y = np.clip(y, floor, ceil)
    return y


def apply_zscore(base: np.ndarray, mu: float, sigma: float, t_mean: float, t_std: float) -> np.ndarray:
    if sigma < 1e-6:
        return np.full_like(base, t_mean)
    y = (base - mu) * (t_std / sigma) + t_mean
    return np.clip(y, 0.0, 0.995)


def _interp_monotone(x: np.ndarray, xs: Sequence[float], ys: Sequence[float]) -> np.ndarray:
    # 单调分段线性插值，边界外延
    xs = np.array(xs, dtype=float)
    ys = np.array(ys, dtype=float)
    order = np.argsort(xs)
    xs = xs[order]
    ys = ys[order]
    y = np.interp(x, xs, ys, left=ys[0], right=ys[-1])
    return np.clip(y, 0.0, 0.995)


def apply_quantile(base: np.ndarray, knots_src: Sequence[float], knots_tgt: Sequence[float]) -> np.ndarray:
    return _interp_monotone(base, knots_src, knots_tgt)

# -----------------------------------------------------------------------------
# 评分主流程
# -----------------------------------------------------------------------------
@dataclass
class ScoreDetail:
    S_br: float; S_clip: float; S_dr: float; crest_db: float; clip_pct: float; bitrate_kbps: float
    S_tempo: float; S_struct: float; S_harm: float; P_loop: float; bpm_mean: float; bpm_std: float; K_segments: int; chord_change_rate: float; r_max: float
    S_f0: float; S_vib: float; S_hnr: float; f0_cov: float; f0_jump_cents: float; vibrato_rate_hz: float; hnr_db: float
    S_bal: float; S_loud: float; S_stereo: float; low_pct: float; mid_pct: float; high_pct: float; lufs_var: float; ms_ratio: float
    O_score: float; sim_max: float


def score_single_file(path: str, cfg: dict, ref_index: Optional[str] = None,
                      save_figs_dir: Optional[str] = None) -> Tuple[float, float, float, int, int, ScoreDetail]:
    info = sf.info(path)
    y_stereo, sr0 = sf.read(path, always_2d=True)
    channels = y_stereo.shape[1]
    y_st = y_stereo.T
    y_mono = np.mean(y_st, axis=0)
    if y_mono.dtype.kind in ['i', 'u']:
        max_int = np.iinfo(y_mono.dtype).max
        y_mono = y_mono.astype(np.float32) / max_int
        y_st = y_st.astype(np.float32) / max_int
    else:
        y_mono = y_mono.astype(np.float32)
        y_st = y_st.astype(np.float32)

    bitrate_kbps = estimate_bitrate_kbps(info)
    msr = ms_ratio(y_st)

    sr = int(cfg['audio']['mono_analysis_sr'])
    y = librosa.resample(y_mono, orig_sr=sr0, target_sr=sr) if sr0 != sr else y_mono
    duration_sec = len(y) / sr

    # --- Tech
    clip_pct = float(np.mean(np.abs(y) > 0.999))
    S_clip = float(max(0.0, 1.0 - clip_pct / max(1e-6, cfg['tech']['clip_bad_ratio'])))
    crest = crest_factor_db(y)
    lo, hi = cfg['tech']['crest_good_db_range']
    S_dr = 1.0 if (lo <= crest <= hi) else (max(0.0, crest/lo) if crest < lo else max(0.0, 1.0 - (crest - hi)/hi))
    S_br = linear_map_clip(bitrate_kbps, cfg['tech']['bitrate_poor_kbps'], cfg['tech']['bitrate_good_kbps'], 0.0, 1.0)

    # --- Music
    bpm_mean, bpm_std, _ = tempo_features(y, sr)
    S_tempo = exp_decay_score(bpm_std, cfg['music']['bpm_std_tau'])
    K = structure_segment_count(y, sr)
    sg_lo, sg_hi = cfg['music']['segments_good_range']
    S_struct = tri_score_centered(K, sg_lo, sg_hi)
    ccr = chord_change_rate(y, sr)
    if ccr <= 0.05:
        S_harm = linear_map_clip(ccr, 0.0, 0.05, 0.0, 0.4)
    elif ccr >= 0.30:
        S_harm = linear_map_clip(ccr, 0.6, 1.0, 0.6, 0.0)
    else:
        S_harm = linear_map_clip(ccr, 0.05, 0.15, 0.4, 1.0) if ccr <= 0.15 else linear_map_clip(ccr, 0.15, 0.30, 1.0, 0.6)
    rmax, pen = loop_penalty(y, sr, cfg['music']['loop_penalty']['rmax_trigger'], cfg['music']['loop_penalty']['max_penalty'])

    # --- Vocal
    f0_min = cfg['vocal']['f0_min_hz']; f0_max = cfg['vocal']['f0_max_hz']
    p_v, f0_cov, f0_jump_cents, vib_rate_hz, hnr_db = voiced_f0_features(y, sr, f0_min, f0_max)
    S_f0_cov = float(f0_cov)
    S_f0_jump = float(np.exp(-f0_jump_cents / 400.0))  # 放缓惩罚
    S_f0 = 0.6 * S_f0_cov + 0.4 * S_f0_jump
    vc = cfg['vocal']['vib_center_hz']; vs = cfg['vocal']['vib_sigma']
    S_vib = float(np.exp(-((vib_rate_hz - vc) ** 2) / (2 * (vs ** 2)))) if vib_rate_hz > 0 else 0.0
    hnr_good = cfg['vocal']['hnr_good_db']
    S_hnr = 1.0 if hnr_db >= hnr_good else max(0.0, hnr_db / max(1e-6, hnr_good))

    # --- Prod
    low, mid, high = band_energy_ratios(y, sr, cfg['prod']['band_edges_hz'])
    S_bal = spectral_balance_score(low, mid, high)
    lv = lufs_variance(y, sr)
    lo_v, hi_v = cfg['prod']['lufs_var_good_range']
    S_loud = 1.0 if (lo_v <= lv <= hi_v) else (max(0.0, lv / lo_v) if lv < lo_v else max(0.0, 1.0 - (lv - hi_v) / hi_v))
    mr_lo, mr_hi = cfg['prod']['ms_ratio_good_range']
    S_stereo = 1.0 if (mr_lo <= msr <= mr_hi) else (max(0.0, msr / mr_lo) if msr < mr_lo else max(0.0, 1.0 - (msr - mr_hi) / mr_hi))

    # --- Originality
    sim_max = max_similarity_to_index(y, sr, ref_index)
    sim_good = cfg['originality']['sim_good']; sim_bad = cfg['originality']['sim_bad']
    O = 1.0 if sim_max <= sim_good else (0.0 if sim_max >= sim_bad else 1.0 - (sim_max - sim_good) / (sim_bad - sim_good))

    # --- 聚合（base ∈ [0,1]）
    T = np.mean([S_br, S_clip, S_dr])
    M = np.clip(np.mean([S_tempo, S_struct, S_harm]) - pen, 0.0, 1.0)
    V = np.mean([S_f0, S_vib, S_hnr])
    P = np.mean([S_bal, S_loud, S_stereo])

    w = cfg['weights'].copy(); w['vocal'] *= p_v
    if cfg['short_clip_adjust']['enable'] and duration_sec < cfg['short_clip_adjust']['duration_thresh_sec']:
        for k, s in cfg['short_clip_adjust']['scale'].items():
            w[k] = w.get(k, 0.0) * float(s)
    ssum = sum(w.values()) + 1e-9
    for k in list(w.keys()):
        w[k] = w[k] / ssum

    base = float(w['tech'] * T + w['music'] * M + w['vocal'] * V + w['prod'] * P + w['orig'] * O)

    # 留到外层做批量校准
    detail = ScoreDetail(
        S_br=S_br, S_clip=S_clip, S_dr=S_dr, crest_db=crest, clip_pct=clip_pct, bitrate_kbps=bitrate_kbps,
        S_tempo=S_tempo, S_struct=S_struct, S_harm=S_harm, P_loop=pen, bpm_mean=bpm_mean, bpm_std=bpm_std,
        K_segments=K, chord_change_rate=ccr, r_max=rmax,
        S_f0=S_f0, S_vib=S_vib, S_hnr=S_hnr, f0_cov=f0_cov, f0_jump_cents=f0_jump_cents,
        vibrato_rate_hz=vib_rate_hz, hnr_db=hnr_db,
        S_bal=S_bal, S_loud=S_loud, S_stereo=S_stereo, low_pct=low, mid_pct=mid, high_pct=high,
        lufs_var=lv, ms_ratio=msr, O_score=O, sim_max=sim_max,
    )
    return float(base), float(p_v), int(sr0), int(channels), detail

# -----------------------------------------------------------------------------
# 可视化
# -----------------------------------------------------------------------------

def radar_plot(scores: Dict[str, float], out_path: str) -> None:
    labels = list(scores.keys())
    vals = np.array(list(scores.values()), dtype=float)
    angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False)
    vals = np.concatenate([vals, [vals[0]]])
    angles = np.concatenate([angles, [angles[0]]])
    fig = plt.figure(figsize=(4, 4))
    ax = plt.subplot(111, polar=True)
    ax.plot(angles, vals)
    ax.fill(angles, vals, alpha=0.25)
    ax.set_thetagrids(angles[:-1] * 180 / np.pi, labels)
    ax.set_ylim(0, 1)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_ssm(y: np.ndarray, sr: int, out_path: str) -> None:
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20)
    X = librosa.util.normalize(mfcc, axis=1)
    S = np.dot(X.T, X)
    fig = plt.figure(figsize=(4, 4))
    plt.imshow(S, origin='lower', aspect='auto')
    plt.title('Self-Similarity (MFCC)')
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_bpm_trajectory(y: np.ndarray, sr: int, out_path: str) -> None:
    onset_env = librosa.onset.onset_strength(y=y, sr=sr)
    tg = librosa.feature.tempogram(onset_envelope=onset_env, sr=sr)
    if _HAS_RHYTHM:
        tempo_frequencies = _rhythm.tempo_frequencies(tg.shape[0], sr=sr, hop_length=512)
    else:
        tempo_frequencies = librosa.tempo_frequencies(tg.shape[0], sr=sr, hop_length=512)
    bpm_seq = tempo_frequencies[np.argmax(tg, axis=0)]
    fig = plt.figure(figsize=(6, 2.6))
    plt.plot(bpm_seq)
    plt.ylabel('BPM'); plt.xlabel('Frame'); plt.title('Tempo Trajectory')
    plt.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)


def plot_f0_vibrato(y: np.ndarray, sr: int, f0_min: float, f0_max: float, out_path: str) -> None:
    f0, _, _ = librosa.pyin(y, fmin=f0_min, fmax=f0_max, sr=sr)
    t = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=512)
    fig = plt.figure(figsize=(6, 2.6))
    plt.plot(t, f0); plt.ylabel('F0 (Hz)'); plt.xlabel('Time (s)'); plt.title('F0 (pyin)')
    plt.tight_layout(); fig.savefig(out_path, dpi=150); plt.close(fig)

# -----------------------------------------------------------------------------
# 报告生成
# -----------------------------------------------------------------------------

def make_single_md(filename: str, duration_sec: float, sr: int, channels: int, p_v: float,
                   weights_final: dict, base_score: float, final_score: float, detail: ScoreDetail,
                   date_str: str, figs_dir: Optional[str]) -> str:
    basename = os.path.splitext(os.path.basename(filename))[0]
    T = float(np.mean([detail.S_br, detail.S_clip, detail.S_dr]))
    M = float(np.clip(np.mean([detail.S_tempo, detail.S_struct, detail.S_harm]) - detail.P_loop, 0.0, 1.0))
    V = float(np.mean([detail.S_f0, detail.S_vib, detail.S_hnr]))
    P = float(np.mean([detail.S_bal, detail.S_loud, detail.S_stereo]))
    O = float(detail.O_score)

    radar = f"./figs/{basename}_radar.png" if figs_dir else ""
    ssm = f"./figs/{basename}_ssm.png" if figs_dir else ""
    bpm = f"./figs/{basename}_bpm.png" if figs_dir else ""
    f0v = f"./figs/{basename}_f0_vibrato.png" if figs_dir else ""

    md = f"""
# AIMEQ 百分制评分报告（Full 版）

> 文件：`{os.path.basename(filename)}`  
> 时长：{duration_sec:.1f}s | 采样率：{sr} Hz | 声道：{channels} | 评分日期：{date_str}

**基础分（0..100）**：{base_score*100:.1f}  
**最终分（0..100）**：**{final_score:.1f}**

## 实际权重（已按 p_v={p_v:.2f} 自适应归一）
- Tech={weights_final['tech']:.2f} / Music={weights_final['music']:.2f} / Vocal={weights_final['vocal']:.2f} / Prod={weights_final['prod']:.2f} / Orig={weights_final['orig']:.2f}

## 维度概览（0..1）
- Tech={T:.2f}  Music={M:.2f}  Vocal={V:.2f}  Prod={P:.2f}  Orig/Loop={O:.2f}

## 可视化
- 雷达：`{radar}` ；SSM：`{ssm}` ；BPM：`{bpm}` ；F0：`{f0v}`
"""
    return md

# -----------------------------------------------------------------------------
# 批量辅助：收集路径 / 计算 base 分布 / 在线拟合校准
# -----------------------------------------------------------------------------

def collect_audio_paths(input_path: str, recursive: bool) -> List[str]:
    exts = {'.wav', '.flac', '.mp3', '.m4a', '.aac', '.ogg'}
    paths: List[str] = []
    if os.path.isdir(input_path):
        for root, _, fs in os.walk(input_path):
            for f in fs:
                if os.path.splitext(f)[1].lower() in exts:
                    paths.append(os.path.join(root, f))
            if not recursive:
                break
    else:
        if os.path.splitext(input_path)[1].lower() in exts:
            paths = [input_path]
    return paths


def compute_base_scores(paths: List[str], cfg: dict, ref_index: Optional[str]) -> Tuple[np.ndarray, List[Tuple]]:
    bases = []
    meta = []  # (path, p_v, sr, ch, detail)
    for i, p in enumerate(paths, 1):
        try:
            base, p_v, sr0, ch, detail = score_single_file(p, cfg, ref_index, save_figs_dir=None)
            bases.append(base)
            meta.append((p, p_v, sr0, ch, detail))
            print(f"[BASE] {i}/{len(paths)} {p} -> {base*100:.1f}")
        except Exception as e:
            print(f"[WARN] base计算失败: {p}: {e}")
    return np.array(bases, dtype=float), meta


def online_zscore_params(bases: np.ndarray) -> Tuple[float, float]:
    mu = float(np.mean(bases))
    sigma = float(np.std(bases) + 1e-9)
    return mu, sigma


def fit_quantile_knots(bases: np.ndarray, tgt_knots: Sequence[float]) -> Tuple[List[float], List[float]]:
    src_q = [0.10, 0.50, 0.90]
    qs = np.quantile(bases, src_q).tolist()
    return list(qs), list(tgt_knots)

# -----------------------------------------------------------------------------
# CLI
# -----------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(description='AIMEQ 百分制评分脚本 · Full 版（自动校准/对比度/分位数）')
    ap.add_argument('input', nargs='?', help='音频文件或目录')
    ap.add_argument('--recursive', action='store_true', help='目录评分时递归')
    ap.add_argument('--config', help='YAML/JSON 配置路径（可覆盖 DEFAULT_CONFIG）')
    ap.add_argument('--ref-index', help='参考库索引 .pkl（用于相似度）')
    ap.add_argument('--build-index', help='构建参考库索引，提供目录')
    ap.add_argument('--report', help='Markdown 报告输出路径')
    ap.add_argument('--figs', help='图表输出目录')
    ap.add_argument('--calib', choices=['auto', 'none', 'contrast', 'zscore', 'quantile'], help='覆盖配置中的 calibration.mode')
    # 拟合
    ap.add_argument('--fit-calib', nargs='*', help='对这些路径拟合 zscore（可为一个或多个文件/目录）')
    ap.add_argument('--target-mean', type=float, default=0.82, help='zscore 目标均值（0..1）')
    ap.add_argument('--target-std', type=float, default=0.08, help='zscore 目标标准差（0..1）')
    ap.add_argument('--fit-quantile', nargs='*', help='对这些路径拟合分位数映射')
    ap.add_argument('--q-target', nargs=3, type=float, default=[0.70, 0.82, 0.94], help='分位数目标节点 (P10,P50,P90)')
    ap.add_argument('--save-calib', help='保存拟合得到的校准片段到 YAML/JSON')
    return ap.parse_args()


def load_user_config(path: Optional[str]) -> dict:
    import json
    try:
        import yaml
    except Exception:
        yaml = None
    cfg = DEFAULT_CONFIG.copy()
    if not path:
        return cfg
    if not os.path.exists(path):
        print(f"[WARN] config 不存在：{path}，使用默认配置")
        return cfg
    try:
        if path.lower().endswith(('.yml', '.yaml')) and yaml is not None:
            with open(path, 'r', encoding='utf-8') as f:
                user = yaml.safe_load(f)
        elif path.lower().endswith('.json'):
            with open(path, 'r', encoding='utf-8') as f:
                user = json.load(f)
        else:
            # 尝试 YAML，否则 JSON
            try:
                with open(path, 'r', encoding='utf-8') as f:
                    user = yaml.safe_load(f) if yaml is not None else json.load(f)
            except Exception:
                with open(path, 'r', encoding='utf-8') as f:
                    user = json.load(f)
        # 递归合并
        def merge(a, b):
            for k, v in (b or {}).items():
                if isinstance(v, dict) and isinstance(a.get(k), dict):
                    merge(a[k], v)
                else:
                    a[k] = v
            return a
        cfg = merge(cfg, user)
    except Exception as e:
        print(f"[WARN] 读取配置失败，使用默认：{e}")
    return cfg


def save_calib_snippet(path: str, snippet: dict) -> None:
    import json
    try:
        if path.lower().endswith(('.yml', '.yaml')):
            import yaml
            with open(path, 'w', encoding='utf-8') as f:
                yaml.safe_dump(snippet, f, allow_unicode=True, sort_keys=False)
        else:
            with open(path, 'w', encoding='utf-8') as f:
                json.dump(snippet, f, ensure_ascii=False, indent=2)
        print(f"[OK] 校准片段已保存 => {path}")
    except Exception as e:
        print(f"[WARN] 保存校准片段失败：{e}")

# -----------------------------------------------------------------------------
# 主程序
# -----------------------------------------------------------------------------

def main():
    args = parse_args()

    if args.build_index:
        out = args.ref_index or 'ref_index.pkl'
        build_ref_index(args.build_index, out)
        return

    cfg = load_user_config(args.config)
    if args.calib:
        cfg['calibration']['mode'] = args.calib

    # 离线拟合：zscore
    if args.fit_calib is not None:
        target_mean = float(args.target_mean)
        target_std = float(args.target_std)
        all_paths: List[str] = []
        for p in (args.fit_calib if len(args.fit_calib) > 0 else [os.getcwd()]):
            all_paths.extend(collect_audio_paths(p, recursive=args.recursive))
        if not all_paths:
            print('[ERR] 未找到音频用于拟合')
            return
        bases, _ = compute_base_scores(all_paths, cfg, args.ref_index)
        mu, sigma = online_zscore_params(bases)
        snippet = {
            'calibration': {
                'mode': 'zscore',
                'target_mean': target_mean,
                'target_std': target_std,
                'zscore': {'mu': round(mu, 6), 'sigma': round(sigma, 6)}
            }
        }
        print(f"[FIT-ZSCORE] n={len(bases)} mu={mu:.4f} sigma={sigma:.4f} -> target_mean={target_mean:.4f} target_std={target_std:.4f}")
        if args.save_calib:
            save_calib_snippet(args.save_calib, snippet)
        else:
            # 打印 YAML 片段，若无 pyyaml 则打印 JSON
            try:
                import yaml
                print("\n# 将以下片段放入你的配置文件：")
                print(yaml.safe_dump(snippet, allow_unicode=True, sort_keys=False))
            except Exception:
                import json
                print("\n# 将以下片段放入你的配置文件(JSON)：")
                print(json.dumps(snippet, ensure_ascii=False, indent=2))
        return

    # 离线拟合：quantile
    if args.fit_quantile is not None:
        all_paths: List[str] = []
        for p in (args.fit_quantile if len(args.fit_quantile) > 0 else [os.getcwd()]):
            all_paths.extend(collect_audio_paths(p, recursive=args.recursive))
        if not all_paths:
            print('[ERR] 未找到音频用于拟合')
            return
        bases, _ = compute_base_scores(all_paths, cfg, args.ref_index)
        src_knots, tgt_knots = fit_quantile_knots(bases, args.q_target)
        snippet = {
            'calibration': {
                'mode': 'quantile',
                'quantile': {'knots_src': [round(x, 6) for x in src_knots], 'knots_tgt': list(map(float, args.q_target))}
            }
        }
        print(f"[FIT-QUANT] src_knots={src_knots} -> tgt_knots={args.q_target}")
        if args.save_calib:
            save_calib_snippet(args.save_calib, snippet)
        else:
            try:
                import yaml
                print("\n# 将以下片段放入你的配置文件：")
                print(yaml.safe_dump(snippet, allow_unicode=True, sort_keys=False))
            except Exception:
                import json
                print("\n# 将以下片段放入你的配置文件(JSON)：")
                print(json.dumps(snippet, ensure_ascii=False, indent=2))
        return

    # 正常评分流程
    if not args.input:
        print('[ERR] 缺少 input 路径')
        return

    paths = collect_audio_paths(args.input, recursive=args.recursive)
    if not paths:
        print('[ERR] 未找到音频文件')
        return

    if args.report:
        os.makedirs(os.path.dirname(args.report) or '.', exist_ok=True)
    if args.figs:
        os.makedirs(args.figs, exist_ok=True)

    # 先计算 base 分布（用于 online zscore/quantile）
    bases, metas = compute_base_scores(paths, cfg, args.ref_index)
    if len(bases) == 0:
        print('[ERR] 无法得到基础分')
        return

    # 选择校准模式
    mode = cfg['calibration'].get('mode', 'auto')
    if mode == 'auto':
        mode = 'zscore' if len(paths) > 1 else 'contrast'
    print(f"[CALIB] mode={mode}")

    # 生成映射
    if mode == 'none':
        mapped = bases
    elif mode == 'contrast':
        mapped = apply_contrast(bases, cfg['calibration']['contrast'])
    elif mode == 'zscore':
        mu = cfg['calibration']['zscore'].get('mu')
        sigma = cfg['calibration']['zscore'].get('sigma')
        if (mu is None) or (sigma is None):
            mu, sigma = online_zscore_params(bases)
            print(f"[Z-SCORE] online mu={mu:.4f} sigma={sigma:.4f}")
        mapped = apply_zscore(bases, float(mu), float(sigma), float(cfg['calibration']['target_mean']), float(cfg['calibration']['target_std']))
    elif mode == 'quantile':
        qcfg = cfg['calibration']['quantile']
        ks, kt = qcfg.get('knots_src'), qcfg.get('knots_tgt')
        if (ks is None) or (len(ks) != 3):
            ks, _ = fit_quantile_knots(bases, qcfg.get('knots_tgt', [0.70, 0.82, 0.94]))
            print(f"[QUANT] online knots_src={ks}")
        mapped = apply_quantile(bases, ks, qcfg.get('knots_tgt', [0.70, 0.82, 0.94]))
    else:
        mapped = bases

    # 输出与报告
    md_out = io.StringIO()
    finals: List[float] = []
    for i, (p, p_v, sr0, ch, detail) in enumerate(metas, 1):
        base = float(bases[i-1])
        g = float(mapped[i-1])
        final = 100.0 * g
        finals.append(final)

        # 显示权重（与聚合一致）
        w = DEFAULT_CONFIG['weights'].copy(); w['vocal'] *= p_v
        info = sf.info(p); duration_sec = info.frames / info.samplerate
        if DEFAULT_CONFIG.get('short_clip_adjust', {}).get('enable', False) and duration_sec < DEFAULT_CONFIG['short_clip_adjust']['duration_thresh_sec']:
            for k, s in DEFAULT_CONFIG['short_clip_adjust']['scale'].items():
                w[k] = w.get(k, 0.0) * float(s)
        ssum = sum(w.values()) + 1e-9
        for k in list(w.keys()): w[k] = w[k] / ssum

        # 可视化（可选）
        if args.figs:
            try:
                os.makedirs(args.figs, exist_ok=True)
                base_name = os.path.splitext(os.path.basename(p))[0]
                radar_path = os.path.join(args.figs, f"{base_name}_radar.png")
                radar_plot({'Tech': float(np.mean([detail.S_br, detail.S_clip, detail.S_dr])),
                            'Music': float(np.clip(np.mean([detail.S_tempo, detail.S_struct, detail.S_harm]) - detail.P_loop, 0.0, 1.0)),
                            'Vocal': float(np.mean([detail.S_f0, detail.S_vib, detail.S_hnr])),
                            'Prod': float(np.mean([detail.S_bal, detail.S_loud, detail.S_stereo])),
                            'Orig': float(detail.O_score)}, radar_path)
                ssm_path = os.path.join(args.figs, f"{base_name}_ssm.png")
                y_norm = librosa.util.normalize(librosa.to_mono(sf.read(p, always_2d=True)[0].T))
                plot_ssm(y_norm, DEFAULT_CONFIG['audio']['mono_analysis_sr'], ssm_path)
                bpm_path = os.path.join(args.figs, f"{base_name}_bpm.png")
                plot_bpm_trajectory(y_norm, DEFAULT_CONFIG['audio']['mono_analysis_sr'], bpm_path)
                f0_path = os.path.join(args.figs, f"{base_name}_f0_vibrato.png")
                plot_f0_vibrato(y_norm, DEFAULT_CONFIG['audio']['mono_analysis_sr'], DEFAULT_CONFIG['vocal']['f0_min_hz'], DEFAULT_CONFIG['vocal']['f0_max_hz'], f0_path)
            except Exception as e:
                print(f"[FIG][WARN] {p}: {e}")

        print(f"[{i}/{len(metas)}] base={base*100:.1f} -> final={final:.1f} | {p}")
        md = make_single_md(p, duration_sec, sr0, ch, p_v, w, base, final, detail, datetime.now().strftime('%Y-%m-%d'), args.figs)
        md_out.write(md + "\n\n")

    if args.report:
        with open(args.report, 'w', encoding='utf-8') as f:
            f.write(md_out.getvalue())
        print(f"[OK] 报告已写入: {args.report}")
    else:
        print(md_out.getvalue())

    arr = np.array(finals)
    print(f"平均分: {arr.mean():.1f} ± {arr.std():.1f}")


if __name__ == '__main__':
    main()
