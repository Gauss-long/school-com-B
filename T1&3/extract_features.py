#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
extract_features.py
Produce song-level features for each WAV under a root:
  A: log-Mel statistics (+ deltas, optional 2D-DCT block)
  B: CQCC statistics (via CQT -> log -> linear interp -> DCT -> cepstra + deltas)
  C: SSL (e.g., WavLM/Wav2Vec2) pooled embeddings from selected hidden layers

Outputs .npy per file, mirroring directory structure from --wav_root to --out_root.

Examples:
  # A+B only
  python extract_features.py --wav_root data/wav16k --out_root data/features

  # A+B+C with SSL on GPU, center-crop 15s for SSL分支避免显存炸
  python extract_features.py --wav_root data/wav16k --out_root data/features \
      --use_wavlm --device cuda --wavlm_max_sec 15 --wavlm_layers 8 12
"""
import argparse, os, sys, warnings
import numpy as np
warnings.filterwarnings("ignore", message="Wavelet basis with max frequency")  # quiet librosa CQT nyquist warn
warnings.filterwarnings("ignore", message="Support for mismatched key_padding_mask and attn_mask is deprecated")

import librosa
from sklearn.preprocessing import normalize
from scipy.fftpack import dct
from scipy.interpolate import interp1d

# Optional (for SSL). Script remains usable without transformers/torch if --use_wavlm is False.
try:
    import torch
    from transformers import AutoModel, AutoFeatureExtractor, AutoConfig
except Exception:
    torch = None
    AutoModel = AutoFeatureExtractor = AutoConfig = None

# Cache for SSL model & feature extractor to avoid reloading each file
_SSL_CACHE = {}  # {(model_name, device): (feature_extractor, model)}

def stats_pool(x, extra_quantiles=(0.1, 0.9)):
    """x: (T, D) or (D,) -> 1D vector of pooled stats per-dim."""
    x = np.atleast_2d(x)
    mean = x.mean(axis=0)
    std = x.std(axis=0) + 1e-8
    xc = x - mean
    skew = (np.mean((xc / std)**3, axis=0))
    kurt = (np.mean((xc / std)**4, axis=0) - 3.0)
    qs = [np.quantile(x, q, axis=0) for q in extra_quantiles]
    return np.concatenate([mean, std, skew, kurt] + qs, axis=0)

def compute_logmel(y, sr, n_mels=64, fmin=20, fmax=8000, n_fft=400, hop=160, add_2ddct=False):
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=n_mels, fmin=fmin, fmax=fmax,
                                       n_fft=n_fft, hop_length=hop, window='hann', power=2.0)
    S_db = librosa.power_to_db(S, ref=np.max)
    d1 = librosa.feature.delta(S_db)
    d2 = librosa.feature.delta(S_db, order=2)
    feats = [stats_pool(S_db.T), stats_pool(d1.T), stats_pool(d2.T)]
    if add_2ddct:
        try:
            H, W = S_db.shape
            h = min(8, H); w = min(8, W)
            grid_m = np.linspace(0, H-1, h).astype(int)
            grid_t = np.linspace(0, W-1, w).astype(int)
            S_small = S_db[grid_m][:, grid_t]
            D = dct(dct(S_small.T, norm='ortho').T, norm='ortho')
            feats.append(D.flatten())
        except Exception:
            pass
    return np.concatenate(feats, axis=0)

def compute_cqcc(y, sr, bins_per_octave=48, fmin=20.0, fmax=None, num_ceps=36):
    """
    Approx CQCC:
      CQT -> log-mag -> interpolate to linear freq grid -> DCT -> cepstra.
    Then deltas + stats pooling. With Nyquist safety.
    """
    nyq = sr / 2.0
    if fmax is None or fmax <= 0:
        fmax = nyq
    # avoid exceeding Nyquist
    n_octaves = int(np.floor(np.log2(max(fmax, 1.0) / max(fmin, 1e-6))))
    n_bins = max(1, n_octaves * bins_per_octave)
    while fmin * (2.0 ** (n_bins / float(bins_per_octave))) >= nyq and n_bins > 1:
        n_bins -= 1

    C = librosa.cqt(y=y, sr=sr, fmin=fmin, n_bins=n_bins,
                    bins_per_octave=bins_per_octave, hop_length=160)
    C = np.abs(C) + 1e-10
    C_log = np.log(C)
    freqs = librosa.cqt_frequencies(n_bins=n_bins, fmin=fmin, bins_per_octave=bins_per_octave)

    lin_bins = 256
    lin_grid = np.linspace(fmin, fmax, lin_bins)
    f = interp1d(freqs, C_log, kind='linear', axis=0, bounds_error=False, fill_value='extrapolate')
    C_lin = f(lin_grid)

    cepstra = dct(C_lin, type=2, axis=0, norm='ortho')[:num_ceps, :]
    d1 = librosa.feature.delta(cepstra)
    d2 = librosa.feature.delta(cepstra, order=2)
    return np.concatenate([stats_pool(cepstra.T), stats_pool(d1.T), stats_pool(d2.T)], axis=0)

def _get_ssl(model_name, device):
    """
    Load any HF speech SSL model (WavLM/Wav2Vec2/etc.) with hidden_states.
    Force float32 to avoid FP16/FP32 mismatch across platforms.
    """
    key = (model_name, device)
    if key in _SSL_CACHE:
        return _SSL_CACHE[key]
    if AutoModel is None:
        raise RuntimeError("transformers/torch not available. Install to use --use_wavlm.")

    config = AutoConfig.from_pretrained(model_name, output_hidden_states=True)
    # try safetensors + float32; fallback if transformers too老
    try:
        try:
            model = AutoModel.from_pretrained(model_name, config=config, torch_dtype=torch.float32, use_safetensors=True)
        except Exception:
            model = AutoModel.from_pretrained(model_name, config=config, torch_dtype=torch.float32)

    except TypeError:
        model = AutoModel.from_pretrained(model_name, config=config, torch_dtype=torch.float32)
    model.to(device)
    model.eval()

    try:
        fe = AutoFeatureExtractor.from_pretrained(model_name)
    except Exception:
        from transformers import AutoProcessor
        proc = AutoProcessor.from_pretrained(model_name)
        fe = getattr(proc, "feature_extractor", None)
        if fe is None:
            raise RuntimeError("Failed to load a valid feature extractor for the SSL model.")
    _SSL_CACHE[key] = (fe, model)
    return fe, model

def _center_crop_seconds(y, sr, max_sec):
    if max_sec is None or max_sec <= 0:
        return y
    max_len = int(max_sec * sr)
    if len(y) <= max_len:
        return y
    start = (len(y) - max_len) // 2
    end = start + max_len
    return y[start:end]

def compute_ssl(y, sr, model_name, device="cpu", layers=(4,8,12), max_sec=15.0):
    """
    SSL embeddings with center-crop to max_sec (to avoid OOM on long clips).
    Only SSL branch is cropped; log-Mel/CQCC use full duration.
    """
    # most speech SSL expect 16kHz
    if sr != 16000:
        y = librosa.resample(y, orig_sr=sr, target_sr=16000, res_type='kaiser_best')
        sr = 16000
    y_w = _center_crop_seconds(y, sr, max_sec)

    fe, model = _get_ssl(model_name, device)
    with torch.no_grad():
        inputs = fe(y_w, sampling_rate=sr, return_tensors="pt", padding="longest")
        # match model dtype (we forced float32 above, so这里也转 float32，避免你碰到的 Half/Float 报错)
        dtype = next(model.parameters()).dtype
        inputs = {k: v.to(device=device, dtype=dtype) for k, v in inputs.items()}
        out = model(**inputs)
        hss = out.hidden_states  # tuple, len = num_layers+1; each (B,T,D)
        pooled = []
        for li in layers:
            H = hss[li].squeeze(0).cpu().numpy()  # (T,D)
            pooled.append(stats_pool(H))
        pooled = np.concatenate(pooled, axis=0)
    return pooled

def process_one(wav_path, out_path, args):
    try:
        y, sr = librosa.load(wav_path, sr=16000, mono=True)
        y = y.astype(np.float32)
        # A: log-Mel stats (+ deltas)
        a_vec = compute_logmel(y, sr, n_mels=args.n_mels, add_2ddct=args.add_2ddct)
        # B: CQCC stats
        b_vec = compute_cqcc(y, sr, bins_per_octave=args.bins_per_octave, fmin=args.cqcc_fmin,
                             fmax=args.cqcc_fmax if args.cqcc_fmax>0 else None, num_ceps=args.cqcc_ceps)
        feats = [a_vec, b_vec]
        # C: SSL pooled layers (optional)
        if args.use_wavlm:
            c_vec = compute_ssl(y, sr, model_name=args.wavlm_model, device=args.device,
                                layers=tuple(args.wavlm_layers), max_sec=args.wavlm_max_sec)
            feats.append(c_vec)
        feats_norm = [normalize(f.reshape(1, -1))[0] for f in feats]
        x = np.concatenate(feats_norm, axis=0).astype(np.float32)

        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        np.save(out_path, x)
        return True, x.shape[0]
    except Exception as e:
        return False, str(e)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--wav_root", required=True)
    ap.add_argument("--out_root", required=True)
    # log-Mel
    ap.add_argument("--n_mels", type=int, default=64)
    ap.add_argument("--add_2ddct", action="store_true")
    # CQCC
    ap.add_argument("--bins_per_octave", type=int, default=48)
    ap.add_argument("--cqcc_ceps", type=int, default=36)
    ap.add_argument("--cqcc_fmin", type=float, default=20.0)
    ap.add_argument("--cqcc_fmax", type=float, default=-1.0, help="<=0 means sr/2")
    # SSL (WavLM/Wav2Vec2)
    ap.add_argument("--use_wavlm", action="store_true")
    ap.add_argument("--wavlm_model", type=str, default="facebook/wav2vec2-base-960h")  # 也可换 microsoft/wavlm-base
    ap.add_argument("--wavlm_layers", type=int, nargs="+", default=[8,12])
    ap.add_argument("--wavlm_max_sec", type=float, default=15.0, help="center-crop seconds for SSL only")
    ap.add_argument("--device", type=str, default="cpu", help="cpu or cuda")
    args = ap.parse_args()

    # gather wavs
    wavs = []
    for root, _, files in os.walk(args.wav_root):
        for fn in files:
            if fn.lower().endswith(".wav"):
                wavs.append(os.path.join(root, fn))
    if not wavs:
        print("No WAV files found.", file=sys.stderr)
        sys.exit(2)

    print(f"Found {len(wavs)} wavs. Extracting features to: {args.out_root}")
    n_ok=0; dims=[]
    for i, wp in enumerate(sorted(wavs)):
        rel = os.path.relpath(wp, args.wav_root)
        outp = os.path.join(args.out_root, os.path.splitext(rel)[0] + ".npy")
        ok, info = process_one(wp, outp, args)
        if ok:
            n_ok+=1; dims.append(info)
        else:
            print(f"[WARN] {rel}: {info}", file=sys.stderr)
        if (i+1)%50==0:
            print(f"... {i+1}/{len(wavs)} done")
    if dims:
        uniq = sorted(set(dims))
        print(f"Done. ok={n_ok}/{len(wavs)}. Example dims: {uniq[:5]}{'...' if len(uniq)>5 else ''}")
    else:
        print(f"Done. ok={n_ok}/{len(wavs)}.")

if __name__ == "__main__":
    main()
