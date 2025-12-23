import hashlib
import os
import pickle
import queue
import threading
import time
from pathlib import Path
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import mne
import numpy as np
import pandas as pd
import xgboost  # noqa: F401
from mne.preprocessing import ICA
from scipy.integrate import trapezoid
from scipy.signal import welch
from sklearn.base import BaseEstimator, TransformerMixin

mne.set_log_level("WARNING")

RANDOM_STATE = 42

BANDS = {
    "delta": (0.5, 4),
    "theta": (4, 8),
    "alpha": (8, 12),
    "beta": (12, 30),
    "gamma": (30, 45),
}

L_FREQ = 0.5
H_FREQ = 45.0
INCLUDE_RELATIVE = True
USE_LOG_POWER = True

USE_ICA = False
ICA_N_COMPONENTS = 0.99
ICA_MAX_ITER = 300
ICA_DECIM = 3

EPOCH_DURATION = 2.0
EPOCH_OVERLAP = 1.0
REJECT_UV = None

USE_CHANNEL_FEATURES = False
USE_CHANNEL_SUMMARY = True

CACHE_VERSION = "v3"
CACHE_DIR = Path("feature_cache")


class RMTDenoiser(BaseEstimator, TransformerMixin):
    def __init__(self, fallback_components=10):
        self.fallback_components = fallback_components

    def fit(self, X, y=None):
        X = np.asarray(X)
        C = np.cov(X, rowvar=False)
        eigvals, eigvecs = np.linalg.eigh(C)

        order = np.argsort(eigvals)[::-1]
        eigvals = eigvals[order]
        eigvecs = eigvecs[:, order]

        n_features = X.shape[1]
        n_samples = X.shape[0]
        q = n_features / float(n_samples)
        lambda_plus = (1 + np.sqrt(q)) ** 2

        signal_mask = eigvals > lambda_plus
        if not np.any(signal_mask):
            k = min(self.fallback_components, eigvecs.shape[1])
            self.components_ = eigvecs[:, :k]
            self.mode_ = "topk_fallback"
        else:
            self.components_ = eigvecs[:, signal_mask]
            self.mode_ = "rmt"

        self.lambda_plus_ = lambda_plus
        self.n_components_ = self.components_.shape[1]
        return self

    def transform(self, X):
        X = np.asarray(X)
        if not hasattr(self, "components_"):
            raise RuntimeError("RMTDenoiser must be fitted before transform")
        if self.components_.size == 0:
            return X
        return X @ self.components_


RMTDenoiser.__module__ = "__main__"


def _safe_nperseg(nperseg, n_samples):
    return max(16, min(nperseg, n_samples))


def _cache_signature():
    return repr(
        {
            "CACHE_VERSION": CACHE_VERSION,
            "BANDS": BANDS,
            "L_FREQ": L_FREQ,
            "H_FREQ": H_FREQ,
            "INCLUDE_RELATIVE": INCLUDE_RELATIVE,
            "USE_LOG_POWER": USE_LOG_POWER,
            "USE_ICA": USE_ICA,
            "ICA_N_COMPONENTS": ICA_N_COMPONENTS,
            "ICA_MAX_ITER": ICA_MAX_ITER,
            "ICA_DECIM": ICA_DECIM,
            "EPOCH_DURATION": EPOCH_DURATION,
            "EPOCH_OVERLAP": EPOCH_OVERLAP,
            "REJECT_UV": REJECT_UV,
            "USE_CHANNEL_FEATURES": USE_CHANNEL_FEATURES,
            "USE_CHANNEL_SUMMARY": USE_CHANNEL_SUMMARY,
        }
    )


def _cache_key(file_path):
    path = Path(file_path)
    stat = path.stat()
    raw = f"{path.resolve()}|{stat.st_mtime}|{stat.st_size}|{_cache_signature()}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def apply_filters(raw, l_freq=L_FREQ, h_freq=H_FREQ):
    raw = raw.copy()
    raw.filter(l_freq=l_freq, h_freq=h_freq, fir_design="firwin", verbose=False, n_jobs=-1)

    line_freq = raw.info.get("line_freq")
    if line_freq:
        freqs = [float(line_freq)]
    else:
        freqs = [50.0, 60.0]

    nyquist = raw.info["sfreq"] / 2.0
    freqs = [f for f in freqs if f < nyquist]
    if freqs:
        raw.notch_filter(freqs=freqs, verbose=False, n_jobs=-1)

    return raw


def apply_ica(raw):
    if not USE_ICA:
        return raw

    eog_picks = mne.pick_types(raw.info, eog=True)
    if len(eog_picks) == 0:
        return raw

    try:
        picks = mne.pick_types(raw.info, eeg=True, eog=True, exclude="bads")
        ica = ICA(
            n_components=ICA_N_COMPONENTS,
            random_state=RANDOM_STATE,
            max_iter=ICA_MAX_ITER,
            method="fastica",
        )
        ica.fit(raw, picks=picks, decim=ICA_DECIM, verbose=False)
        eog_inds, _ = ica.find_bads_eog(raw, verbose=False)
        if eog_inds:
            ica.exclude = eog_inds
            raw = ica.apply(raw.copy())
    except Exception as exc:
        print(f"ICA skipped: {exc}")

    return raw


def pick_eeg_channels(raw):
    picks = mne.pick_types(raw.info, eeg=True, eog=False, ecg=False, emg=False, misc=False, exclude="bads")
    if len(picks) > 0:
        return picks

    common = [
        "FP1",
        "FP2",
        "F3",
        "F4",
        "F7",
        "F8",
        "FZ",
        "C3",
        "C4",
        "CZ",
        "P3",
        "P4",
        "PZ",
        "O1",
        "O2",
        "T3",
        "T4",
        "T5",
        "T6",
    ]
    eeg_like = []
    for idx, name in enumerate(raw.info["ch_names"]):
        up = name.upper()
        if "EEG" in up or any(tag in up for tag in common):
            eeg_like.append(idx)

    return np.array(eeg_like, dtype=int)


def compute_bandpowers(data, sf):
    nperseg = _safe_nperseg(int(sf * 2), data.shape[-1])
    freqs, psd = welch(data, sf, nperseg=nperseg)

    total_mask = (freqs >= L_FREQ) & (freqs <= H_FREQ)
    total_power = trapezoid(psd[total_mask], freqs[total_mask]) if np.any(total_mask) else np.nan

    powers = {}
    for band_name, band in BANDS.items():
        fmin, fmax = band
        idx = (freqs >= fmin) & (freqs <= fmax)
        if np.any(idx):
            powers[band_name] = trapezoid(psd[idx], freqs[idx])
        else:
            powers[band_name] = np.nan

    return powers, total_power


def _epoch_raw(raw):
    if EPOCH_DURATION <= 0:
        return None
    reject = {"eeg": REJECT_UV * 1e-6} if REJECT_UV else None
    try:
        epochs = mne.make_fixed_length_epochs(
            raw,
            duration=EPOCH_DURATION,
            overlap=EPOCH_OVERLAP,
            preload=True,
            reject=reject,
            reject_by_annotation=True,
            verbose=False,
        )
    except TypeError:
        epochs = mne.make_fixed_length_epochs(
            raw,
            duration=EPOCH_DURATION,
            overlap=EPOCH_OVERLAP,
            preload=True,
            verbose=False,
        )
        if reject and "eeg" in reject:
            data = epochs.get_data()
            ptp = np.ptp(data, axis=2)
            bad_idx = np.where(ptp.max(axis=1) > reject["eeg"])[0]
            if len(bad_idx):
                epochs.drop(bad_idx, reason="manual-reject")
    except Exception as exc:
        print(f"Epoching skipped: {exc}")
        return None

    return epochs if len(epochs) > 0 else None


def _add_summary(features, prefix, values):
    arr = np.array(values, dtype=float)
    if arr.size == 0:
        features[f"{prefix}_mean"] = np.nan
        features[f"{prefix}_median"] = np.nan
        features[f"{prefix}_std"] = np.nan
        return

    features[f"{prefix}_mean"] = np.nanmean(arr)
    features[f"{prefix}_median"] = np.nanmedian(arr)
    features[f"{prefix}_std"] = np.nanstd(arr)


def extract_features(file_path, label=None, cache_enabled=True):
    cache_path = None
    if cache_enabled:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_path = CACHE_DIR / f"{_cache_key(file_path)}.pkl"
        if cache_path.exists():
            with open(cache_path, "rb") as f:
                cached = pickle.load(f)
            cached["label"] = label
            return cached

    raw = mne.io.read_raw_edf(str(file_path), preload=True, verbose=False)
    raw = apply_filters(raw)
    raw = apply_ica(raw)

    picks = pick_eeg_channels(raw)
    if picks.size == 0:
        picks = np.arange(len(raw.ch_names))

    raw.pick(picks)
    try:
        raw.set_eeg_reference("average", projection=False, verbose=False)
    except Exception:
        pass

    epochs = _epoch_raw(raw)
    if epochs is None:
        data = raw.get_data()[np.newaxis, ...]
    else:
        data = epochs.get_data()

    sf = raw.info["sfreq"]

    features = {
        "label": label,
        "file": os.path.basename(str(file_path)),
        "file_path": str(file_path),
    }

    channel_band_values = {band: [] for band in BANDS}
    channel_band_rel_values = {band: [] for band in BANDS}
    channel_total_values = []

    for ch_idx, ch_name in enumerate(raw.info["ch_names"]):
        band_vals = {band: [] for band in BANDS}
        band_rel_vals = {band: [] for band in BANDS}
        total_vals = []

        for epoch in data[:, ch_idx, :]:
            powers, total_power = compute_bandpowers(epoch, sf)
            total_vals.append(total_power)

            for band_name, pwr in powers.items():
                if USE_LOG_POWER and not np.isnan(pwr):
                    pwr_value = np.log10(pwr + 1e-12)
                else:
                    pwr_value = pwr
                band_vals[band_name].append(pwr_value)

                if INCLUDE_RELATIVE:
                    rel = pwr / total_power if total_power and total_power > 0 else np.nan
                    band_rel_vals[band_name].append(rel)

        total_avg = np.nanmean(total_vals) if total_vals else np.nan
        if USE_LOG_POWER and not np.isnan(total_avg):
            total_avg = np.log10(total_avg + 1e-12)
        channel_total_values.append(total_avg)

        for band_name in BANDS:
            avg = np.nanmean(band_vals[band_name]) if band_vals[band_name] else np.nan
            if USE_CHANNEL_FEATURES:
                features[f"{ch_name}_{band_name}"] = avg
            channel_band_values[band_name].append(avg)

            if INCLUDE_RELATIVE:
                rel_avg = np.nanmean(band_rel_vals[band_name]) if band_rel_vals[band_name] else np.nan
                if USE_CHANNEL_FEATURES:
                    features[f"{ch_name}_{band_name}_rel"] = rel_avg
                channel_band_rel_values[band_name].append(rel_avg)

    if USE_CHANNEL_SUMMARY:
        _add_summary(features, "summary_total", channel_total_values)
        for band_name in BANDS:
            _add_summary(features, f"summary_{band_name}", channel_band_values[band_name])
            if INCLUDE_RELATIVE:
                _add_summary(features, f"summary_{band_name}_rel", channel_band_rel_values[band_name])

    if cache_enabled and cache_path is not None:
        to_cache = dict(features)
        to_cache["label"] = None
        with open(cache_path, "wb") as f:
            pickle.dump(to_cache, f)

    return features


def extract_features_safe(file_path, label=None, cache_enabled=True):
    try:
        return extract_features(file_path, label=label, cache_enabled=cache_enabled)
    except Exception as exc:
        print(f"Failed {file_path}: {exc}")
        return None


def load_edf_metadata(file_path):
    raw = mne.io.read_raw_edf(str(file_path), preload=False, verbose=False)
    sfreq = float(raw.info["sfreq"])
    n_samples = int(raw.n_times)
    duration = n_samples / sfreq if sfreq else 0.0
    ch_names = list(raw.info["ch_names"])
    line_freq = raw.info.get("line_freq")
    return {
        "sfreq": sfreq,
        "n_samples": n_samples,
        "duration_sec": duration,
        "n_channels": len(ch_names),
        "ch_names": ch_names,
        "line_freq": line_freq,
    }


def load_model_artifacts(model_path):
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")
    if path.stat().st_size == 0:
        raise ValueError(f"Model file is empty: {path}")
    with open(path, "rb") as f:
        artifacts = pickle.load(f)
    if "model" not in artifacts or "feature_cols" not in artifacts:
        raise ValueError("Model artifacts missing required keys.")
    return artifacts


def prepare_features(feature_dict, feature_cols):
    df_new = pd.DataFrame([feature_dict])
    X_new = df_new.reindex(columns=feature_cols, fill_value=0)
    return X_new.fillna(0)


def predict_from_features(features, artifacts):
    model = artifacts["model"]
    feature_cols = artifacts["feature_cols"]
    threshold = float(artifacts.get("decision_threshold", 0.5))
    label_map = artifacts.get("label_map", {0: "HC", 1: "MDD"})

    X_new = prepare_features(features, feature_cols)
    prob = model.predict_proba(X_new)[0]
    hc_prob = float(prob[0])
    mdd_prob = float(prob[1])
    pred = 1 if mdd_prob >= threshold else 0
    label = label_map.get(pred, str(pred))
    confidence = mdd_prob if pred == 1 else hc_prob
    margin = mdd_prob - threshold
    return {
        "label": label,
        "hc_prob": hc_prob,
        "mdd_prob": mdd_prob,
        "confidence": confidence,
        "threshold": threshold,
        "margin": margin,
    }


def format_float(value, digits=4):
    if value is None:
        return "-"
    try:
        if np.isnan(value):
            return "-"
    except TypeError:
        return "-"
    return f"{value:.{digits}f}"


def format_percent(value, digits=1):
    if value is None:
        return "-"
    try:
        if np.isnan(value):
            return "-"
    except TypeError:
        return "-"
    return f"{value * 100:.{digits}f}%"


def summarize_channels(ch_names, limit=12):
    if not ch_names:
        return "-"
    if len(ch_names) <= limit:
        return ", ".join(ch_names)
    preview = ", ".join(ch_names[:limit])
    return f"{preview}, +{len(ch_names) - limit} more"


def build_feature_rows(features):
    rows = []

    def add_row(label, prefix):
        rows.append(
            (
                label,
                format_float(features.get(f"{prefix}_mean")),
                format_float(features.get(f"{prefix}_median")),
                format_float(features.get(f"{prefix}_std")),
            )
        )

    add_row("Total", "summary_total")
    for band in BANDS:
        add_row(band.title(), f"summary_{band}")
    if INCLUDE_RELATIVE:
        for band in BANDS:
            add_row(f"{band.title()} (rel)", f"summary_{band}_rel")

    return rows


class EEGApp:
    def __init__(self, root):
        self.root = root
        self.model_artifacts = None
        self.worker = None
        self.queue = queue.Queue()

        self.model_path_var = tk.StringVar(value="mdd_classifier_model.pkl")
        self.edf_path_var = tk.StringVar(value="")
        self.sample_var = tk.StringVar(value="")
        self.use_cache_var = tk.BooleanVar(value=True)

        self.model_status_var = tk.StringVar(value="Model not loaded.")
        self.model_info_var = tk.StringVar(value="Load a model to see metrics.")
        self.status_var = tk.StringVar(value="Ready.")

        self.pred_label_var = tk.StringVar(value="No file loaded")
        self.mdd_prob_var = tk.StringVar(value="-")
        self.hc_prob_var = tk.StringVar(value="-")
        self.threshold_var = tk.StringVar(value="-")
        self.confidence_var = tk.StringVar(value="-")
        self.margin_var = tk.StringVar(value="-")
        self.elapsed_var = tk.StringVar(value="-")

        self.file_name_var = tk.StringVar(value="-")
        self.file_path_var = tk.StringVar(value="-")
        self.duration_var = tk.StringVar(value="-")
        self.sfreq_var = tk.StringVar(value="-")
        self.n_channels_var = tk.StringVar(value="-")
        self.line_freq_var = tk.StringVar(value="-")
        self.channels_preview_var = tk.StringVar(value="-")

        self.sample_map = {}

        self._build_ui()
        self._load_samples()
        self._try_autoload_model()

    def _build_ui(self):
        self.root.title("MDD EEG Desktop Analyzer")
        self.root.geometry("1180x760")
        self.root.minsize(1100, 700)

        colors = {
            "bg": "#f6f4ef",
            "card": "#ffffff",
            "text": "#1f2937",
            "muted": "#6b7280",
            "accent": "#2f6fed",
            "accent_dark": "#1f55bf",
            "good": "#127a4a",
            "warn": "#b45309",
            "bad": "#b91c1c",
            "border": "#e5e7eb",
        }
        self.colors = colors

        style = ttk.Style()
        style.theme_use("clam")
        style.configure("TFrame", background=colors["bg"])
        style.configure("Card.TFrame", background=colors["card"], borderwidth=1, relief="solid")
        style.configure("Inner.TFrame", background=colors["card"])
        style.configure("TLabel", background=colors["bg"], foreground=colors["text"], font=("Segoe UI", 10))
        style.configure("Muted.TLabel", background=colors["bg"], foreground=colors["muted"], font=("Segoe UI", 9))
        style.configure("Header.TLabel", background=colors["bg"], foreground=colors["text"], font=("Segoe UI Semibold", 16))
        style.configure("Subtitle.TLabel", background=colors["bg"], foreground=colors["muted"], font=("Segoe UI", 10))
        style.configure("CardTitle.TLabel", background=colors["card"], foreground=colors["text"], font=("Segoe UI Semibold", 11))
        style.configure("Card.TLabel", background=colors["card"], foreground=colors["text"], font=("Segoe UI", 10))
        style.configure("Result.TLabel", background=colors["card"], foreground=colors["accent"], font=("Segoe UI Semibold", 18))
        style.configure("Good.TLabel", background=colors["card"], foreground=colors["good"], font=("Segoe UI Semibold", 18))
        style.configure("Warn.TLabel", background=colors["card"], foreground=colors["warn"], font=("Segoe UI Semibold", 18))
        style.configure("Bad.TLabel", background=colors["card"], foreground=colors["bad"], font=("Segoe UI Semibold", 18))
        style.configure("TEntry", font=("Segoe UI", 10))
        style.configure("TButton", font=("Segoe UI", 10), padding=(10, 4))
        style.configure(
            "Accent.TButton",
            background=colors["accent"],
            foreground="white",
            font=("Segoe UI Semibold", 10),
            padding=(10, 6),
        )
        style.map(
            "Accent.TButton",
            background=[("active", colors["accent_dark"])],
            foreground=[("disabled", "#d1d5db")],
        )
        style.configure(
            "Treeview",
            background=colors["card"],
            fieldbackground=colors["card"],
            foreground=colors["text"],
            rowheight=24,
        )
        style.configure(
            "Treeview.Heading",
            background="#f0f2f5",
            foreground=colors["text"],
            font=("Segoe UI Semibold", 10),
        )

        self.root.configure(bg=colors["bg"])
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(1, weight=1)

        header = ttk.Frame(self.root, padding=(24, 18), style="TFrame")
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(0, weight=1)

        ttk.Label(header, text="MDD EEG Desktop Analyzer", style="Header.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(
            header,
            text="EDF feature extraction and MDD vs HC prediction",
            style="Subtitle.TLabel",
        ).grid(row=1, column=0, sticky="w", pady=(4, 0))

        content = ttk.Frame(self.root, padding=(24, 12), style="TFrame")
        content.grid(row=1, column=0, sticky="nsew")
        content.columnconfigure(0, weight=1, uniform="cols")
        content.columnconfigure(1, weight=2, uniform="cols")
        content.rowconfigure(0, weight=1)

        controls = ttk.Frame(content, style="Card.TFrame", padding=(14, 12))
        controls.grid(row=0, column=0, sticky="nsew", padx=(0, 12))
        controls.columnconfigure(0, weight=1)

        results = ttk.Frame(content, style="Card.TFrame", padding=(16, 12))
        results.grid(row=0, column=1, sticky="nsew")
        results.columnconfigure(0, weight=1)
        results.rowconfigure(7, weight=1)

        self._build_controls(controls)
        self._build_results(results)

    def _build_controls(self, parent):
        row = 0
        ttk.Label(parent, text="Inputs", style="CardTitle.TLabel").grid(row=row, column=0, sticky="w")
        row += 1

        ttk.Label(parent, text="Model file", style="Card.TLabel").grid(row=row, column=0, sticky="w", pady=(8, 2))
        row += 1

        model_row = ttk.Frame(parent, style="Inner.TFrame")
        model_row.grid(row=row, column=0, sticky="ew")
        model_row.columnconfigure(0, weight=1)

        model_entry = ttk.Entry(model_row, textvariable=self.model_path_var)
        model_entry.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        ttk.Button(model_row, text="Browse", command=self._browse_model).grid(row=0, column=1, padx=(0, 6))
        ttk.Button(model_row, text="Load", command=self._load_model).grid(row=0, column=2)
        row += 1

        ttk.Label(parent, textvariable=self.model_status_var, style="Muted.TLabel").grid(
            row=row, column=0, sticky="w", pady=(4, 2)
        )
        row += 1

        model_info = tk.Label(
            parent,
            textvariable=self.model_info_var,
            bg=self.colors["card"],
            fg=self.colors["muted"],
            anchor="w",
            justify="left",
            font=("Segoe UI", 9),
        )
        model_info.grid(row=row, column=0, sticky="ew", pady=(0, 8))
        row += 1

        ttk.Separator(parent).grid(row=row, column=0, sticky="ew", pady=(6, 10))
        row += 1

        ttk.Label(parent, text="EDF file", style="Card.TLabel").grid(row=row, column=0, sticky="w", pady=(0, 2))
        row += 1

        edf_row = ttk.Frame(parent, style="Inner.TFrame")
        edf_row.grid(row=row, column=0, sticky="ew")
        edf_row.columnconfigure(0, weight=1)

        edf_entry = ttk.Entry(edf_row, textvariable=self.edf_path_var)
        edf_entry.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        ttk.Button(edf_row, text="Browse", command=self._browse_edf).grid(row=0, column=1)
        row += 1

        ttk.Label(parent, text="Holdout sample", style="Card.TLabel").grid(row=row, column=0, sticky="w", pady=(10, 2))
        row += 1

        self.sample_combo = ttk.Combobox(parent, textvariable=self.sample_var, state="readonly")
        self.sample_combo.grid(row=row, column=0, sticky="ew")
        self.sample_combo.bind("<<ComboboxSelected>>", self._on_sample_selected)
        row += 1

        ttk.Separator(parent).grid(row=row, column=0, sticky="ew", pady=(10, 10))
        row += 1

        ttk.Label(parent, text="Options", style="CardTitle.TLabel").grid(row=row, column=0, sticky="w", pady=(0, 4))
        row += 1

        ttk.Checkbutton(parent, text="Use feature cache", variable=self.use_cache_var).grid(
            row=row, column=0, sticky="w"
        )
        row += 1

        buttons = ttk.Frame(parent, style="Inner.TFrame")
        buttons.grid(row=row, column=0, sticky="ew", pady=(12, 6))
        buttons.columnconfigure(0, weight=1)

        self.analyze_button = ttk.Button(buttons, text="Analyze EDF", style="Accent.TButton", command=self._start_analysis)
        self.analyze_button.grid(row=0, column=0, sticky="ew", padx=(0, 6))
        ttk.Button(buttons, text="Clear", command=self._clear_results).grid(row=0, column=1)
        row += 1

        self.progress = ttk.Progressbar(parent, mode="indeterminate")
        self.progress.grid(row=row, column=0, sticky="ew", pady=(6, 4))
        row += 1

        ttk.Label(parent, textvariable=self.status_var, style="Muted.TLabel").grid(row=row, column=0, sticky="w")

    def _build_results(self, parent):
        row = 0
        ttk.Label(parent, text="Prediction", style="CardTitle.TLabel").grid(row=row, column=0, sticky="w")
        row += 1

        self.prediction_label = ttk.Label(parent, textvariable=self.pred_label_var, style="Result.TLabel")
        self.prediction_label.grid(row=row, column=0, sticky="w", pady=(4, 6))
        row += 1

        pred_grid = ttk.Frame(parent, style="Inner.TFrame")
        pred_grid.grid(row=row, column=0, sticky="ew")
        pred_grid.columnconfigure(0, weight=1)
        pred_grid.columnconfigure(1, weight=1)

        self._kv_row(pred_grid, 0, 0, "MDD probability", self.mdd_prob_var)
        self._kv_row(pred_grid, 0, 1, "HC probability", self.hc_prob_var)
        self._kv_row(pred_grid, 1, 0, "Decision threshold", self.threshold_var)
        self._kv_row(pred_grid, 1, 1, "Confidence", self.confidence_var)
        self._kv_row(pred_grid, 2, 0, "Margin", self.margin_var)
        self._kv_row(pred_grid, 2, 1, "Elapsed", self.elapsed_var)
        row += 1

        ttk.Separator(parent).grid(row=row, column=0, sticky="ew", pady=(10, 10))
        row += 1

        ttk.Label(parent, text="Signal Info", style="CardTitle.TLabel").grid(row=row, column=0, sticky="w")
        row += 1

        info_grid = ttk.Frame(parent, style="Inner.TFrame")
        info_grid.grid(row=row, column=0, sticky="ew")
        info_grid.columnconfigure(0, weight=1)
        info_grid.columnconfigure(1, weight=1)

        self._kv_row(info_grid, 0, 0, "File", self.file_name_var)
        self._kv_row(info_grid, 0, 1, "Sampling rate", self.sfreq_var)
        self._kv_row(info_grid, 1, 0, "Duration", self.duration_var)
        self._kv_row(info_grid, 1, 1, "Channels", self.n_channels_var)
        self._kv_row(info_grid, 2, 0, "Line freq", self.line_freq_var)
        self._kv_row(info_grid, 2, 1, "Channel list", self.channels_preview_var)
        row += 1

        ttk.Separator(parent).grid(row=row, column=0, sticky="ew", pady=(10, 10))
        row += 1

        ttk.Label(parent, text="Bandpower Summary", style="CardTitle.TLabel").grid(row=row, column=0, sticky="w")
        row += 1

        table_frame = ttk.Frame(parent, style="Inner.TFrame")
        table_frame.grid(row=row, column=0, sticky="nsew")
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)
        parent.rowconfigure(row, weight=1)

        self.feature_tree = ttk.Treeview(
            table_frame,
            columns=("band", "mean", "median", "std"),
            show="headings",
            height=8,
        )
        self.feature_tree.heading("band", text="Band")
        self.feature_tree.heading("mean", text="Mean")
        self.feature_tree.heading("median", text="Median")
        self.feature_tree.heading("std", text="Std")
        self.feature_tree.column("band", width=160, anchor="w")
        self.feature_tree.column("mean", width=120, anchor="e")
        self.feature_tree.column("median", width=120, anchor="e")
        self.feature_tree.column("std", width=120, anchor="e")

        tree_scroll = ttk.Scrollbar(table_frame, orient="vertical", command=self.feature_tree.yview)
        self.feature_tree.configure(yscrollcommand=tree_scroll.set)
        self.feature_tree.grid(row=0, column=0, sticky="nsew")
        tree_scroll.grid(row=0, column=1, sticky="ns")
        row += 1

        ttk.Separator(parent).grid(row=row, column=0, sticky="ew", pady=(10, 10))
        row += 1

        ttk.Label(parent, text="Run Log", style="CardTitle.TLabel").grid(row=row, column=0, sticky="w")
        row += 1

        log_frame = ttk.Frame(parent, style="Inner.TFrame")
        log_frame.grid(row=row, column=0, sticky="ew")
        log_frame.columnconfigure(0, weight=1)

        self.log_text = tk.Text(
            log_frame,
            height=6,
            bg=self.colors["card"],
            fg=self.colors["text"],
            relief="solid",
            borderwidth=1,
            font=("Consolas", 9),
        )
        self.log_text.grid(row=0, column=0, sticky="ew")
        self.log_text.configure(state="disabled")

    def _kv_row(self, parent, row, col, label, value_var):
        container = ttk.Frame(parent, style="Inner.TFrame")
        container.grid(row=row, column=col, sticky="ew", padx=(0, 12), pady=2)
        container.columnconfigure(0, weight=1)
        ttk.Label(container, text=label, style="Muted.TLabel").grid(row=0, column=0, sticky="w")
        ttk.Label(container, textvariable=value_var, style="Card.TLabel").grid(row=1, column=0, sticky="w")

    def _browse_model(self):
        path = filedialog.askopenfilename(
            title="Select model pickle",
            filetypes=[("Pickle files", "*.pkl"), ("All files", "*.*")],
        )
        if path:
            self.model_path_var.set(path)

    def _browse_edf(self):
        path = filedialog.askopenfilename(
            title="Select EDF file",
            filetypes=[("EDF files", "*.edf"), ("All files", "*.*")],
        )
        if path:
            self.edf_path_var.set(path)

    def _load_samples(self):
        sample_root = Path("test_samples_holdout_h3_seed42")
        sample_map = {}
        if sample_root.exists():
            for path in sorted(sample_root.rglob("*.edf")):
                rel = path.relative_to(sample_root)
                key = str(rel).replace("\\", "/")
                sample_map[key] = str(path)
        self.sample_map = sample_map
        values = list(sample_map.keys())
        if values:
            self.sample_combo.configure(values=values)
            self.sample_var.set(values[0])
            self.edf_path_var.set(sample_map[values[0]])
        else:
            self.sample_combo.configure(values=["No samples found"])
            self.sample_var.set("No samples found")

    def _on_sample_selected(self, _event):
        selection = self.sample_var.get()
        if selection in self.sample_map:
            self.edf_path_var.set(self.sample_map[selection])

    def _try_autoload_model(self):
        path = Path(self.model_path_var.get())
        if not path.exists() or path.stat().st_size == 0:
            self._log("Model file missing or empty. Load a valid .pkl to enable predictions.")
            self.model_status_var.set("Model not loaded.")
            return
        self._load_model()

    def _load_model(self):
        model_path = self.model_path_var.get().strip()
        if not model_path:
            messagebox.showwarning("Model file", "Select a model pickle first.")
            return
        try:
            artifacts = load_model_artifacts(model_path)
        except Exception as exc:
            self.model_artifacts = None
            self.model_status_var.set("Model load failed.")
            self.model_info_var.set("Check model path or regenerate the pickle.")
            self._log(f"Model load failed: {exc}")
            messagebox.showerror("Model load failed", str(exc))
            return

        self.model_artifacts = artifacts
        feature_count = len(artifacts.get("feature_cols", []))
        threshold = artifacts.get("decision_threshold", 0.5)
        metric = artifacts.get("threshold_metric", "f1")
        calibration = artifacts.get("calibration_method", "unknown")
        holdout = artifacts.get("holdout_metrics_tuned", {})

        info_lines = [
            f"Features: {feature_count}",
            f"Threshold: {format_float(threshold, 3)} ({metric})",
            f"Calibration: {calibration}",
        ]
        if holdout:
            info_lines.append(
                "Holdout tuned: "
                + ", ".join(
                    f"{k}={format_float(v, 3)}" for k, v in holdout.items() if isinstance(v, (int, float))
                )
            )

        self.model_status_var.set("Model loaded.")
        self.model_info_var.set("\n".join(info_lines))
        self._log("Model loaded successfully.")

    def _start_analysis(self):
        edf_path = self.edf_path_var.get().strip()
        if not edf_path:
            messagebox.showwarning("EDF file", "Select an EDF file first.")
            return
        if not Path(edf_path).exists():
            messagebox.showerror("EDF file", f"File not found: {edf_path}")
            return
        if self.worker and self.worker.is_alive():
            messagebox.showinfo("Analysis running", "Please wait for the current analysis to finish.")
            return

        self._set_busy(True)
        self._log(f"Starting analysis for {edf_path}")
        artifacts = self.model_artifacts
        cache_enabled = bool(self.use_cache_var.get())
        self.worker = threading.Thread(
            target=self._run_analysis,
            args=(edf_path, artifacts, cache_enabled),
            daemon=True,
        )
        self.worker.start()
        self.root.after(150, self._poll_queue)

    def _run_analysis(self, edf_path, artifacts, cache_enabled):
        try:
            start = time.perf_counter()
            metadata = load_edf_metadata(edf_path)
            features = extract_features_safe(edf_path, label=None, cache_enabled=cache_enabled)
            if features is None:
                raise RuntimeError("Feature extraction failed. See log for details.")
            prediction = None
            if artifacts is not None:
                prediction = predict_from_features(features, artifacts)
            elapsed = time.perf_counter() - start
            feature_rows = build_feature_rows(features)
            payload = {
                "metadata": metadata,
                "features": features,
                "prediction": prediction,
                "elapsed": elapsed,
                "feature_rows": feature_rows,
            }
            self.queue.put(("result", payload))
        except Exception as exc:
            self.queue.put(("error", str(exc)))

    def _poll_queue(self):
        try:
            kind, payload = self.queue.get_nowait()
        except queue.Empty:
            if self.worker and self.worker.is_alive():
                self.root.after(150, self._poll_queue)
            else:
                self._set_busy(False)
            return

        if kind == "result":
            self._update_results(payload)
        else:
            self._log(f"Analysis failed: {payload}")
            messagebox.showerror("Analysis failed", payload)
        self._set_busy(False)

    def _update_results(self, payload):
        metadata = payload["metadata"]
        prediction = payload["prediction"]
        feature_rows = payload["feature_rows"]
        elapsed = payload["elapsed"]

        file_path = self.edf_path_var.get().strip()
        self.file_path_var.set(file_path if file_path else "-")
        self.file_name_var.set(Path(file_path).name if file_path else "-")
        self.duration_var.set(f"{metadata['duration_sec']:.1f} s")
        self.sfreq_var.set(f"{metadata['sfreq']:.2f} Hz")
        self.n_channels_var.set(str(metadata["n_channels"]))
        line_freq = metadata.get("line_freq")
        self.line_freq_var.set(f"{line_freq} Hz" if line_freq else "-")
        self.channels_preview_var.set(summarize_channels(metadata.get("ch_names", [])))

        self.elapsed_var.set(f"{elapsed:.2f} s")

        if prediction is None:
            self.pred_label_var.set("Model not loaded")
            self.prediction_label.configure(style="Result.TLabel")
            self.mdd_prob_var.set("-")
            self.hc_prob_var.set("-")
            self.threshold_var.set("-")
            self.confidence_var.set("-")
            self.margin_var.set("-")
            self._log("Prediction skipped: model not loaded.")
        else:
            label = prediction["label"]
            self.pred_label_var.set(label)
            if label.upper() == "MDD":
                self.prediction_label.configure(style="Warn.TLabel")
            elif label.upper() == "HC":
                self.prediction_label.configure(style="Good.TLabel")
            else:
                self.prediction_label.configure(style="Result.TLabel")

            self.mdd_prob_var.set(format_percent(prediction["mdd_prob"], 1))
            self.hc_prob_var.set(format_percent(prediction["hc_prob"], 1))
            self.threshold_var.set(format_float(prediction["threshold"], 3))
            self.confidence_var.set(format_percent(prediction["confidence"], 1))
            self.margin_var.set(format_float(prediction["margin"], 3))

        for item in self.feature_tree.get_children():
            self.feature_tree.delete(item)
        for row in feature_rows:
            self.feature_tree.insert("", "end", values=row)

        self._log("Analysis completed.")

    def _clear_results(self):
        self.pred_label_var.set("No file loaded")
        self.prediction_label.configure(style="Result.TLabel")
        self.mdd_prob_var.set("-")
        self.hc_prob_var.set("-")
        self.threshold_var.set("-")
        self.confidence_var.set("-")
        self.margin_var.set("-")
        self.elapsed_var.set("-")

        self.file_name_var.set("-")
        self.file_path_var.set("-")
        self.duration_var.set("-")
        self.sfreq_var.set("-")
        self.n_channels_var.set("-")
        self.line_freq_var.set("-")
        self.channels_preview_var.set("-")

        for item in self.feature_tree.get_children():
            self.feature_tree.delete(item)
        self._log("Cleared results.")

    def _set_busy(self, busy):
        if busy:
            self.analyze_button.configure(state="disabled")
            self.progress.start(10)
            self.status_var.set("Running analysis...")
        else:
            self.analyze_button.configure(state="normal")
            self.progress.stop()
            self.status_var.set("Ready.")

    def _log(self, message):
        timestamp = time.strftime("%H:%M:%S")
        line = f"[{timestamp}] {message}\n"
        self.log_text.configure(state="normal")
        self.log_text.insert("end", line)
        self.log_text.see("end")
        self.log_text.configure(state="disabled")


def main():
    root = tk.Tk()
    app = EEGApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
