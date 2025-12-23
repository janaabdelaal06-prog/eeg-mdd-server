import hashlib
import os
import pickle
import tempfile
import time
from pathlib import Path

import mne
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request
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

CACHE_ENABLED = os.environ.get("CACHE_ENABLED", "1").lower() not in ("0", "false", "no")
CACHE_DIR = Path(os.environ.get("FEATURE_CACHE_DIR", "feature_cache"))
CACHE_VERSION = "v3"

MODEL_PATH = Path(os.environ.get("MODEL_PATH", "mdd_classifier_model.pkl"))


def _safe_nperseg(nperseg, n_samples):
    return max(16, min(nperseg, n_samples))


def _cache_signature():
    return repr({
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
    })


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
        "FP1", "FP2", "F3", "F4", "F7", "F8", "FZ",
        "C3", "C4", "CZ", "P3", "P4", "PZ",
        "O1", "O2", "T3", "T4", "T5", "T6",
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


def extract_features(file_path, label):
    cache_path = None
    if CACHE_ENABLED:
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

    if CACHE_ENABLED and cache_path is not None:
        to_cache = dict(features)
        to_cache["label"] = None
        with open(cache_path, "wb") as f:
            pickle.dump(to_cache, f)

    return features


def prepare_features(feature_dict, feature_cols):
    df_new = pd.DataFrame([feature_dict])
    return df_new.reindex(columns=feature_cols, fill_value=0)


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
import __main__ as _main

_main.RMTDenoiser = RMTDenoiser

_ARTIFACTS = None
_ARTIFACTS_ERROR = None


def _load_artifacts():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model file not found: {MODEL_PATH.resolve()}")
    if MODEL_PATH.stat().st_size == 0:
        raise ValueError(f"Model file is empty: {MODEL_PATH.resolve()}")

    with open(MODEL_PATH, "rb") as f:
        artifacts = pickle.load(f)

    for key in ("model", "feature_cols"):
        if key not in artifacts:
            raise KeyError(f"Missing '{key}' in model artifacts")

    return artifacts


def get_artifacts():
    global _ARTIFACTS, _ARTIFACTS_ERROR
    if _ARTIFACTS is None and _ARTIFACTS_ERROR is None:
        try:
            _ARTIFACTS = _load_artifacts()
        except Exception as exc:
            _ARTIFACTS_ERROR = exc
    if _ARTIFACTS_ERROR is not None:
        raise _ARTIFACTS_ERROR
    return _ARTIFACTS


def _truthy(value):
    return str(value).strip().lower() in ("1", "true", "yes", "y", "on")


def _clean_number(value):
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if np.isnan(num) or np.isinf(num):
        return None
    return num


def _serialize_mapping(mapping):
    if not isinstance(mapping, dict):
        return mapping
    cleaned = {}
    for key, value in mapping.items():
        if isinstance(value, dict):
            cleaned[key] = _serialize_mapping(value)
        elif isinstance(value, (int, float, np.floating, np.integer)):
            cleaned[key] = _clean_number(value)
        else:
            cleaned[key] = value
    return cleaned


def _serialize_features(features):
    payload = {}
    for key, value in features.items():
        if key in ("file_path",):
            continue
        if isinstance(value, (int, float, np.floating, np.integer)):
            payload[key] = _clean_number(value)
        else:
            payload[key] = value
    return payload


def _extract_band_summary(features):
    summary = {}

    total = {}
    for stat in ("mean", "median", "std"):
        key = f"summary_total_{stat}"
        if key in features:
            total[stat] = _clean_number(features[key])
    if total:
        summary["total"] = total

    for band_name in BANDS:
        band_stats = {}
        for stat in ("mean", "median", "std"):
            key = f"summary_{band_name}_{stat}"
            if key in features:
                band_stats[stat] = _clean_number(features[key])

        rel_stats = {}
        for stat in ("mean", "median", "std"):
            key = f"summary_{band_name}_rel_{stat}"
            if key in features:
                rel_stats[f"rel_{stat}"] = _clean_number(features[key])

        if rel_stats:
            band_stats.update(rel_stats)

        if band_stats:
            summary[band_name] = band_stats

    return summary


def predict_edf(file_path):
    artifacts = get_artifacts()
    model = artifacts["model"]
    feature_cols = artifacts["feature_cols"]
    threshold = float(artifacts.get("decision_threshold", 0.5))
    label_map = artifacts.get("label_map", {0: "HC", 1: "MDD"})

    feats = extract_features(file_path, label=None)
    X_new = prepare_features(feats, feature_cols)
    prob = model.predict_proba(X_new)[0]
    pred = 1 if prob[1] >= threshold else 0
    label = label_map.get(pred, str(pred))
    confidence = prob[1] if pred == 1 else prob[0]

    return {
        "label": label,
        "confidence": _clean_number(confidence),
        "probabilities": {
            label_map.get(0, "HC"): _clean_number(prob[0]),
            label_map.get(1, "MDD"): _clean_number(prob[1]),
        },
        "threshold": threshold,
        "feature_count": len(feature_cols),
        "features": feats,
    }


app = Flask(__name__)


def _error(message, status=400, details=None):
    payload = {"error": message}
    if details:
        payload["details"] = details
    return jsonify(payload), status


@app.get("/")
def root():
    return jsonify({
        "service": "mdd-edf-inference",
        "endpoints": ["/health", "/predict"],
    })


@app.get("/health")
def health():
    try:
        artifacts = get_artifacts()
        return jsonify({
            "status": "ok",
            "model_loaded": True,
            "model_path": str(MODEL_PATH),
            "feature_count": len(artifacts.get("feature_cols", [])),
        })
    except Exception as exc:
        return jsonify({
            "status": "error",
            "model_loaded": False,
            "model_path": str(MODEL_PATH),
            "error": str(exc),
        }), 500


@app.post("/predict")
def predict():
    start = time.time()
    include_features = _truthy(request.args.get("include_features", "0"))

    temp_path = None
    source_name = None
    source_type = None
    try:
        if request.files:
            upload = request.files.get("file")
            if upload is None or upload.filename == "":
                return _error("missing_file", 400, "Upload an EDF file with form field 'file'.")
            suffix = Path(upload.filename).suffix or ".edf"
            fd, temp_path = tempfile.mkstemp(suffix=suffix)
            os.close(fd)
            upload.save(temp_path)
            file_path = temp_path
            source_name = upload.filename
            source_type = "upload"
        elif request.is_json:
            data = request.get_json(silent=True) or {}
            file_path = data.get("path")
            if not file_path:
                return _error("missing_path", 400, "Provide JSON body with 'path'.")
            source_name = os.path.basename(file_path)
            source_type = "path"
        else:
            return _error(
                "invalid_request",
                400,
                "Send multipart/form-data with 'file' or JSON with 'path'.",
            )

        path_obj = Path(file_path)
        if not path_obj.exists():
            return _error("file_not_found", 400, f"No such file: {path_obj}")
        if path_obj.suffix.lower() != ".edf":
            return _error("invalid_file_type", 400, "File must have .edf extension.")

        result = predict_edf(str(path_obj))
    except Exception as exc:
        return _error("prediction_failed", 500, str(exc))
    finally:
        if temp_path and Path(temp_path).exists():
            try:
                Path(temp_path).unlink()
            except Exception:
                pass

    artifacts = get_artifacts()
    payload = {
        "label": result["label"],
        "confidence": result["confidence"],
        "probabilities": result["probabilities"],
        "threshold": result["threshold"],
        "feature_count": result["feature_count"],
        "file": source_name or os.path.basename(str(path_obj)),
        "elapsed_sec": round(time.time() - start, 4),
        "band_summary": _extract_band_summary(result["features"]),
        "request": {
            "source_type": source_type,
            "include_features": include_features,
        },
        "model_info": {
            "model_path": str(MODEL_PATH),
            "model_type": type(artifacts["model"]).__name__,
            "calibration_method": artifacts.get("calibration_method"),
            "threshold_metric": artifacts.get("threshold_metric"),
            "best_params": _serialize_mapping(artifacts.get("best_params") or {}),
            "cv_auc": _clean_number(artifacts.get("cv_auc")),
        },
    }

    if include_features:
        payload["features"] = _serialize_features(result["features"])

    return jsonify(payload)


if __name__ == "__main__":
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8000"))
    debug = _truthy(os.environ.get("DEBUG", "0"))
    app.run(host=host, port=port, debug=debug)
