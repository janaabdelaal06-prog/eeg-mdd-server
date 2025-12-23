# MDD EDF Inference (Flask API + Desktop App)

This project loads `mdd_classifier_model.pkl`, extracts EEG bandpower features from EDF files (matching `Phase4.ipynb`), and returns MDD vs HC predictions.

## Files
- `server.py` : Flask API for predictions.
- `app.py` : Desktop GUI for local analysis.
- `Phase4.ipynb` : Training + model export (creates `mdd_classifier_model.pkl`).
- `test_samples_holdout_h3_seed42/` : Sample EDF files for quick testing.

## Prereqs
- Python 3.9+
- Install dependencies:
```powershell
pip install -r requirements.txt
```

## Model Artifact
The server expects a non-empty `mdd_classifier_model.pkl` with keys:
- `model`
- `feature_cols`
- `decision_threshold` (optional)
- `label_map` (optional)
- `best_params` (optional)
- `calibration_method` (optional)

If the pickle is missing or empty, run the export cell in `Phase4.ipynb`.

## Run the Server
```powershell
python server.py
```

Optional environment variables:
- `MODEL_PATH` (default: `mdd_classifier_model.pkl`)
- `HOST` (default: `0.0.0.0`)
- `PORT` (default: `8000`)
- `DEBUG` (default: `0`)
- `CACHE_ENABLED` (default: `1`)
- `FEATURE_CACHE_DIR` (default: `feature_cache`)

## API Endpoints
`GET /`
- Basic service info.

`GET /health`
- Returns `model_loaded`, `model_path`, and `feature_count`.

`POST /predict`
- Multipart upload with form field `file`
- OR JSON body with `{"path": "path/to/file.edf"}`
- Query param: `include_features=1` to include full feature dict.

### Response (summary)
`/predict` returns:
- `label`, `confidence`, `probabilities`
- `threshold`, `feature_count`, `elapsed_sec`, `file`
- `band_summary` (theta/alpha/beta/etc stats + relative stats)
- `request` metadata
- `model_info` (model params + calibration)
- `features` only if `include_features=1`

Example snippet:
```json
{
  "label": "HC",
  "confidence": 0.83,
  "probabilities": {"HC": 0.83, "MDD": 0.17},
  "band_summary": {
    "theta": {"mean": 0.45, "median": 0.44, "std": 0.03, "rel_mean": 0.12},
    "alpha": {"mean": 0.62, "median": 0.60, "std": 0.05, "rel_mean": 0.21},
    "beta": {"mean": 0.38, "median": 0.37, "std": 0.04, "rel_mean": 0.14}
  }
}
```

## Quick Test Commands (Holdout Files)
Health check:
```powershell
curl.exe http://localhost:8000/health
```

Predict on an HC sample:
```powershell
curl.exe -X POST http://localhost:8000/predict `
  -F "file=@test_samples_holdout_h3_seed42\\healthy\\HC_S1__H S1 EO.edf"
```

Predict on an MDD sample:
```powershell
curl.exe -X POST http://localhost:8000/predict `
  -F "file=@test_samples_holdout_h3_seed42\\MDD\\MDD_S23__MDD S23 EO.edf"
```

Predict from a local path:
```powershell
curl.exe -X POST http://localhost:8000/predict `
  -H "Content-Type: application/json" `
  -d "{\"path\": \"test_samples_holdout_h3_seed42\\\\healthy\\\\HC_S1__H S1 EO.edf\"}"
```

Include full features:
```powershell
curl.exe -X POST "http://localhost:8000/predict?include_features=1" `
  -F "file=@test_samples_holdout_h3_seed42\\MDD\\MDD_S23__MDD S23 EO.edf"
```

## Caching Notes
- Feature caching uses file path, size, and modified time.
- Cache hits apply best when using JSON `path` requests.
- Uploading the same EDF repeatedly will recompute features because the temp file path changes.

## Desktop App (Optional)
```powershell
python app.py
```
Load the model, pick a holdout EDF, and click "Analyze EDF".

## Troubleshooting
- `Model file is empty`: rerun the model export cell in `Phase4.ipynb`.
- `file_not_found`: use an absolute path or ensure the working directory is the project root.
- `invalid_file_type`: only `.edf` is accepted.
- Identical results for the same EDF are expected (deterministic pipeline).

## Notes
- Feature extraction and preprocessing are copied from `Phase4.ipynb`.
- Predictions are deterministic; caching can speed up repeated runs.
