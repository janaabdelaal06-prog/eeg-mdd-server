# EEG-RMT MDD Screening Server

Flask-based ML inference server for EEG Major Depressive Disorder screening using Random Matrix Theory denoising.

## Features
- REST API for EEG (.edf) file analysis
- Random Forest classification
- RMT-based noise reduction
- Frequency band analysis (Delta, Theta, Alpha, Beta, Gamma)
- Feature caching for performance

## API Endpoints

### Health Check
GET /health

### Prediction
POST /predict
Content-Type: multipart/form-data
file: [EDF file]

## Deployment

### Render.com
1. Push this repository to GitHub
2. Connect to Render.com
3. Deploy as Web Service
4. Add mdd_classifier_model.pkl via Render Dashboard

### Local Development
pip install -r requirements.txt
python server.py

Server runs on http://localhost:8000

## Tech Stack
- Flask 3.0
- MNE-Python 1.6 (EEG processing)
- scikit-learn 1.3 (ML models)
- XGBoost 2.0
- NumPy, Pandas, SciPy