# 💳 AI Credit Card Fraud Detection Using Hybrid Ensemble Model

An enterprise-grade, real-time financial fraud detection engine based on a **hybrid multi-learner stacking ensemble** (1D-CNN + Bi-LSTM + Transformer Encoder + XGBoost Meta-Learner).

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    A[Raw Transaction: V1-V28, Time, Amount] --> B[StandardScaler Preprocessing]
    B --> C1[1D-CNN: Spatial Convolutions]
    B --> C2[Bi-LSTM: Temporal Recurrence]
    B --> C3[Transformer: Multi-Head Self-Attention]
    B --> C4[XGBoost Base: Gradient Boosted Trees]
    
    C1 -->|P_cnn| D[Probability Stacking Vector]
    C2 -->|P_lstm| D
    C3 -->|P_tr| D
    C4 -->|P_xgb| D
    
    D --> E[XGBoost Meta-Learner]
    E --> F[Ensemble Fraud Probability]
    F --> G{Threshold Evaluation}
    G -->|P >= 0.50| H[🚨 Quarantine & Step-Up 2FA]
    G -->|P < 0.50| I[✅ Instant Authorization]
```

---

## 📂 Project Organization

```text
├── src/
│   ├── models/
│   │   ├── custom_layers.py   # PositionEmbedding (Keras serializable)
│   │   ├── features.py        # Shared feature engineering & input validation
│   │   ├── inference.py       # Artifact loading, Platt calibration, predict, risk tiers
│   │   └── explainer.py       # Two-level SHAP TreeExplainers (Meta + Base features)
│   └── ui/
│       ├── styles.py          # Adaptive Cyber-Black & Crisp-Light design system
│       ├── charts.py          # Altair metric & comparison chart generators
│       └── components.py      # KPI cards, verdict banners, SHAP visualizers
├── results/
│   ├── models/                # Trained model weights, scalers & Platt calibrators
│   ├── curves.png             # ROC and Precision-Recall evaluation curves
│   └── results.csv            # Holdout test set benchmark metrics
├── tests/
│   ├── test_custom_layers.py      # Tests for custom Keras layers & feature engineering
│   ├── test_inference.py          # Tests for model loading, calibration, risk tiers
│   ├── test_training_pipeline.py  # Tests for splitting, Bi-LSTM, calibration, evaluate
│   └── test_api.py                # FastAPI integration, validation & auth tests
├── docs/                      # Project reference documentation
├── app.py                     # Streamlit executive dashboard entry point
├── api.py                     # High-throughput FastAPI microservice (supports X-API-Key)
├── fraud_detection.py         # Model training, calibration & evaluation pipeline
├── requirements.txt           # Version-bounded Python dependencies
├── requirements-lock.txt      # Exact locked package versions (pip freeze)
├── Dockerfile                 # Multi-target container build
└── docker-compose.yml         # Container orchestration (Web + API)
```

---

## 🚀 Quickstart Guide

### 1. Launch the Streamlit Dashboard
```powershell
.\venv\Scripts\streamlit.exe run app.py
```
Open **[http://localhost:8501](http://localhost:8501)** in your browser.

### 2. Launch the Production FastAPI Service
```powershell
.\venv\Scripts\uvicorn.exe api:app --reload --port 8000
```
* **Interactive Swagger UI:** [http://localhost:8000/docs](http://localhost:8000/docs)
* **Health Check:** [http://localhost:8000/health](http://localhost:8000/health)

#### Example API Request (cURL):
```bash
curl -X POST "http://localhost:8000/predict?threshold=0.50&explain=true" \
     -H "Content-Type: application/json" \
     -d '{"Time": 406.0, "Amount": 149.50, "features": {"V1": -2.31, "V14": -4.28}}'
```

---

## 🧪 Running Automated Tests
```powershell
.\venv\Scripts\pytest.exe -v
```

---

## 🐳 Docker Deployment
Run both the Dashboard and the REST API using Docker Compose:
```bash
docker-compose up --build
```
* Dashboard: `http://localhost:8501`
* REST API: `http://localhost:8000`

---

## 🔬 Model Training & Benchmarking
To retrain the models with optional temporal splitting and feature engineering:
```bash
# Standard training
python fraud_detection.py --data creditcard.csv --epochs 15

# Chronological time-series split (prevents temporal data leakage)
python fraud_detection.py --data creditcard.csv --split-mode time --engineer
```
