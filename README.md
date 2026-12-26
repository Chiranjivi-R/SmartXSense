# SmartXSense

**Explainable Hybrid Demand Forecasting and Dataset Intelligence Platform for Retail and Electricity Systems.**

SmartXSense is a full-stack forecasting and analytics system built for rigorous, leakage-safe time-series demand modeling. It bridges advanced tabular and sequential machine learning with practical deployment engineering: universal schema auto-discovery, multi-tier geographic filtering, automated validation-driven model comparison, sub-second cached forecast retrieval, and interpretable AI (SHAP & LIME).

Metrics and visual analytics reflect genuine chronological held-out test evaluations—not hardcoded or synthetic presentation mockups.

---

## 1. Key Capabilities

- **Universal Dataset Intelligence & Profiling**:
  - Automatically identifies timestamps, targets, numeric features, categorical dimensions, and geographic hierarchies (`POST /api/v1/datasets/<id>/profile`).
  - Performs missing value imputation auditing, duplicate row counting, and comprehensive target statistics (mean, std, min, max, nunique).
  - Assesses time-series suitability and produces domain compatibility ratings (*Fully Suitable*, *Suitable with Warnings*, or *Unsuitable*).
- **Multi-Format Temporal Normalization**:
  - Seamlessly handles standard ISO datetime formats and power-grid formats with separate `Year` and `Date` columns (e.g., POSOCO/CEA reports like `Year: 2025`, `Date: 01-Jan 12am`).
  - Automatically handles transaction-level timestamp clustering via frequency aggregation.
- **Sub-Second Latest Forecast Retrieval & Caching**:
  - Instantly loads existing forecast runs upon dataset selection, bypassing redundant retraining and SHAP computations (`GET /api/v1/forecasting/latest`).
  - Multi-dimensional cache key differentiation (domain, dataset fingerprint, model, configuration, prediction horizon, location filter, and authenticated user ID).
  - Security-hardened (SEC-01, SEC-02, SEC-03): Private dataset forecast caches strictly enforce JWT authentication and dataset ownership; public/demo pointers remain isolated.
- **Dynamic Hierarchical Geographic Filtering**:
  - Multi-level cascading drilldowns (*Country* → *State* → *District* → *Region* → *City* → *Location*) for multi-site retail store networks.
  - Wide-format multiseries geographic demand decomposition for regional power grids.
  - Generates dynamic chronological splits and dataset fingerprints on-the-fly per geographic slice without cross-location leakage.
- **Feature Artifact Reuse (Phase 7a)**:
  - Intelligently detects and reuses existing verified parquet feature splits for matching dataset content hashes and target variables, avoiding redundant feature engineering overhead.
- **Diverse Model Family & Auto Select**:
  - Ranks candidate models strictly on chronological **validation** metrics (RMSE/MAE/MAPE) to prevent test-set overfitting.
  - Automatically deploys the top-performing model for held-out test evaluation.
- **Explainable AI (XAI)**:
  - Global feature importance and local instance attributions via TreeSHAP and LIME for tree-based models (Random Forest, XGBoost).
- **Future Forecasting**:
  - Pure forward horizon projections (`POST /api/v1/forecasting/future`) with exogenous last-observation-carried-forward (LOCF) alignment.
- **Export & Reporting**:
  - In-browser CSV and JSON export of forecasts and evaluations, with server-side analytical PDF summaries.

---

## 2. Architecture

```
User Upload / Demo Parquet Dataset
               │
               ▼
┌────────────────────────────────────────────────────────┐
│             Dataset Intelligence Pipeline              │
│  - Schema & Role Discovery (Time, Target, Exogenous)  │
│  - Year + Date Normalization (_combine_electricity)    │
│  - Quality Audit (Imputation, Duplicates, Uniqueness) │
│  - Forecasting Suitability & Domain Fit Scoring       │
└────────────────────────────────────────────────────────┘
               │
               ▼
┌────────────────────────────────────────────────────────┐
│            Feature Engineering & Slicing               │
│  - Dynamic Geographic Hierarchy & Location Filtering   │
│  - Temporal, Lag & Rolling Window Transformations      │
│  - Strict Chronological Split (Train 70% / Val 15% / Test 15%) │
│  - Preprocessed Feature Artifact Store & Hash Reuse    │
└────────────────────────────────────────────────────────┘
               │
               ▼
┌────────────────────────────────────────────────────────┐
│             Model Exploration & Auto Select            │
│  - Candidate Evaluation on Validation Split Only       │
│  - Naive, Seasonal Naive, Linear Baseline              │
│  - ARIMA, SARIMA, Random Forest, XGBoost, Trend-XGBoost│
│  - PyTorch LSTM, CNN-LSTM, Hybrid Forecaster           │
└────────────────────────────────────────────────────────┘
               │
               ▼
┌────────────────────────────────────────────────────────┐
│            Evaluation & Explainability                 │
│  - Unseen Test-Split Scoring (RMSE, MAE, MAPE, R²)     │
│  - SHAP Summary & Force Plots / LIME Explanations      │
│  - Future Forecast Horizon Projections                 │
│  - Atomic Disk Caching & History Log Recording         │
└────────────────────────────────────────────────────────┘
               │
               ▼
Flask REST APIs ──► React 18 / Recharts Interactive Dashboard
```

Detailed architectural blueprints are documented in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## 3. Technology Stack

| Layer | Technologies |
|---|---|
| **Frontend** | React 18, Vite 5, Recharts, Lucide Icons |
| **Backend API** | Python 3.10+, Flask, Flask-JWT-Extended, Flask-CORS, SQLAlchemy, ReportLab |
| **Machine Learning** | scikit-learn, XGBoost, statsmodels, PyTorch (LSTM / CNN-LSTM), SHAP, LIME |
| **Data Processing** | pandas, NumPy, PyArrow (Parquet engine), openpyxl |
| **Storage & Caching** | SQLite (auth & dataset metadata), Parquet feature stores, Atomic JSON forecast cache |

---

## 4. Supported Model Family

| Model Identifier | Category | Domain Support | Validation Auto Select | Future Forecast | Explainability |
|---|---|---|:---:|:---:|:---:|
| `naive` | Baseline | Retail, Electricity | Yes | No | No |
| `seasonal_naive` | Baseline | Retail, Electricity | Yes | No | No |
| `baseline` | Linear | Retail, Electricity | Yes | No | No |
| `arima` | Statistical | Retail, Electricity | Yes | Electricity | No |
| `sarima` | Statistical | Retail, Electricity | Yes | Electricity | No |
| `random_forest` | Tree Ensemble | Retail, Electricity | Yes | Yes (LOCF) | SHAP + LIME |
| `xgboost` | Gradient Boosted | Retail, Electricity | Yes | Yes (LOCF) | SHAP + LIME |
| `trend_xgboost` | Hybrid Statistical/Tree | Electricity | Yes | Yes | SHAP + LIME |
| `lstm` | Recurrent Neural Net | Retail, Electricity | Yes | Planned | No |
| `cnn_lstm` | Deep Spatiotemporal | Retail, Electricity | Yes | Planned | No |
| `hybrid` | Dynamic Ensemble | Retail, Electricity | Yes | Yes (Tree-based) | Tree Components |

For complete capability breakdowns, see [docs/MODEL_CAPABILITY_MATRIX.md](docs/MODEL_CAPABILITY_MATRIX.md).

---

## 5. Repository Structure

```
smartxsense/
├── backend/                         # Flask Backend Application
│   ├── app/
│   │   ├── api/                     # Blueprint routes (auth, datasets, forecasting, explainability)
│   │   ├── models/                  # SQLAlchemy ORM models (User, Dataset, Validation)
│   │   ├── services/                # Business logic (dataset_service, ml_service, auth_service)
│   │   └── config.py                # Environment configurations
│   ├── requirements.txt             # Backend dependencies
│   └── run.py                       # Server entry point
├── frontend/                        # React / Vite Frontend Application
│   ├── src/
│   │   ├── components/              # Dashboard, Navbar, Charts, Geographic Selectors
│   │   ├── services/                # API client adapters (mlApi.js, auth.js)
│   │   └── utils/                   # Presentation helpers, export logic, error formatters, and *.test.js suites
│   ├── package.json                 # Node dependencies and scripts
│   └── vite.config.js               # Vite bundler configuration
├── ml_engine/                       # Core Machine Learning & Data Processing Engine
│   ├── data/features/               # Chronological Parquet feature splits (gitignored)
│   ├── evaluation/                  # RMSE, MAE, MAPE, R² metrics
│   ├── features/                    # Retail and electricity feature engineering transforms
│   ├── history/                     # File-based forecast run history
│   ├── models/                      # Model implementations, persistence, applicability, cache
│   └── preprocessing/               # Cleaner, schema, dynamic prep, intelligence discovery
├── tests/                           # Automated Test Suites
│   ├── backend/integration/         # API integration, security, caching, and upload tests
│   └── ml_engine/                   # ML unit tests, feature transforms, dynamic prep tests
├── scripts/                         # Automation & Startup Scripts
│   └── start_demo.ps1               # One-click demo launch for Windows PowerShell
├── storage/                         # Uploaded datasets and generated reports (gitignored)
├── docs/                            # In-depth architectural & API specifications
└── README.md
```

---

## 6. Installation & Setup

### Prerequisites
- **Python**: 3.10, 3.11, or 3.12 (Python 3.14 compatible)
- **Node.js**: v18+ and **npm**
- **Git**

### 1. Backend Setup

```bash
cd backend
python -m venv .venv

# Activate virtual environment:
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install --upgrade pip
pip install -r requirements.txt
```

Create a `backend/.env` file (or copy from `.env.example`):
```env
FLASK_ENV=development
SECRET_KEY=smartxsense_super_secret_development_key_2026
JWT_SECRET_KEY=smartxsense_jwt_secret_development_key_at_least_32_bytes_long
DATABASE_URL=sqlite:///smartxsense.db
UPLOAD_FOLDER=../storage/uploads
PROCESSED_DATA_FOLDER=../ml_engine/data/processed
FEATURES_DATA_FOLDER=../ml_engine/data/features
ML_ARTIFACTS_ROOT=../ml_engine/artifacts
```

### 2. Frontend Setup

```bash
cd ../frontend
npm install
```

*(Optional)* Create `frontend/.env`:
```env
VITE_API_BASE_URL=http://localhost:5000
```

---

## 7. Running the Application

### Option A: One-Click PowerShell Startup (Windows)

From the project root:
```powershell
powershell -ExecutionPolicy Bypass -File scripts/start_demo.ps1
```
This automatically launches the Flask API on `http://localhost:5000` and the Vite React development server on `http://localhost:5173` in separate windows.

### Option B: Manual Startup

**Terminal 1 — Backend:**
```bash
cd backend
.venv\Scripts\activate
python run.py
```
Backend health check: `http://localhost:5000/api/v1/health`

**Terminal 2 — Frontend:**
```bash
cd frontend
npm run dev
```
Open your browser at `http://localhost:5173`.

---

## 8. Core Workflows

### Workflow 1: Dataset Upload & Intelligence Profiling
1. Log in or register via the navigation bar.
2. Navigate to **Upload Dataset**, select a `.csv`, `.xlsx`, or `.parquet` file, and assign the target domain (`retail` or `electricity`).
3. The dataset is ingested, SHA-256 hashed, verified, and preprocessed.
4. When selecting the dataset on the dashboard, `POST /api/v1/datasets/<id>/profile` automatically displays:
   - Unique chronological timestamps.
   - Exact duplicate records removed.
   - Missing values imputed.
   - Comprehensive target variable statistics.
   - Forecast suitability status and domain confidence percentage.

### Workflow 2: Forecasting & Model Comparison
1. Choose the target domain (**Retail** or **Electricity**) and active dataset.
2. *(Optional)* Select a geographic scope (e.g., specific country, state, district, or city).
3. Choose a single model or click **Compare Models**:
   - The engine assesses model applicability against usable training observations.
   - Evaluates all eligible candidate models on the chronological **validation split**.
   - Identifies the winning model configuration based on lowest validation RMSE.
4. Click **Run Forecast** to fit the chosen model and evaluate actual vs. predicted performance on the held-out **test split**.

### Workflow 3: Instant Forecast Retrieval (Sub-Second Cache Hit)
- If a dataset, geographic slice, and model configuration were previously computed, re-selecting that dataset instantly surfaces the cached forecast and SHAP values without re-running long ML training loops.
- Caching is strictly isolated per user; unauthorized users cannot inspect private dataset forecast caches.

### Workflow 4: Explainability & Audit Reports
- For Random Forest and XGBoost, navigate to the **Model Interpretability** panel.
- Inspect global feature rankings and local instance SHAP force attributions.
- Click **Export Report** to download an analytical PDF summary or export raw chart coordinates via client-side CSV/JSON.

---

## 9. Automated Testing & Verification

The repository contains an exhaustive test suite covering machine learning transformations, dynamic preprocessing, geographic slicing, security access controls, and cache validity.

### Run All Backend & ML Engine Tests
```bash
# ML Engine unit and dynamic preprocessing tests:
python -m pytest tests/ml_engine -v

# Backend integration, auth, and caching tests:
python -m pytest tests/backend -v

# Run targeted electricity dynamic preprocessing and intelligence suite:
python -m pytest tests/ml_engine/test_electricity_dynamic_preprocessing.py -v

# Run latest forecast retrieval and security isolation suite:
python -m pytest tests/backend/integration/test_latest_forecast_retrieval.py -v
```

### Run Frontend Utility Tests
```bash
cd frontend

# Test applicability presentation & observation calculations:
node --test src/utils/applicabilityPresentation.test.js

# Test latest forecast retrieval workflow & cache hit logic:
npm run test:latest

# Test client-side CSV/JSON export transformations:
npm run test:export
```

---

## 10. Security & Data Integrity

- **SEC-01 (Ownership Enforcement)**: All private uploaded dataset records and their cached forecast outputs are strictly accessible only by their authenticated owner.
- **SEC-02 (User ID Context Propagation)**: Authenticated user tokens are validated across every ML service boundary, preventing cross-user cache access.
- **SEC-03 (Pointer Isolation)**: Private datasets cannot fall back to public cache pointers. Public demo datasets (`demo_retail`, `demo_electricity`) remain securely accessible to unauthenticated demo sessions.
- **Data Leakage Prevention**: Feature scaling, rolling statistics, and lag transformations are fit strictly on training splits and chronologically mapped forward to validation and test horizons. No target values from the future contaminate historical splits.
- **Client Error Sanitization**: Internal engine traces and database exceptions are sanitized into actionable user-facing messages.

---

## 11. Known Architectural Notes

- **Static Guides**: Dashboard notifications and tips provide static operational assistance rather than dynamic web socket notifications.
- **Sequential Model Horizons**: Future forecasting is optimized for tree-based models (RF, XGBoost) and statistical models (ARIMA); recurrent sequence architectures (LSTM, CNN-LSTM) currently support held-out test evaluations.
- **Database Scope**: Relational tables manage User authentication, Dataset records, and Preprocessing run history. Forecast run records and model artifacts are stored via high-performance Parquet split directories and atomic JSON indices ([docs/DATABASE_STATUS.md](docs/DATABASE_STATUS.md)).

---

## 12. Documentation Index

- [Architecture & Data Flow](docs/ARCHITECTURE.md)
- [Machine Learning API Contract](docs/ML_API_CONTRACT.md)
- [Database Schema & Usage Status](docs/DATABASE_STATUS.md)
- [Model Capability Matrix](docs/MODEL_CAPABILITY_MATRIX.md)
- [Demonstration Runbook](docs/DEMO_RUNBOOK.md)

---

*SmartXSense — Academic Full-Stack Demand Forecasting & Dataset Intelligence Platform*
