# Fityntra Backend

> AI/ML-driven Fitness & Nutrition Platform — FastAPI + SQLite + Random Forest + XGBoost

---

## Prerequisites

Make sure you have the following installed:
- **Python 3.10+** → [python.org/downloads](https://python.org/downloads)
- **pip** (comes with Python)
- **Anaconda** (optional but recommended — already installed on your system)

---

## How to Run the Backend (Step-by-Step)

### Step 1 — Open a terminal

Open **Anaconda Prompt** (or PowerShell/Command Prompt) and navigate to the project folder:

```bash
cd "C:\Users\sejal\OneDrive\Desktop\major project Backend"
```

---

### Step 2 — Install dependencies

Run this **once** to install all required packages:

```bash
pip install -r requirements.txt
```

Expected packages installed:
- `fastapi`, `uvicorn` — API server
- `sqlalchemy`, `pydantic-settings` — database & config
- `scikit-learn`, `xgboost`, `joblib` — ML models
- `pandas`, `numpy` — data processing
- `loguru` — structured logging

---

### Step 3 — Start the server

```bash
uvicorn app.main:app --reload
```

You should see:

```
INFO:     Started server process [...]
INFO:     Application startup complete.
INFO:     Uvicorn running on http://127.0.0.1:8000
```

> The `--reload` flag auto-restarts the server when you edit code. Remove it for production.

---

### Step 4 — Open the API in your browser

| URL | What it does |
|-----|-------------|
| http://127.0.0.1:8000/docs | **Swagger UI** — test all endpoints interactively |
| http://127.0.0.1:8000/redoc | **ReDoc** — clean API documentation |
| http://127.0.0.1:8000/health | **Health check** — confirms server is running |

---

### Step 5 — Run the test suite (optional)

With the server running in one terminal, open a **second terminal** and run:

```bash
cd "C:\Users\sejal\OneDrive\Desktop\major project Backend"
python scripts\tests\test_endpoints.py
```

Expected output:
```
1. Creating user...  OK
2. Diet prediction... Calories: 2302.6 kcal  OK
3. Nutrition score... Score: 8.0  OK
4. Exercise burn... 275.9 kcal/30min  OK
5. Injury chatbot... Detected: Knee Injury  OK
6. Food log + streak... Streak: 1 days  OK
7. Fitness Level... Advanced  OK

=== ALL 7 TESTS PASSED ===
```

---

## Project Structure

```
major project Backend/
├── app/
│   ├── main.py               # FastAPI app entry point
│   ├── config.py             # Settings (loads .env)
│   ├── database.py           # SQLAlchemy engine + session
│   ├── models.py             # DB models (User, FoodLog, Streak, PredictionLog)
│   ├── schemas.py            # Pydantic request/response schemas
│   ├── routers/
│   │   ├── health.py         # GET /health
│   │   ├── users.py          # POST /users/, GET /users/{id}
│   │   ├── predict.py        # All ML prediction endpoints
│   │   ├── food.py           # POST /log/food
│   │   └── streak.py         # GET /streak/{user_id}
│   ├── services/
│   │   ├── diet_service.py   # Diet prediction + Indian meal plan logic
│   │   ├── workout_service.py# Workout plan generator
│   │   ├── injury_service.py # NLP injury rehab chatbot
│   │   ├── ml_service.py     # ML model loader & predictor
│   │   └── streak_service.py # Streak gamification
│   ├── ml_models/            # Trained .pkl model files
│   └── utils/
│       └── logger.py         # Loguru structured logging
├── data/
│   ├── fityntra.db           # SQLite database (auto-created)
│   └── user_biometrics.csv   # Training dataset
├── scripts/
│   ├── tests/
│   │   ├── run_tests.py      # Auto-starts server + runs all tests
│   │   └── test_endpoints.py # 7 end-to-end API tests
│   ├── train_models.py       # Train XGBoost models
│   └── train_rf_models.py    # Train Random Forest models
├── logs/                     # Auto-created rotating server logs
├── .env                      # Environment variables (edit this)
├── .env.example              # Template for new environments
├── requirements.txt          # Python dependencies
└── README.md                 # This file
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/health` | Server health check |
| POST | `/users/` | Register a new user |
| GET | `/users/{user_id}` | Get user profile by ID |
| POST | `/predict/diet` | Calorie target + Indian meal plan |
| POST | `/predict/workout` | Personalised weekly workout plan |
| POST | `/predict/nutrition-score` | Indian food protein density score |
| POST | `/predict/exercise-burn` | Exercise calorie burn estimator |
| POST | `/predict/injury-chat` | NLP rehab chatbot for injuries |
| POST | `/predict/fitness-level` | Classify fitness level (Beginner/Intermediate/Advanced) |
| POST | `/log/food` | Log a meal with macros |
| GET | `/streak/{user_id}` | Get user streak & activity stats |

---

## Environment Variables (`.env`)

```env
APP_NAME=Fityntra
APP_VERSION=1.0.0
DEBUG=True
DATABASE_URL=sqlite:///./data/fityntra.db
SECRET_KEY=your-super-secret-key-change-in-production
ALGORITHM=HS256
```

---

## Re-training the ML Models

If you want to retrain the models (e.g., on new data):

```bash
# Train Random Forest models (calorie + fitness level)
python scripts\train_rf_models.py

# Train XGBoost models (nutrition + exercise)
python scripts\train_models.py
```

New `.pkl` files will be saved to `app/ml_models/` automatically.

---

## Switching to PostgreSQL (Production)

Change one line in `.env`:

```env
DATABASE_URL=postgresql://username:password@host:5432/fityntra
```

No other code changes needed — SQLAlchemy handles the rest.

---

## Development Phases

| Phase | Status | Description |
|-------|--------|-------------|
| **1 — Backend Foundation** | ✅ Complete | FastAPI, SQLite, schemas, routers, services |
| **2 — Data Pipeline + ML** | ✅ Complete | Dataset, preprocessing, Random Forest + XGBoost |
| **3 — ML Integration** | ✅ Complete | All prediction endpoints live, audit logging |
| **4 — Auth + Frontend** | 🔜 Planned | JWT auth, Supabase, React/Next.js frontend |
| **5 — Deployment** | 🔜 Planned | Render/Railway + Vercel |
