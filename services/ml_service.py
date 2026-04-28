"""
Fityntra ML Service
--------------------
Loads the 3 trained XGBoost models from the Fityntra/ML models/models/ directory
and exposes prediction functions consumed by the API routers.

Models:
  - calorie_xgb.pkl   → predicts daily calorie target (kcal)
  - nutrition_xgb.pkl → predicts protein density of foods
  - exercise_xgb.pkl  → predicts calorie burn per 30 min of exercise
"""

import joblib
import numpy as np
import pandas as pd
from pathlib import Path
from app.utils.logger import logger

# ── Paths ──────────────────────────────────────────────────────────────────
LOCAL_ML_DIR = Path(__file__).resolve().parent.parent / "ml_models"
ML_DIR = LOCAL_ML_DIR  # All models (XGBoost + RF) now live in app/ml_models/

# ── Activity / Goal label maps (matching training data labels) ─────────────
ACTIVITY_MAP = {
    "sedentary":  "Sedentary",
    "light":      "Lightly Active",
    "moderate":   "Moderately Active",
    "active":     "Extra Active",
    "very_active":"Very Active",
}
GOAL_MAP = {
    "weight_loss": "Cut",
    "muscle_gain": "Bulk",
    "maintenance": "Maintain",
    "endurance":   "Maintain",   # closest equivalent
}
FITNESS_MAP = {
    "beginner":     "Beginner",
    "intermediate": "Intermediate",
    "advanced":     "Advanced",
}
GENDER_MAP = {
    "male":   "Male",
    "female": "Female",
    "other":  "Female",   # fallback
}

# ── Lazy-loaded model cache ────────────────────────────────────────────────
_models: dict = {}
_features: dict = {}


def _load(name: str):
    """Load a model and its feature list from disk (cached after first load)."""
    if name not in _models:
        model_path   = ML_DIR / f"{name}_xgb.pkl"
        feature_path = ML_DIR / f"{name}_features.pkl"
        logger.info(f"Loading ML model: {model_path.name}")
        _models[name]   = joblib.load(model_path)
        _features[name] = joblib.load(feature_path)
        logger.info(f"{name.capitalize()} model loaded — {len(_features[name])} features")
    return _models[name], _features[name]

def _load_local_rf_model(filename: str):
    """Load a locally trained random forest model pipeline."""
    if filename not in _models:
        model_path = LOCAL_ML_DIR / filename
        logger.info(f"Loading Local RF Model: {model_path.name}")
        _models[filename] = joblib.load(model_path)
        logger.info(f"✅ {filename} loaded")
    return _models[filename]


# ═══════════════════════════════════════════════════════════════════════════
# 1.  CALORIE PREDICTION
# ═══════════════════════════════════════════════════════════════════════════

def predict_calories(
    age: int,
    weight_kg: float,
    height_cm: float,
    gender: str,
    activity_level: str,
    goal: str,
    dietary_preference: str,
    fitness_level: str,
    has_injury: int = 0,
) -> float:
    """
    Predicts daily calorie target using the trained XGBoost calorie model.
    Returns calories as a rounded float.
    """
    model, feature_cols = _load("calorie")

    row = {col: 0 for col in feature_cols}
    row["age"] = age
    row["weight_kg"] = weight_kg
    row["height_cm"] = height_cm
    row["has_injury"] = has_injury
    
    for field, val in [
        ("gender", gender),
        ("activity_level", activity_level),
        ("goal", goal),
        ("dietary_preference", dietary_preference),
        ("fitness_level", fitness_level),
    ]:
        col = f"{field}_{val}"
        if col in row: row[col] = 1

    X = pd.DataFrame([row])[feature_cols]
    prediction = float(model.predict(X)[0])
    return round(max(1200, prediction), 1)


# ═══════════════════════════════════════════════════════════════════════════
# 1.5. FITNESS LEVEL PREDICTION
# ═══════════════════════════════════════════════════════════════════════════

def predict_fitness_level(
    age: int,
    weight_kg: float,
    height_cm: float,
    gender: str,
    activity_level: str,
    goal: str,
    health_condition: str = "None",
    body_fat_pct: float = 20.0,
) -> str:
    """
    Predicts fitness level using the trained Random Forest classification model.
    """
    pipeline = _load_local_rf_model("fitendra_rf_model.pkl")

    bmi = weight_kg / ((height_cm / 100) ** 2)

    row = {
        "age": age,
        "weight_kg": weight_kg,
        "height_cm": height_cm,
        "gender": gender,
        "activity_level": activity_level,
        "goal": goal,
        "health_condition": health_condition,
        "body_fat_pct": body_fat_pct,
        "BMI": bmi
    }

    X = pd.DataFrame([row])
    prediction = pipeline.predict(X)[0]
    return prediction


# ═══════════════════════════════════════════════════════════════════════════
# 2.  NUTRITION SCORE PREDICTION
# ═══════════════════════════════════════════════════════════════════════════

def predict_nutrition_score(
    calories_per_100g: float,
    carbs_g: float,
    fat_g: float,
    fiber_g: float,
    glycemic_index: float,
    region: str = "North Indian",
    is_vegan: int = 1,
) -> float:
    """
    Predicts protein density score for a food item.
    Higher = more protein-dense (better for muscle building).
    """
    model, feature_cols = _load("nutrition")

    row = {col: 0 for col in feature_cols}
    row["calories_per_100g"] = calories_per_100g
    row["carbs_g"]           = carbs_g
    row["fat_g"]             = fat_g
    row["fiber_g"]           = fiber_g
    row["glycemic_index"]    = glycemic_index
    row["is_vegan"]          = is_vegan
    region_col = f"region_{region}"
    if region_col in row: row[region_col] = 1

    X = pd.DataFrame([row])[feature_cols]
    return round(float(model.predict(X)[0]), 2)


# ═══════════════════════════════════════════════════════════════════════════
# 3.  EXERCISE CALORIE BURN PREDICTION
# ═══════════════════════════════════════════════════════════════════════════

def predict_exercise_burn(
    is_compound: int,
    is_bodyweight: int,
    met_value: float,
    rest_seconds: int,
    category: str = "Strength",
    equipment: str = "Barbell",
    difficulty: str = "Intermediate",
    primary_muscle: str = "Chest",
) -> float:
    """
    Predicts calories burned in 30 minutes for a given exercise type.
    """
    model, feature_cols = _load("exercise")

    row = {col: 0 for col in feature_cols}
    row["is_compound"]   = is_compound
    row["is_bodyweight"] = is_bodyweight
    row["met_value"]     = met_value
    row["rest_seconds"]  = rest_seconds
    for field, val in [
        ("category", category),
        ("equipment", equipment),
        ("difficulty", difficulty),
        ("primary_muscle", primary_muscle),
    ]:
        col = f"{field}_{val}"
        if col in row: row[col] = 1

    X = pd.DataFrame([row])[feature_cols]
    return round(float(model.predict(X)[0]), 1)
