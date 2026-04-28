import json
from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from app.database import get_db
from app.schemas import (
    DietPredictionRequest, DietPredictionResponse,
    WorkoutPredictionRequest, WorkoutPredictionResponse,
    NutritionScoreRequest, NutritionScoreResponse,
    ExerciseBurnRequest, ExerciseBurnResponse,
    InjuryChatRequest, InjuryChatResponse,
    FitnessLevelRequest, FitnessLevelResponse,
)
from app.services.diet_service import get_diet_prediction
from app.services.workout_service import get_workout_prediction
from app.services.ml_service import predict_nutrition_score, predict_exercise_burn, predict_fitness_level
from app.services.injury_service import get_injury_response
from app.models import User, PredictionLog
from app.utils.logger import logger

router = APIRouter(prefix="/predict", tags=["Predictions"])


# ─────────────────────────────────────────────────────────────────────────────
# DIET PREDICTION  (XGBoost calorie model → Indian meal plan)
# ─────────────────────────────────────────────────────────────────────────────
@router.post("/diet", response_model=DietPredictionResponse)
def predict_diet(request: DietPredictionRequest, db: Session = Depends(get_db)):
    """
    ### Diet & Calorie Prediction
    Uses the trained **XGBoost calorie model** to predict your daily calorie target,
    then applies goal-specific macro splits and generates an **Indian meal plan**.

    **Model**: `calorie_xgb.pkl` (trained on 10 000+ synthetic Indian user biometrics)
    """
    user = db.query(User).filter(User.id == request.user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    logger.info(f"Diet prediction → user {request.user_id}")
    result = get_diet_prediction(request)

    db.add(PredictionLog(
        user_id=request.user_id,
        prediction_type="diet",
        input_data=request.model_dump_json(),
        output_data=json.dumps(result.model_dump()),
        model_version=result.model_version,
    ))
    db.commit()
    return result


# ─────────────────────────────────────────────────────────────────────────────
# WORKOUT PREDICTION  (rule-based + injury modifications)
# ─────────────────────────────────────────────────────────────────────────────
@router.post("/workout", response_model=WorkoutPredictionResponse)
def predict_workout(request: WorkoutPredictionRequest, db: Session = Depends(get_db)):
    """
    ### Workout Plan Prediction
    Returns a personalised weekly workout plan based on goal, fitness level, and
    injury status. Injury modifications are applied from the Fityntra rehab database.
    """
    user = db.query(User).filter(User.id == request.user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    logger.info(f"Workout prediction → user {request.user_id}, goal={request.goal}")
    result = get_workout_prediction(request)

    db.add(PredictionLog(
        user_id=request.user_id,
        prediction_type="workout",
        input_data=request.model_dump_json(),
        output_data=json.dumps(result.model_dump()),
        model_version=result.model_version,
    ))
    db.commit()
    return result


# ─────────────────────────────────────────────────────────────────────────────
# FITNESS LEVEL PREDICTION  (Random Forest model)
# ─────────────────────────────────────────────────────────────────────────────
@router.post("/fitness-level", response_model=FitnessLevelResponse)
def predict_fitness(request: FitnessLevelRequest):
    """
    ### Fitness Level Predictor
    Uses the trained **Random Forest classification model** to predict the 
    user's fitness level (Beginner, Intermediate, Advanced) based on biometrics.
    """
    logger.info(f"Fitness level prediction → user {request.user_id}")
    fitness_level = predict_fitness_level(
        age=request.age,
        weight_kg=request.weight_kg,
        height_cm=request.height_cm,
        gender=request.gender,
        activity_level=request.activity_level,
        goal=request.goal.value,
        health_condition=request.health_condition,
        body_fat_pct=request.body_fat_pct,
    )
    return FitnessLevelResponse(
        user_id=request.user_id,
        predicted_fitness_level=fitness_level,
        model_version="randomforest-v1",
    )


# ─────────────────────────────────────────────────────────────────────────────
# NUTRITION SCORE  (XGBoost nutrition model)
# ─────────────────────────────────────────────────────────────────────────────
@router.post("/nutrition-score", response_model=NutritionScoreResponse)
def score_nutrition(request: NutritionScoreRequest):
    """
    ### Indian Food Nutrition Scorer
    Uses the trained **XGBoost nutrition model** to score the protein density of
    any Indian food item based on its macro composition and region.

    **Model**: `nutrition_xgb.pkl` (trained on 5000+ Indian food items)
    """
    logger.info(f"Nutrition score → {request.food_name}")
    score = predict_nutrition_score(
        calories_per_100g=request.calories_per_100g,
        carbs_g=request.carbs_g,
        fat_g=request.fat_g,
        fiber_g=request.fiber_g,
        glycemic_index=request.glycemic_index,
        region=request.region,
        is_vegan=request.is_vegan,
    )

    # Rate the food
    if score >= 15:
        rating = "Excellent — very high protein density"
    elif score >= 10:
        rating = "Good — high protein density"
    elif score >= 5:
        rating = "Moderate — decent protein density"
    else:
        rating = "Low — minimal protein contribution"

    return NutritionScoreResponse(
        food_name=request.food_name,
        protein_density_score=score,
        rating=rating,
        model_version="xgboost-v1",
    )


# ─────────────────────────────────────────────────────────────────────────────
# EXERCISE CALORIE BURN  (XGBoost exercise model)
# ─────────────────────────────────────────────────────────────────────────────
@router.post("/exercise-burn", response_model=ExerciseBurnResponse)
def predict_burn(request: ExerciseBurnRequest):
    """
    ### Exercise Calorie Burn Predictor
    Uses the trained **XGBoost exercise model** to predict how many calories
    a given exercise burns in 30 minutes.

    **Model**: `exercise_xgb.pkl` (trained on the Fityntra exercise library)
    """
    logger.info(f"Exercise burn → {request.exercise_name}")
    calories = predict_exercise_burn(
        is_compound=request.is_compound,
        is_bodyweight=request.is_bodyweight,
        met_value=request.met_value,
        rest_seconds=request.rest_seconds,
        category=request.category,
        equipment=request.equipment,
        difficulty=request.difficulty,
        primary_muscle=request.primary_muscle,
    )
    return ExerciseBurnResponse(
        exercise_name=request.exercise_name,
        calories_per_30min=calories,
        model_version="xgboost-v1",
    )


# ─────────────────────────────────────────────────────────────────────────────
# INJURY CHATBOT  (NLP Rehab Coach)
# ─────────────────────────────────────────────────────────────────────────────
@router.post("/injury-chat", response_model=InjuryChatResponse)
def injury_chat(request: InjuryChatRequest, db: Session = Depends(get_db)):
    """
    ### NLP Injury Rehab Coach
    Detects the injury from the user's natural language message and returns:
    - Detected injury type & severity
    - Safe exercises to continue
    - Exercises to avoid
    - Rehab advice

    Uses the **Fityntra Injury Rehab Database** (keyword-NLP).
    Full NLP model planned for Phase 2.
    """
    user = db.query(User).filter(User.id == request.user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    logger.info(f"Injury chat → user {request.user_id}: '{request.message[:40]}'")
    result = get_injury_response(request)

    db.add(PredictionLog(
        user_id=request.user_id,
        prediction_type="injury",
        input_data=request.model_dump_json(),
        output_data=json.dumps(result.model_dump()),
        model_version=result.model_version,
    ))
    db.commit()
    return result
