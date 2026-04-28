"""
Diet Prediction Service — XGBoost Integration
-----------------------------------------------
Phase 1 rule-based macros were replaced by the real XGBoost calorie model.
The Indian meal plan templates are retained and matched to the calorie prediction.
"""
from app.schemas import (
    DietPredictionRequest, DietPredictionResponse,
    MacroBreakdown, MealPlan
)
from app.services.ml_service import predict_calories

# ── Indian meal templates (unchanged) ────────────────────────────────────────
MEAL_TEMPLATES = {
    "vegetarian": {
        "breakfast": ["Poha with peanuts", "Masala oats", "Idli with sambar"],
        "lunch":    ["Dal rice with sabzi", "Rajma chawal", "Roti with paneer sabzi"],
        "dinner":   ["Khichdi with curd", "Roti with dal fry", "Moong dal cheela"],
        "snacks":   ["Sprout chaat", "Roasted makhana"],
    },
    "non_vegetarian": {
        "breakfast": ["Egg bhurji with roti", "Boiled eggs with toast", "Omelette with veggies"],
        "lunch":    ["Chicken dal rice", "Egg curry with roti", "Fish curry with rice"],
        "dinner":   ["Grilled chicken with salad", "Egg fried rice", "Fish tikka with dal"],
        "snacks":   ["Boiled eggs", "Roasted peanuts"],
    },
    "vegan": {
        "breakfast": ["Oats with plant milk & berries", "Moong dal chilla", "Poha"],
        "lunch":    ["Rajma chawal", "Chana dal rice", "Tofu stir-fry with roti"],
        "dinner":   ["Lentil soup with roti", "Tofu bhurji", "Moong khichdi"],
        "snacks":   ["Sprout chaat", "Peanut butter on multigrain toast"],
    },
    "eggetarian": {
        "breakfast": ["Egg bhurji with roti", "Masala omelette", "Scrambled eggs with toast"],
        "lunch":    ["Dal rice with sabzi", "Egg curry with roti", "Rajma chawal"],
        "dinner":   ["Egg fried rice", "Dal khichdi", "Omelette with salad"],
        "snacks":   ["Boiled eggs", "Curd with fruits"],
    },
}

TIPS_BY_GOAL = {
    "weight_loss": [
        "Eat in a 300-500 kcal deficit daily.",
        "Prioritise high-protein foods to preserve muscle.",
        "Drink 2.5-3 L water per day.",
        "Prefer home-cooked Indian meals over packaged food.",
    ],
    "muscle_gain": [
        "Eat in a 200-300 kcal surplus daily.",
        "Aim for 1.6-2.2 g protein per kg of body weight.",
        "Include complex carbs like brown rice, oats, and sweet potato.",
        "Have protein within 30 minutes post-workout.",
    ],
    "maintenance": [
        "Eat at your TDEE — no deficit or surplus needed.",
        "Focus on nutrient-dense whole foods.",
        "Include colourful vegetables at every meal.",
    ],
    "endurance": [
        "Carbohydrates are your primary fuel — don't restrict them.",
        "Fuel workouts with complex carbs 2 hours before.",
        "Hydrate well and consider coconut water for electrolytes.",
    ],
}


def calculate_macros(calories: float, goal: str) -> MacroBreakdown:
    """Goal-specific macro splits."""
    splits = {
        "weight_loss": {"protein": 0.35, "carbs": 0.40, "fat": 0.25},
        "muscle_gain": {"protein": 0.30, "carbs": 0.45, "fat": 0.25},
        "maintenance": {"protein": 0.25, "carbs": 0.50, "fat": 0.25},
        "endurance":   {"protein": 0.20, "carbs": 0.55, "fat": 0.25},
    }
    split = splits.get(goal, splits["maintenance"])
    return MacroBreakdown(
        calories=round(calories, 1),
        protein_g=round((calories * split["protein"]) / 4, 1),
        carbs_g=round((calories * split["carbs"]) / 4, 1),
        fat_g=round((calories * split["fat"]) / 9, 1),
    )


def get_diet_prediction(request: DietPredictionRequest) -> DietPredictionResponse:
    """
    Uses the trained XGBoost calorie model to predict the user's daily calorie
    target, then applies goal-specific macro splits and Indian meal plan templates.
    """
    # ── Real XGBoost calorie prediction ──────────────────────────────────────
    predicted_calories = predict_calories(
        age=request.age,
        weight_kg=request.weight_kg,
        height_cm=request.height_cm,
        gender=request.gender,
        activity_level=request.activity_level,
        goal=request.goal.value if hasattr(request.goal, "value") else request.goal,
        dietary_preference=request.dietary_preference.value if hasattr(request.dietary_preference, "value") else request.dietary_preference,
        fitness_level=request.fitness_level,
        has_injury=0,
    )

    macros = calculate_macros(predicted_calories, request.goal.value)

    pref = request.dietary_preference.value
    templates = MEAL_TEMPLATES.get(pref, MEAL_TEMPLATES["vegetarian"])
    meal_plan = MealPlan(
        breakfast=templates["breakfast"],
        lunch=templates["lunch"],
        dinner=templates["dinner"],
        snacks=templates["snacks"],
    )

    return DietPredictionResponse(
        user_id=request.user_id,
        daily_macros=macros,
        meal_plan=meal_plan,
        tips=TIPS_BY_GOAL.get(request.goal.value, []),
        model_version="xgboost-v1",
    )
