"""
Workout Prediction Service
--------------------------
Phase 1: Rule-based plans by goal, fitness level, and injury flags.
Phase 2: Replace get_workout_prediction() body with ML / NLP model inference.
"""
from app.schemas import WorkoutPredictionRequest, WorkoutPredictionResponse

# ── Workout templates ─────────────────────────────────────────────────────────
WORKOUT_PLANS = {
    "weight_loss": {
        "beginner": {
            "Monday":    [{"name": "Brisk Walk", "duration_minutes": 30}, {"name": "Bodyweight Squats", "sets": 3, "reps": "15"}],
            "Wednesday": [{"name": "Cycling / Stationary Bike", "duration_minutes": 30}, {"name": "Push-ups (knee)", "sets": 3, "reps": "10"}],
            "Friday":    [{"name": "Jump Rope", "duration_minutes": 15}, {"name": "Plank", "sets": 3, "reps": "30 sec"}],
        },
        "intermediate": {
            "Monday":    [{"name": "HIIT Circuit", "duration_minutes": 30}, {"name": "Lunges", "sets": 4, "reps": "12"}],
            "Wednesday": [{"name": "Running", "duration_minutes": 35}, {"name": "Burpees", "sets": 3, "reps": "12"}],
            "Friday":    [{"name": "Rowing / Elliptical", "duration_minutes": 30}, {"name": "Mountain Climbers", "sets": 3, "reps": "15"}],
            "Sunday":    [{"name": "Yoga / Stretching", "duration_minutes": 40}],
        },
    },
    "muscle_gain": {
        "beginner": {
            "Monday":    [{"name": "Dumbbell Chest Press", "sets": 3, "reps": "10"}, {"name": "Dumbbell Rows", "sets": 3, "reps": "10"}],
            "Wednesday": [{"name": "Goblet Squat", "sets": 3, "reps": "12"}, {"name": "Romanian Deadlift", "sets": 3, "reps": "10"}],
            "Friday":    [{"name": "Shoulder Press", "sets": 3, "reps": "10"}, {"name": "Bicep Curls", "sets": 3, "reps": "12"}],
        },
        "intermediate": {
            "Monday":    [{"name": "Bench Press", "sets": 4, "reps": "8"}, {"name": "Incline Dumbbell Press", "sets": 3, "reps": "10"}],
            "Tuesday":   [{"name": "Barbell Squat", "sets": 4, "reps": "8"}, {"name": "Leg Press", "sets": 3, "reps": "12"}],
            "Thursday":  [{"name": "Deadlift", "sets": 4, "reps": "6"}, {"name": "Pull-ups", "sets": 3, "reps": "8"}],
            "Saturday":  [{"name": "Shoulder Press", "sets": 4, "reps": "8"}, {"name": "Lateral Raises", "sets": 3, "reps": "15"}],
        },
    },
    "maintenance": {
        "beginner": {
            "Monday":    [{"name": "Walk + Bodyweight Circuit", "duration_minutes": 40}],
            "Thursday":  [{"name": "Yoga", "duration_minutes": 45}],
            "Saturday":  [{"name": "Swimming / Cycling", "duration_minutes": 40}],
        },
        "intermediate": {
            "Monday":    [{"name": "Moderate Run", "duration_minutes": 30}, {"name": "Core Work", "sets": 3, "reps": "15"}],
            "Wednesday": [{"name": "Full Body Resistance Training", "duration_minutes": 45}],
            "Friday":    [{"name": "Swim / Cycle", "duration_minutes": 40}],
        },
    },
    "endurance": {
        "beginner": {
            "Monday":    [{"name": "Easy Jog", "duration_minutes": 25}],
            "Wednesday": [{"name": "Cycling", "duration_minutes": 35}],
            "Friday":    [{"name": "Brisk Walk + Light Run", "duration_minutes": 40}],
        },
        "intermediate": {
            "Monday":    [{"name": "Tempo Run", "duration_minutes": 40}],
            "Wednesday": [{"name": "Interval Training", "duration_minutes": 35}],
            "Friday":    [{"name": "Long Easy Run", "duration_minutes": 60}],
            "Sunday":    [{"name": "Active Recovery — Yoga", "duration_minutes": 30}],
        },
    },
}

INJURY_MODIFICATIONS = {
    "knee": [
        "Avoid deep squats and lunges — replace with leg press at shallow angle.",
        "Prefer swimming or cycling over running.",
        "Strengthen quads with straight-leg raises.",
    ],
    "back": [
        "Avoid deadlifts and heavy bent-over rows until cleared.",
        "Include bird-dog, cat-cow, and glute bridges for stability.",
        "Prefer walking over running.",
    ],
    "shoulder": [
        "Avoid overhead pressing movements.",
        "Replace bench press with floor press.",
        "Include rotator cuff strengthening exercises.",
    ],
    "ankle": [
        "Avoid running and jumping — prefer upper body and seated exercises.",
        "Swimming is highly recommended.",
        "Include ankle strengthening and proprioception drills.",
    ],
    "general": [
        "Consult a physiotherapist before resuming intense training.",
        "Focus on low-impact activities: swimming, cycling, yoga.",
        "Listen to your body — stop any exercise that causes pain.",
    ],
}

WORKOUT_TIPS = {
    "weight_loss": ["Combine cardio with strength for best fat loss.", "Don't skip rest days — muscle repair burns calories too."],
    "muscle_gain": ["Progressive overload is key — add weight/reps weekly.", "Compound lifts (squat, bench, deadlift) give the most bang for your buck."],
    "maintenance": ["Consistency over intensity.", "Mix cardio and resistance to maintain body composition."],
    "endurance": ["Build mileage slowly — no more than 10% per week.", "Include rest and recovery runs to avoid overtraining."],
}


def detect_injury_type(description: str) -> str:
    description = description.lower()
    for body_part in ["knee", "back", "shoulder", "ankle"]:
        if body_part in description:
            return body_part
    return "general"


def get_workout_prediction(request: WorkoutPredictionRequest) -> WorkoutPredictionResponse:
    """
    Rule-based workout prediction.
    Replace the body of this function with ML model inference in Phase 2.
    """
    goal = request.goal.value
    level = request.fitness_level.lower()

    plan_by_goal = WORKOUT_PLANS.get(goal, WORKOUT_PLANS["maintenance"])
    plan = plan_by_goal.get(level, plan_by_goal.get("beginner", {}))

    # Trim plan to available days
    days = list(plan.keys())[:request.available_days]
    trimmed_plan = {day: plan[day] for day in days}

    # Injury modifications
    mods = []
    if request.has_injury and request.injury_description:
        injury_type = detect_injury_type(request.injury_description)
        mods = INJURY_MODIFICATIONS.get(injury_type, INJURY_MODIFICATIONS["general"])

    return WorkoutPredictionResponse(
        user_id=request.user_id,
        weekly_plan=trimmed_plan,
        injury_modifications=mods,
        tips=WORKOUT_TIPS.get(goal, []),
        model_version="rule-based-v1",
    )
