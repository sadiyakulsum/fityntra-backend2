"""
Injury Chatbot Service — NLP Rehab Coach
-----------------------------------------
Uses the raw_injury_rehab.json database from the Fityntra dataset to provide
keyword-based injury detection and safe/unsafe exercise recommendations.
Phase 2: Replace keyword matching with a trained NLP model.
"""
import json
from pathlib import Path
from app.schemas import InjuryChatRequest, InjuryChatResponse
from app.utils.logger import logger

INJURY_DB_PATH = (
    Path(__file__).resolve().parent.parent.parent / "data" / "raw_injury_rehab.json"
)

# ── Load injury rehab database once ──────────────────────────────────────────
_injury_db: list = []

def _get_db() -> list:
    global _injury_db
    if not _injury_db:
        try:
            with open(INJURY_DB_PATH, "r", encoding="utf-8") as f:
                _injury_db = json.load(f)
            logger.info(f"Injury rehab DB loaded: {len(_injury_db)} entries")
        except Exception as e:
            logger.warning(f"Could not load injury DB: {e}. Using fallback.")
            _injury_db = _FALLBACK_DB
    return _injury_db

# ── Fallback if JSON not accessible ───────────────────────────────────────────
_FALLBACK_DB = [
    {
        "keywords": ["knee", "patella", "acl", "mcl"],
        "injury": "Knee Injury",
        "severity": "Moderate",
        "safe_exercises": ["Swimming", "Cycling (low resistance)", "Leg press (shallow angle)", "Straight-leg raises", "Seated hamstring curls"],
        "avoid_exercises": ["Deep squats", "Lunges", "Running", "Jump rope", "Leg extensions"],
        "advice": "Apply ice for 15-20 min, rest the joint. Strengthen quads and hamstrings with physiotherapy. Consult an orthopaedic if pain persists beyond 2 weeks.",
    },
    {
        "keywords": ["back", "spine", "lumbar", "disc", "lower back"],
        "injury": "Lower Back Injury",
        "severity": "Moderate",
        "safe_exercises": ["Walking", "Swimming", "Bird-dog", "Cat-cow stretch", "Glute bridges", "Dead bug"],
        "avoid_exercises": ["Deadlifts", "Barbell squats", "Sit-ups", "Leg press with heavy load"],
        "advice": "Maintain neutral spine in all activities. Strengthen core to support the spine. Avoid prolonged sitting — take breaks every 45 minutes.",
    },
    {
        "keywords": ["shoulder", "rotator", "cuff", "impingement"],
        "injury": "Shoulder Injury",
        "severity": "Moderate",
        "safe_exercises": ["Floor press", "Resistance band pull-aparts", "Cable rows", "Face pulls", "Light lateral raises"],
        "avoid_exercises": ["Overhead press", "Upright rows", "Behind-the-neck press", "Front raises"],
        "advice": "Avoid overhead movements until cleared by a physio. Focus on rotator cuff strengthening and posture. Ice after activity.",
    },
    {
        "keywords": ["ankle", "sprain", "twist", "foot"],
        "injury": "Ankle Sprain",
        "severity": "Mild to Moderate",
        "safe_exercises": ["Upper body exercises (seated)", "Swimming", "Cycling (stationary)", "Ankle alphabet exercises"],
        "avoid_exercises": ["Running", "Jumping", "HIIT", "Box jumps"],
        "advice": "Follow RICE: Rest, Ice, Compression, Elevation. Gradually reintroduce weight-bearing after swelling reduces.",
    },
    {
        "keywords": ["wrist", "carpal", "hand", "forearm"],
        "injury": "Wrist Strain",
        "severity": "Mild",
        "safe_exercises": ["Leg exercises", "Running", "Wrist stretches", "Grip strengthening"],
        "avoid_exercises": ["Push-ups", "Bench press", "Wrist curls under load", "Planks"],
        "advice": "Use a wrist brace during exercise. Avoid gripping heavy loads until pain subsides.",
    },
]


def _detect_injury(message: str) -> dict:
    """Keyword-based injury detection from user message."""
    db = _get_db()
    msg_lower = message.lower()

    for entry in db:
        # Handle both list and dict formats from the JSON
        keywords = entry.get("keywords", [])
        if any(kw.lower() in msg_lower for kw in keywords):
            return entry

    # Fallback — generic advice
    return {
        "injury": "General Discomfort",
        "severity": "Unknown",
        "safe_exercises": ["Walking", "Gentle stretching", "Yoga", "Swimming"],
        "avoid_exercises": ["High-impact activities", "Heavy lifting"],
        "advice": "Please describe your injury more specifically (e.g. knee pain, lower back pain) for tailored advice. Consult a physiotherapist for a proper assessment.",
    }


def get_injury_response(request: InjuryChatRequest) -> InjuryChatResponse:
    logger.info(f"Injury chatbot query from user {request.user_id}: '{request.message[:50]}'")
    result = _detect_injury(request.message)

    return InjuryChatResponse(
        user_id=request.user_id,
        detected_injury=result.get("injury", "Unknown"),
        severity=result.get("severity", "Unknown"),
        safe_exercises=result.get("safe_exercises", []),
        avoid_exercises=result.get("avoid_exercises", []),
        advice=result.get("advice", "Please consult a physiotherapist."),
        model_version="keyword-nlp-v1",
    )
