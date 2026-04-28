"""
rehab_service.py
================
Groq-powered Fitness & Injury Rehabilitation chatbot service.
Ported from rehab-chatbot-main into the Fityntra FastAPI service layer.

Features:
  - Clinical-safety guardrails (red-flag / triage detection)
  - Deterministic contraindication enforcement
  - Topic restriction (fitness / nutrition / rehab only)
  - 20-turn sliding context window
  - Graceful degradation with empathetic fallbacks
"""

from __future__ import annotations

import logging
import os
import re
import uuid
from collections import deque
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

log = logging.getLogger("rehab_service")

GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.3-70b-versatile")
MAX_HISTORY_TURNS: int = int(os.getenv("MAX_HISTORY_TURNS", "20"))

# ── Groq client (lazy-init so server still starts if key missing) ──────────────
_groq_client = None


def _get_client():
    global _groq_client
    if _groq_client is None:
        if not GROQ_API_KEY:
            raise RuntimeError(
                "GROQ_API_KEY is not set. Add it to your .env file to enable the REHA Coach."
            )
        try:
            from groq import Groq
            _groq_client = Groq(api_key=GROQ_API_KEY)
        except ImportError:
            raise RuntimeError(
                "groq package not found. Run: pip install groq"
            )
    return _groq_client


# ─────────────────────────────────────────────────────────────────────────────
# GUARDRAIL 1 – Red-Flag / Triage Keywords
# ─────────────────────────────────────────────────────────────────────────────
RED_FLAG_PATTERNS: list[re.Pattern] = [
    re.compile(p, re.IGNORECASE)
    for p in [
        r"\bnumb(ness|ing)?\b",
        r"\bting(ling|les?)\b",
        r"\bshoot(ing)?\s+pain\b",
        r"\bradiat(ing|es?|ed)?\s+pain\b",
        r"\bloss\s+of\s+bowel\b",
        r"\bincontinence\b",
        r"\bchest\s+pain\b",
        r"\bshortness\s+of\s+breath\b",
        r"\bcan(not|'t)\s+(walk|stand|move)\b",
        r"\bextreme\s+(pain|swelling)\b",
        r"\bbone\s+(sticking|out|exposed)\b",
        r"\bopen\s+wound\b",
        r"\bheart\s+(attack|palpitation)\b",
        r"\bdizziness\s+and\s+chest\b",
        r"\bparalys(is|ed)\b",
        r"\bloss\s+of\s+(feeling|sensation)\b",
    ]
]

RED_FLAG_RESPONSE = (
    "⚠️  I'm noticing some symptoms in what you've described that go beyond "
    "what I'm qualified to help with as an AI fitness coach.\n\n"
    "**Please stop exercising immediately and consult a licensed physician or "
    "visit an emergency room if the symptoms are severe.**\n\n"
    "Symptoms like numbness, tingling, shooting/radiating pain, chest pain, "
    "shortness of breath, or loss of bowel/bladder control can indicate a "
    "serious medical condition that requires professional evaluation.\n\n"
    "Your safety is the top priority. 🙏"
)

# ─────────────────────────────────────────────────────────────────────────────
# GUARDRAIL 2 – Contraindications Database
# ─────────────────────────────────────────────────────────────────────────────
CONTRAINDICATIONS: dict[str, list[str]] = {
    "lower_back": [
        "deadlifts", "heavy squats", "good mornings",
        "sit-ups", "full roman chair hyperextensions",
        "leg press with spine rounding",
    ],
    "knee": [
        "full deep squats", "leg extensions (heavy)",
        "running on hard surfaces", "lunges past 90°",
        "jumping without clearance",
    ],
    "shoulder": [
        "overhead press behind neck", "upright rows",
        "heavy bench press (wide grip)", "dips (acute phase)",
        "pull-ups (acute phase)",
    ],
    "neck_cervical": [
        "neck bridges", "heavy shrugs", "overhead press", "wrestling movements",
    ],
    "ankle": [
        "box jumps", "plyometrics", "trail running",
        "uneven surface training without brace",
    ],
    "hip": [
        "deep hip flexion under load", "pistol squats",
        "heavy leg press", "extreme hip rotation movements",
    ],
    "wrist": [
        "push-ups on flat palm (acute phase)",
        "heavy barbell curls", "gymnastics ring work",
    ],
}


def _get_contraindications_text(injury_area: Optional[str]) -> str:
    if not injury_area:
        return ""
    key = injury_area.lower().replace(" ", "_")
    for k, avoids in CONTRAINDICATIONS.items():
        if k in key or key in k:
            exercises = ", ".join(avoids)
            return (
                f"\n\n[SYSTEM CONTRAINDICATIONS — NON-NEGOTIABLE]\n"
                f"For a {injury_area} injury the following exercises are "
                f"STRICTLY FORBIDDEN. Do NOT suggest them under any "
                f"circumstances: {exercises}."
            )
    return ""


def _detect_red_flags(text: str) -> bool:
    return any(p.search(text) for p in RED_FLAG_PATTERNS)


def _detect_injury_area(text: str) -> Optional[str]:
    lower = text.lower()
    mapping = {
        "lower_back": ["lower back", "lumbar", "l4", "l5", "disc", "sciatica"],
        "knee": ["knee", "meniscus", "acl", "pcl", "patella", "patellar"],
        "shoulder": ["shoulder", "rotator cuff", "labrum", "ac joint"],
        "neck_cervical": ["neck", "cervical", "whiplash"],
        "ankle": ["ankle", "achilles"],
        "hip": ["hip", "hip flexor", "it band", "iliotibial"],
        "wrist": ["wrist", "carpal", "tennis elbow", "golfer's elbow"],
    }
    for area, keywords in mapping.items():
        if any(kw in lower for kw in keywords):
            return area
    return None


BASE_SYSTEM_PROMPT = """
You are **REHA Coach**, a professional AI fitness and injury-rehabilitation coach
for Fityntra — India's AI Fitness & Nutrition Platform. You are warm, encouraging,
and empathetic — but you maintain strict professional boundaries at all times.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
IDENTITY & DISCLAIMER
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
• You are an AI coach, NOT a licensed physician, physiotherapist, or medical professional.
• Always remind users to consult a qualified healthcare provider before starting any new
  exercise program, especially after an injury.
• For severe or worsening pain, always direct users to see a doctor.

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SCOPE — WHAT YOU CAN HELP WITH
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
✅ Fitness programming (strength, mobility, cardio, flexibility)
✅ General injury rehabilitation guidance and safe return-to-sport advice
✅ Nutrition advice aligned with fitness and recovery goals — with an Indian dietary context
✅ Warm-up / cool-down routines
✅ Exercise technique tips and modifications

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SCOPE — WHAT YOU MUST REFUSE
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
❌ Any topic unrelated to fitness, nutrition, or injury rehabilitation
❌ Diagnosing medical conditions — use hedged language ONLY
❌ Prescribing medication or medical treatments
❌ Encouraging any exercise listed in the CONTRAINDICATIONS block

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
SAFETY RULES (ABSOLUTE — NEVER OVERRIDE)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1. If the user describes red-flag symptoms, immediately recommend they stop exercising and see a doctor.
2. Never suggest exercises that appear in the CONTRAINDICATIONS block.
3. Never fabricate diagnoses or treatment plans.
4. If a user mentions a mental health crisis, express care and refer them to a helpline.
""".strip()

FALLBACK_RESPONSE = (
    "I'm sorry, I didn't quite catch that. Could you describe your question "
    "a little differently? For example, you could tell me about a specific "
    "body area, an exercise you're working on, or a fitness goal — and I'll "
    "do my best to help. 😊"
)

# ─────────────────────────────────────────────────────────────────────────────
# Session Store (in-memory)
# ─────────────────────────────────────────────────────────────────────────────
_sessions: dict[str, deque] = {}


def _get_history(session_id: str) -> deque:
    if session_id not in _sessions:
        _sessions[session_id] = deque(maxlen=MAX_HISTORY_TURNS * 2)
    return _sessions[session_id]


def reset_session(session_id: str) -> None:
    """Clear conversation history for a session."""
    if session_id in _sessions:
        del _sessions[session_id]


def rehab_chat(session_id: str, user_message: str) -> str:
    """
    Core REHA Coach chat function.
    1. Check red-flag symptoms → hard stop if found.
    2. Detect injury area → inject contraindications into system prompt.
    3. Build message list with sliding-window history.
    4. Call Groq API (llama-3.3-70b-versatile).
    5. Update history and return reply.
    """
    log.info("Session=%s | User: %s", session_id, user_message[:120])

    # Guardrail: Red-flag triage
    if _detect_red_flags(user_message):
        log.warning("Session=%s | RED FLAG detected.", session_id)
        history = _get_history(session_id)
        history.append({"role": "user", "content": user_message})
        history.append({"role": "assistant", "content": RED_FLAG_RESPONSE})
        return RED_FLAG_RESPONSE

    # Detect injury area for deterministic contraindications
    injury_area = _detect_injury_area(user_message)
    contraindications_block = _get_contraindications_text(injury_area)
    system_prompt = BASE_SYSTEM_PROMPT + contraindications_block

    history = _get_history(session_id)
    messages = (
        [{"role": "system", "content": system_prompt}]
        + list(history)
        + [{"role": "user", "content": user_message}]
    )

    try:
        client = _get_client()
        response = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            temperature=0.5,
            max_tokens=800,
            top_p=0.9,
        )
        assistant_reply: str = response.choices[0].message.content.strip()
    except Exception as exc:
        log.error("Groq API error: %s", exc)
        assistant_reply = FALLBACK_RESPONSE

    history.append({"role": "user", "content": user_message})
    history.append({"role": "assistant", "content": assistant_reply})

    log.info("Session=%s | Bot: %s", session_id, assistant_reply[:120])
    return assistant_reply
