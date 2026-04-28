"""
app/routers/rehab.py
====================
REHA Coach — Groq LLM-powered fitness & injury rehabilitation chatbot endpoints.

Routes:
  POST /rehab/chat   — Send a message, receive an AI reply
  POST /rehab/reset  — Clear a session's conversation history
"""

import uuid
from datetime import datetime

from fastapi import APIRouter

from app.schemas import (
    RehabChatRequest, RehabChatResponse,
    RehabResetRequest, RehabResetResponse,
)
from app.services.rehab_service import rehab_chat, reset_session
from app.utils.logger import logger

router = APIRouter(prefix="/rehab", tags=["REHA Coach"])


@router.post("/chat", response_model=RehabChatResponse)
def reha_chat(request: RehabChatRequest):
    """
    ### REHA Coach — AI Injury & Rehab Chat

    Powered by **Groq llama-3.3-70b-versatile** with clinical safety guardrails:
    - 🚨 **Red-flag triage**: detects emergency symptoms and directs to doctor
    - 🚫 **Contraindication enforcement**: never suggests forbidden exercises for known injuries
    - 🔒 **Topic restriction**: fitness, nutrition, and rehab only
    - 🧠 **20-turn context window**: maintains coherent multi-turn conversations

    **Usage**: provide a `session_id` (string) to maintain conversation continuity.
    If omitted, a new session is automatically created.
    """
    session_id = (request.session_id or uuid.uuid4().hex).strip()
    logger.info(f"REHA chat → session={session_id}: '{request.message[:60]}'")

    reply = rehab_chat(session_id, request.message)

    return RehabChatResponse(
        session_id=session_id,
        reply=reply,
        timestamp=datetime.utcnow().isoformat(),
    )


@router.post("/reset", response_model=RehabResetResponse)
def reha_reset(request: RehabResetRequest):
    """
    ### Reset REHA Coach Session

    Clears all conversation history for the specified `session_id`.
    The next message will start a completely fresh conversation.
    """
    reset_session(request.session_id)
    logger.info(f"REHA session reset → session={request.session_id}")
    return RehabResetResponse(status="session reset", session_id=request.session_id)
