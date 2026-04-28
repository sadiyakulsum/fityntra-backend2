"""
Streak Service
--------------
Handles daily streak logic for the Fityntra gamification system.
"""
from datetime import datetime, date, timedelta
from sqlalchemy.orm import Session
from app.models import Streak, User
from app.schemas import StreakResponse, StreakUpdateResponse
from fastapi import HTTPException


def get_or_create_streak(user_id: str, db: Session) -> Streak:
    streak = db.query(Streak).filter(Streak.user_id == user_id).first()
    if not streak:
        # Verify user exists
        user = db.query(User).filter(User.id == user_id).first()
        if not user:
            raise HTTPException(status_code=404, detail="User not found")
        streak = Streak(user_id=user_id)
        db.add(streak)
        db.commit()
        db.refresh(streak)
    return streak


def get_streak(user_id: str, db: Session) -> StreakResponse:
    streak = get_or_create_streak(user_id, db)
    return StreakResponse(
        user_id=user_id,
        current_streak=streak.current_streak,
        longest_streak=streak.longest_streak,
        total_days_active=streak.total_days_active,
        last_active_date=streak.last_active_date,
    )


def update_streak(user_id: str, db: Session) -> StreakUpdateResponse:
    """
    Called when a user completes any daily activity (logs food, completes workout, etc.)
    Updates current streak, longest streak, and total active days.
    """
    streak = get_or_create_streak(user_id, db)
    today = date.today()
    last_active = streak.last_active_date.date() if streak.last_active_date else None

    if last_active == today:
        return StreakUpdateResponse(
            user_id=user_id,
            current_streak=streak.current_streak,
            message="Already checked in today! Keep it up 🔥",
        )

    if last_active == today - timedelta(days=1):
        # Continued streak
        streak.current_streak += 1
        message = f"Streak extended to {streak.current_streak} days! 🔥"
    else:
        # Streak broken or first day
        streak.current_streak = 1
        message = "Streak started! Day 1 — let's go! 💪" if last_active is None else "Streak reset. Day 1 again — you got this! 💪"

    streak.last_active_date = datetime.utcnow()
    streak.total_days_active += 1
    streak.longest_streak = max(streak.longest_streak, streak.current_streak)

    db.commit()
    db.refresh(streak)

    return StreakUpdateResponse(
        user_id=user_id,
        current_streak=streak.current_streak,
        message=message,
    )
