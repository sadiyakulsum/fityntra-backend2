from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from app.database import get_db
from app.schemas import StreakResponse, StreakUpdateResponse
from app.services.streak_service import get_streak, update_streak
from app.utils.logger import logger

router = APIRouter(prefix="/streak", tags=["Gamification - Streaks"])


@router.get("/{user_id}", response_model=StreakResponse)
def get_user_streak(user_id: str, db: Session = Depends(get_db)):
    """Get the current streak stats for a user."""
    logger.info(f"Fetching streak for user {user_id}")
    return get_streak(user_id, db)


@router.post("/{user_id}/checkin", response_model=StreakUpdateResponse)
def checkin(user_id: str, db: Session = Depends(get_db)):
    """
    Manually trigger a daily check-in for a user.
    Auto-called on food log and workout log — but can also be called directly.
    """
    logger.info(f"Manual streak check-in for user {user_id}")
    return update_streak(user_id, db)
