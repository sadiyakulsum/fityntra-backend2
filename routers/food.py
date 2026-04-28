from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session
from typing import List
from app.database import get_db
from app.schemas import FoodLogCreate, FoodLogResponse
from app.models import FoodLog, User
from app.services.streak_service import update_streak
from app.utils.logger import logger

router = APIRouter(prefix="/log", tags=["Food Logging"])


@router.post("/food", response_model=FoodLogResponse, status_code=201)
def log_food(payload: FoodLogCreate, db: Session = Depends(get_db)):
    """
    Log a meal for a user.
    Also triggers a streak update (logging food counts as daily activity).
    """
    user = db.query(User).filter(User.id == payload.user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    entry = FoodLog(**payload.model_dump())
    db.add(entry)
    db.commit()
    db.refresh(entry)

    # Trigger streak update on food log
    update_streak(payload.user_id, db)

    logger.info(f"Food logged for user {payload.user_id}: {payload.food_name} ({payload.meal_type})")
    return entry


@router.get("/food/{user_id}", response_model=List[FoodLogResponse])
def get_food_logs(user_id: str, skip: int = 0, limit: int = 20, db: Session = Depends(get_db)):
    """Retrieve food logs for a user, paginated (default 20), ordered most recent first."""
    user = db.query(User).filter(User.id == user_id).first()
    if not user:
        raise HTTPException(status_code=404, detail="User not found")

    logs = (
        db.query(FoodLog)
        .filter(FoodLog.user_id == user_id)
        .order_by(FoodLog.logged_at.desc())
        .offset(skip)
        .limit(limit)
        .all()
    )
    return logs
