"""
Fityntra Backend — FastAPI Application Entry Point
"""
import os
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

from slowapi import Limiter, _rate_limit_exceeded_handler
from slowapi.util import get_remote_address
from slowapi.errors import RateLimitExceeded

from app.config import settings
from app.database import engine, Base
from app.utils.logger import logger
from app.routers import health, users, predict, food, streak, auth, rehab

# ── Limiter setup ────────────────────────────────────────────────────────────
limiter = Limiter(key_func=get_remote_address)


# ── Ensure logs directory exists ─────────────────────────────────────────────
os.makedirs("logs", exist_ok=True)


# ── Startup / Shutdown lifecycle ─────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Starting {settings.app_name} v{settings.app_version}")
    # Auto-create all tables on startup (dev mode)
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables created / verified")
    yield
    logger.info(f"Shutting down {settings.app_name}")


# ── App instance ─────────────────────────────────────────────────────────────
app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="""
## Fityntra — AI/ML-Driven Fitness & Nutrition Platform 🏋️

### Phase 1 — Backend Foundation (Current)
This API provides:
- **User management** — register and fetch user profiles
- **Diet prediction** — personalised Indian meal plans + macros (rule-based → ML in Phase 2)
- **Workout prediction** — injury-aware weekly workout plans (rule-based → ML in Phase 2)
- **Food logging** — track meals with macros
    - **Streaks** — gamification with daily streak tracking
- **REHA Coach** — Groq LLM-powered injury rehabilitation chatbot with clinical safety guardrails

### Upcoming Phases
- **Phase 2**: JWT authentication + frontend integration
- **Phase 3**: Supabase PostgreSQL migration
    """,
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)
from fastapi.middleware.cors import CORSMiddleware


# ── Limiter configuration ───────────────────────────────────────────────────
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# ── CORS (allow frontend to call) ────────────────────────────────────────────
# REFACTORED: Use secure dynamic origins from configuration instead of wildcards
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["*"],
)

# ── Routers ──────────────────────────────────────────────────────────────────
app.include_router(auth.router)
app.include_router(health.router)
app.include_router(users.router)
app.include_router(predict.router)
app.include_router(food.router)
app.include_router(streak.router)
app.include_router(rehab.router)

