import sys
import io
from loguru import logger

# Remove default handler
logger.remove()

# Wrap stdout in UTF-8 to avoid Windows cp1252 emoji crashes
safe_stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

# Console logger — pretty coloured output
logger.add(
    safe_stdout,
    colorize=True,
    format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan> -- <level>{message}</level>",
    level="DEBUG",
)

# File logger — rotating daily logs
logger.add(
    "logs/fityntra.log",
    rotation="1 day",
    retention="7 days",
    compression="zip",
    level="INFO",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function} -- {message}",
)
