
import os
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
DATABASE_PATH = DATA_DIR / "chatbot.db"


# Ollama configuration
OLLAMA_BASE_URL = os.getenv(
    "OLLAMA_BASE_URL",
    "http://localhost:11434",
).rstrip("/")

OLLAMA_MODEL = os.getenv(
    "OLLAMA_MODEL",
    "qwen3.5:0.8b",
)

OLLAMA_CHAT_ENDPOINT = f"{OLLAMA_BASE_URL}/api/chat"
OLLAMA_GENERATE_ENDPOINT = f"{OLLAMA_BASE_URL}/api/generate"

OLLAMA_TIMEOUT = 300
OLLAMA_KEEP_ALIVE = "5m"


# Model parameters
MODEL_TEMPERATURE = 0.7
MODEL_MAX_TOKENS = 2048
MODEL_CONTEXT_WINDOW = 4096


# Chat configuration
MAX_HISTORY_MESSAGES = 20
DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful personal learning AI assistant. "
    "Help the user learn programming, artificial intelligence, "
    "data science, and related technical subjects. "
    "Be concise and precise. Follow the requested format and length. "
    "Use examples only when useful. Keep technical terms in their original form."
)


# Application configuration
APP_TITLE = "Personal Learning AI Assistant"
APP_ICON = "🤖"

DATA_DIR.mkdir(parents=True, exist_ok=True)
