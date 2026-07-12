"""Central configuration: absolute paths and environment, so tools work
regardless of the current working directory (see instructions on paths)."""
import os
from pathlib import Path

# Project root = the folder containing agentic/, data/, notebooks
PROJECT_ROOT = Path(__file__).resolve().parents[1]

CORE_DB_PATH = PROJECT_ROOT / "data" / "core" / "udahub.db"
EXTERNAL_DB_PATH = PROJECT_ROOT / "data" / "external" / "cultpass.db"
LOGS_DIR = PROJECT_ROOT / "data" / "core" / "logs"

CORE_DB_URL = f"sqlite:///{CORE_DB_PATH}"
EXTERNAL_DB_URL = f"sqlite:///{EXTERNAL_DB_PATH}"

DEFAULT_ACCOUNT_ID = "cultpass"

# Knowledge retrieval confidence threshold: below this, escalate
KNOWLEDGE_CONFIDENCE_THRESHOLD = 0.45
# Classification confidence threshold: below this, escalate
CLASSIFICATION_CONFIDENCE_THRESHOLD = 0.4


def get_llm(temperature: float = 0.0):
    """Shared ChatOpenAI factory configured for the Vocareum proxy."""
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=os.getenv("UDAHUB_MODEL", "gpt-4o-mini"),
        temperature=temperature,
        base_url=os.getenv("OPENAI_BASE_URL", "https://openai.vocareum.com/v1"),
        api_key=os.getenv("VOCAREUM_API_KEY") or os.getenv("OPENAI_API_KEY"),
    )
