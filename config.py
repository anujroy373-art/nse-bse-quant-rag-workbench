"""Application configuration and centralized structured logging."""
from __future__ import annotations

from dataclasses import dataclass
import logging
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional in minimal test environments
    def load_dotenv(*_args, **_kwargs) -> bool:
        return False

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT / ".env")


def configure_logging(level: str | None = None) -> None:
    """Initialize root structured logging once."""
    if logging.getLogger().handlers:
        return
    resolved = (level or os.getenv("LOG_LEVEL", "INFO")).upper()
    logging.basicConfig(
        level=getattr(logging, resolved, logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )


@dataclass(frozen=True)
class Settings:
    ollama_url: str
    ollama_chat_model: str
    ollama_embed_model: str
    llm_provider: str
    hf_token: str
    hf_model: str
    api_key: str
    data_dir: Path

    @classmethod
    def from_env(cls, data_dir: Path | None = None) -> "Settings":
        target_dir = Path(data_dir) if data_dir is not None else ROOT / "data"
        target_dir.mkdir(parents=True, exist_ok=True)
        return cls(
            ollama_url=os.getenv("OLLAMA_URL", "http://127.0.0.1:11434"),
            ollama_chat_model=os.getenv("OLLAMA_CHAT_MODEL", "gemma3:4b"),
            ollama_embed_model=os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text"),
            llm_provider=os.getenv("LLM_PROVIDER", "ollama").strip().lower(),
            hf_token=os.getenv("HF_TOKEN", "").strip(),
            hf_model=os.getenv("HF_MODEL", "Qwen/Qwen2.5-7B-Instruct").strip(),
            api_key=os.getenv("API_KEY", "").strip(),
            data_dir=target_dir,
        )


settings = Settings.from_env()
