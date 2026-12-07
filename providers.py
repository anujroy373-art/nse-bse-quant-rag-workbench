"""Pooled Ollama REST client and optional Hugging Face hosted chat provider."""
from __future__ import annotations

import logging

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from config import settings

logger = logging.getLogger(__name__)


class ModelError(RuntimeError):
    pass


def _build_session() -> requests.Session:
    session = requests.Session()
    retry = Retry(
        total=2,
        backoff_factor=0.5,
        status_forcelist=(429, 500, 502, 503, 504),
        allowed_methods=("POST", "GET"),
    )
    adapter = HTTPAdapter(max_retries=retry, pool_connections=8, pool_maxsize=16)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session


class Ollama:
    def __init__(
        self,
        url: str | None = None,
        chat_model: str | None = None,
        embed_model: str | None = None,
    ):
        self.url = (url or settings.ollama_url).rstrip("/")
        self.chat_model = chat_model or settings.ollama_chat_model
        self.embed_model = embed_model or settings.ollama_embed_model
        self.session = _build_session()

    def _post(self, path: str, body: dict, timeout: int = 180) -> dict:
        endpoint = f"{self.url}{path}"
        try:
            res = self.session.post(endpoint, json=body, timeout=timeout)
            res.raise_for_status()
            return res.json()
        except requests.RequestException as exc:
            logger.warning("Ollama HTTP request failed (%s): %s", endpoint, exc)
            raise ModelError(
                "Ollama request failed. Ensure Ollama is running and the models are pulled. "
                f"Endpoint: {endpoint}. Cause: {exc}"
            ) from exc
        except ValueError as exc:
            raise ModelError("Ollama returned invalid JSON.") from exc

    def chat(self, messages: list[dict[str, str]]) -> str:
        result = self._post(
            "/api/chat",
            {
                "model": self.chat_model,
                "messages": messages,
                "stream": False,
                "options": {"temperature": 0.1},
            },
            timeout=240,
        )
        value = result.get("message", {}).get("content", "").strip()
        if not value:
            raise ModelError("Ollama returned an empty response.")
        return value

    def embed(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        result = self._post(
            "/api/embed",
            {"model": self.embed_model, "input": texts},
            timeout=240,
        )
        vectors = result.get("embeddings", [])
        if len(vectors) != len(texts) or not all(isinstance(vec, list) and vec for vec in vectors):
            raise ModelError("Ollama embedding API returned missing or malformed vectors.")
        return vectors


def chat_with_llm(messages: list[dict[str, str]], provider: str = "ollama") -> str:
    if provider == "ollama":
        return Ollama().chat(messages)
    if provider != "huggingface":
        raise ModelError(f"Unknown LLM provider: {provider}")
    if not settings.hf_token:
        raise ModelError("Add HF_TOKEN to .env to use Hugging Face hosted chat.")
    try:
        from huggingface_hub import InferenceClient

        client = InferenceClient(api_key=settings.hf_token)
        response = client.chat.completions.create(
            model=settings.hf_model,
            messages=messages,
            temperature=0.1,
            max_tokens=650,
        )
        content = response.choices[0].message.content
        if not content:
            raise ModelError("The Hugging Face endpoint returned no text.")
        return content.strip()
    except ModelError:
        raise
    except Exception as exc:
        logger.warning("Hugging Face inference failed: %s", exc)
        raise ModelError(
            "Hugging Face inference failed. Check token permissions, provider credits, "
            f"and model availability. Cause: {exc}"
        ) from exc
