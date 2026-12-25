"""Native local Ollama HTTP client optimized for 8 GB Apple Silicon unified memory."""

from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any, Literal

import httpx

logger = logging.getLogger(__name__)

IntentType = Literal["entity_explore", "semantic_search", "shortest_path"]

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)
_JSON_OBJECT_RE = re.compile(r"\{.*\}", flags=re.DOTALL)


class OllamaUnavailableError(RuntimeError):
    """Raised when the local Ollama daemon cannot be reached."""


class OllamaModelError(RuntimeError):
    """Raised when the requested model is missing or returns an invalid payload."""


@dataclass(slots=True)
class QueryPlan:
    """Structured extraction plan derived from a natural-language user question."""

    intent: IntentType = "entity_explore"
    entities: list[str] = field(default_factory=list)
    genre: str | None = None
    min_year: int | None = None
    max_year: int | None = None
    semantic_query: str = ""


_EXTRACTION_SYSTEM_PROMPT = """\
You are a strict JSON query planner for a movie Knowledge Graph (IMDb + TMDB).
Extract structured parameters from the user's question and return ONLY valid JSON matching this schema:
{
  "intent": "entity_explore" | "semantic_search" | "shortest_path",
  "entities": ["exact person, movie, or franchise names mentioned"],
  "genre": "optional single genre like Sci-Fi, Thriller, Drama, Action or null",
  "min_year": optional integer start year or null,
  "max_year": optional integer end year or null,
  "semantic_query": "short thematic description for plot vector search"
}

Rules:
- Use "shortest_path" ONLY when the user asks how two people or movies are connected (e.g., Six Degrees). Put both names in "entities".
- Use "semantic_search" when the user describes themes, moods, or plots without naming a specific person/movie (e.g., "movies about dreams or memory").
- Use "entity_explore" when the user asks about specific directors, actors, composers, movies, sequels, or collaborators.
- Keep "entities" clean (no possessives like "'s").
- Output ONLY JSON. No prose, no markdown fences.
"""


class OllamaClient:
    """Synchronous streaming and embedding client for native Ollama."""

    def __init__(
        self,
        base_url: str,
        chat_model: str,
        embed_model: str,
        num_ctx: int = 4096,
        timeout: float = 120.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.chat_model = chat_model
        self.embed_model = embed_model
        self.num_ctx = num_ctx
        self.timeout = timeout
        self._client = httpx.Client(
            base_url=self.base_url,
            timeout=httpx.Timeout(timeout=timeout, connect=5.0),
        )

    def close(self) -> None:
        """Close the underlying HTTP connection pool."""
        self._client.close()

    def health_check(self) -> tuple[bool, str]:
        """Verify Ollama is running and check availability of configured models."""
        try:
            response = self._client.get("/api/tags", timeout=4.0)
            response.raise_for_status()
            payload = response.json()
        except httpx.HTTPError as exc:
            logger.warning("Ollama health check failed: %s", exc)
            return (
                False,
                f"Cannot reach Ollama at {self.base_url}. Ensure the native Ollama app is running.",
            )

        installed = {m.get("name", "") for m in payload.get("models", [])}
        missing = [
            model
            for model in (self.chat_model, self.embed_model)
            if not any(
                name == model or name.startswith(f"{model}:")
                for name in installed
            )
        ]
        if missing:
            return (
                False,
                f"Ollama online, but missing model(s): {', '.join(missing)}. "
                f"Run: ollama pull {' && ollama pull '.join(missing)}",
            )
        return True, f"Ollama online ({self.chat_model})"

    def embed(self, text: str) -> list[float]:
        """Generate a single vector embedding using the configured embedding model."""
        vectors = self.embed_batch([text])
        return vectors[0]

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Generate embeddings for a batch of texts using Ollama /api/embed."""
        if not texts:
            return []
        try:
            response = self._client.post(
                "/api/embed",
                json={
                    "model": self.embed_model,
                    "input": texts,
                    "options": {"num_ctx": min(self.num_ctx, 2048)},
                },
            )
            if response.status_code == 404:
                return [self._embed_legacy(text) for text in texts]
            response.raise_for_status()
            data = response.json()
            embeddings = data.get("embeddings")
            if not embeddings or len(embeddings) != len(texts):
                raise OllamaModelError("Ollama returned an unexpected embeddings payload.")
            return embeddings
        except httpx.ConnectError as exc:
            raise OllamaUnavailableError(
                f"Ollama is offline at {self.base_url}. Start the native Ollama app."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise OllamaModelError(
                f"Ollama embedding error ({exc.response.status_code}): {exc.response.text}"
            ) from exc

    def _embed_legacy(self, text: str) -> list[float]:
        """Fallback for older Ollama versions exposing /api/embeddings."""
        response = self._client.post(
            "/api/embeddings",
            json={"model": self.embed_model, "prompt": text},
        )
        response.raise_for_status()
        vector = response.json().get("embedding")
        if not vector:
            raise OllamaModelError("Legacy Ollama /api/embeddings returned empty vector.")
        return vector

    def extract_query_plan(self, question: str) -> QueryPlan:
        """Extract entities, filters, and intent using low-temperature JSON generation."""
        payload: dict[str, Any] = {
            "model": self.chat_model,
            "stream": False,
            "format": "json",
            "think": False,
            "messages": [
                {"role": "system", "content": _EXTRACTION_SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
            "options": {
                "num_ctx": self.num_ctx,
                "temperature": 0.0,
            },
        }
        try:
            response = self._client.post("/api/chat", json=payload)
            if response.status_code == 400 and "think" in response.text.lower():
                payload.pop("think", None)
                response = self._client.post("/api/chat", json=payload)
            response.raise_for_status()
            raw_content = response.json().get("message", {}).get("content", "")
        except httpx.ConnectError as exc:
            raise OllamaUnavailableError(
                f"Ollama is offline at {self.base_url}. Start the native Ollama app."
            ) from exc
        except httpx.HTTPError as exc:
            logger.warning("Query plan extraction failed, falling back to semantic search: %s", exc)
            return QueryPlan(intent="semantic_search", semantic_query=question)

        return self._parse_query_plan(raw_content, fallback_question=question)

    def _parse_query_plan(self, raw_content: str, fallback_question: str) -> QueryPlan:
        """Safely parse LLM JSON output into a QueryPlan."""
        cleaned = _THINK_BLOCK_RE.sub("", raw_content).strip()
        match = _JSON_OBJECT_RE.search(cleaned)
        if not match:
            return QueryPlan(intent="semantic_search", semantic_query=fallback_question)

        try:
            parsed = json.loads(match.group(0))
        except json.JSONDecodeError:
            logger.warning("Failed to decode planner JSON: %s", cleaned[:200])
            return QueryPlan(intent="semantic_search", semantic_query=fallback_question)

        intent_raw = str(parsed.get("intent", "entity_explore")).strip().lower()
        intent: IntentType = (
            intent_raw  # type: ignore[assignment]
            if intent_raw in ("entity_explore", "semantic_search", "shortest_path")
            else "entity_explore"
        )

        raw_entities = parsed.get("entities") or []
        entities = [
            str(e).strip()
            for e in raw_entities
            if isinstance(e, str) and len(e.strip()) >= 2
        ]

        genre_val = parsed.get("genre")
        genre = str(genre_val).strip() if isinstance(genre_val, str) and genre_val.strip() else None

        min_year = _safe_int(parsed.get("min_year"))
        max_year = _safe_int(parsed.get("max_year"))
        semantic_query = str(parsed.get("semantic_query") or fallback_question).strip()

        if intent == "shortest_path" and len(entities) < 2:
            intent = "entity_explore" if entities else "semantic_search"
        if intent == "entity_explore" and not entities:
            intent = "semantic_search"

        return QueryPlan(
            intent=intent,
            entities=entities,
            genre=genre,
            min_year=min_year,
            max_year=max_year,
            semantic_query=semantic_query,
        )

    def stream_chat(
        self,
        messages: list[dict[str, str]],
        temperature: float = 0.2,
    ) -> Iterator[str]:
        """Stream grounded response tokens from Ollama with strict num_ctx capping."""
        payload: dict[str, Any] = {
            "model": self.chat_model,
            "stream": True,
            "think": False,
            "messages": messages,
            "options": {
                "num_ctx": self.num_ctx,
                "temperature": temperature,
            },
        }
        try:
            with self._client.stream("POST", "/api/chat", json=payload) as response:
                if response.status_code == 400:
                    payload.pop("think", None)
                    yield from self._stream_chat_inner(payload)
                    return
                response.raise_for_status()
                yield from self._iter_ndjson_tokens(response)
        except httpx.ConnectError as exc:
            raise OllamaUnavailableError(
                f"Ollama is offline at {self.base_url}. Launch Ollama and retry."
            ) from exc
        except httpx.HTTPStatusError as exc:
            raise OllamaModelError(
                f"Ollama chat failed ({exc.response.status_code}): {exc.response.text}"
            ) from exc

    def _stream_chat_inner(self, payload: dict[str, Any]) -> Iterator[str]:
        with self._client.stream("POST", "/api/chat", json=payload) as response:
            response.raise_for_status()
            yield from self._iter_ndjson_tokens(response)

    @staticmethod
    def _iter_ndjson_tokens(response: httpx.Response) -> Iterator[str]:
        inside_think = False
        for line in response.iter_lines():
            if not line:
                continue
            try:
                chunk = json.loads(line)
            except json.JSONDecodeError:
                continue
            token = chunk.get("message", {}).get("content", "")
            if not token:
                continue
            if "<think>" in token:
                inside_think = True
                token = token.split("<think>", 1)[0]
            if "</think>" in token:
                inside_think = False
                token = token.split("</think>", 1)[1]
            if not inside_think and token:
                yield token


def _safe_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None
