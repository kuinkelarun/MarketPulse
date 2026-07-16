"""
VectorStore
───────────
Wraps ChromaDB with:
  • Smart cache lookup — returns hit only if similarity >= threshold
  • Metadata-rich storage — every chunk carries timestamp, confidence, source
  • Stale-data signalling — exposes age so the critique node can decide freshness
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Optional

from langchain_community.vectorstores import Chroma
from langchain_openai import AzureOpenAIEmbeddings, OpenAIEmbeddings

from config import (
    AZURE_OPENAI_API_KEY,
    AZURE_OPENAI_API_VERSION,
    AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
    AZURE_OPENAI_ENDPOINT,
    CACHE_MAX_AGE_HOURS,
    CACHE_SIMILARITY_THRESHOLD,
    CHROMA_COLLECTION,
    CHROMA_PERSIST_DIR,
    EMBEDDING_PROVIDER,
    LLM_PROVIDER,
    OPENAI_EMBEDDING_MODEL,
    OPENAI_API_KEY,
)


class VectorStore:
    """
    Persistent ChromaDB wrapper with smart expiry logic.

    Cache hit criteria (both must pass):
      1. Cosine similarity >= CACHE_SIMILARITY_THRESHOLD
      2. Critique node hasn't flagged the data as stale (age check is advisory,
         final decision belongs to the critique prompt)
    """

    def __init__(self) -> None:
        self._embeddings = None
        self._db = None
        self._disabled_reason = ""
        self._embedding_provider = ""

        try:
            provider = EMBEDDING_PROVIDER
            if provider == "auto":
                provider = "azure_openai" if LLM_PROVIDER == "azure_openai" else "openai"
            if provider == "azure":
                provider = "azure_openai"

            self._embedding_provider = provider

            if provider == "azure_openai":
                if not (AZURE_OPENAI_API_KEY and AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_EMBEDDING_DEPLOYMENT):
                    self._disabled_reason = (
                        "Vector cache disabled: Azure OpenAI embedding settings are incomplete. "
                        "Set AZURE_OPENAI_API_KEY, AZURE_OPENAI_ENDPOINT, and AZURE_OPENAI_EMBEDDING_DEPLOYMENT."
                    )
                    print(f"[VectorStore] {self._disabled_reason}")
                    return
                self._embeddings = AzureOpenAIEmbeddings(
                    azure_deployment=AZURE_OPENAI_EMBEDDING_DEPLOYMENT,
                    azure_endpoint=AZURE_OPENAI_ENDPOINT,
                    api_key=AZURE_OPENAI_API_KEY,
                    api_version=AZURE_OPENAI_API_VERSION,
                )
            elif provider == "openai":
                if not OPENAI_API_KEY:
                    self._disabled_reason = (
                        "Vector cache disabled: OPENAI_API_KEY is not set for embeddings."
                    )
                    print(f"[VectorStore] {self._disabled_reason}")
                    return
                self._embeddings = OpenAIEmbeddings(
                    model=OPENAI_EMBEDDING_MODEL,
                    openai_api_key=OPENAI_API_KEY,
                )
            else:
                self._disabled_reason = (
                    f"Vector cache disabled: unsupported EMBEDDING_PROVIDER '{provider}'. "
                    "Use auto, openai, or azure_openai."
                )
                print(f"[VectorStore] {self._disabled_reason}")
                return

            self._db = Chroma(
                collection_name=CHROMA_COLLECTION,
                embedding_function=self._embeddings,
                persist_directory=CHROMA_PERSIST_DIR,
            )
        except Exception as exc:
            self._db = None
            self._disabled_reason = f"Vector cache disabled: failed to initialize embeddings/Chroma ({exc})."
            print(f"[VectorStore] {self._disabled_reason}")

    # ── Lookup ─────────────────────────────────────────────

    def lookup(self, query: str, k: int = 2) -> CacheLookupResult:
        """
        Searches for semantically similar cached documents.

        Returns a CacheLookupResult with:
          • hit         – True if best score >= threshold
          • docs        – list of text chunks
          • score       – best cosine similarity (0–1)
          • age_hours   – how old the best matching doc is
          • metadata    – list of metadata dicts per doc
        """
        if self._db is None:
            return CacheLookupResult(hit=False, docs=[], score=0.0, age_hours=0.0, metadata=[])

        try:
            results = self._db.similarity_search_with_relevance_scores(query, k=k)
        except Exception:
            # Empty DB or connection issue — treat as miss
            return CacheLookupResult(hit=False, docs=[], score=0.0, age_hours=0.0, metadata=[])

        if not results:
            return CacheLookupResult(hit=False, docs=[], score=0.0, age_hours=0.0, metadata=[])

        best_score = max(score for _, score in results)
        metadatas  = [doc.metadata for doc, _ in results]
        # Report is stored in metadata; page_content holds the task query (for embedding only)
        docs       = [m.get("report") or doc.page_content for doc, m in zip(
                          [d for d, _ in results], metadatas)]

        # Calculate age of the best matching document
        age_hours = self._calc_age_hours(metadatas[0].get("timestamp", ""))

        hit = best_score >= CACHE_SIMILARITY_THRESHOLD

        return CacheLookupResult(
            hit=hit,
            docs=docs,
            score=round(best_score, 4),
            age_hours=round(age_hours, 2),
            metadata=metadatas,
        )

    # ── Store ──────────────────────────────────────────────

    def store(
        self,
        texts: list[str],
        source: str,
        task: str,
        confidence_score: float = 1.0,
        llm_used: str = "",
    ) -> None:
        """
        Saves text chunks to ChromaDB with rich metadata for future smart lookup.

        The task string is embedded (not the report content) so that future
        queries — which are also short strings — score high on similarity.
        The full report is stored in metadata for retrieval.
        """
        if self._db is None:
            return

        now = datetime.now(timezone.utc).isoformat()
        metadatas = [
            {
                "source":           source,
                "task":             task[:500],
                "report":           text,           # full report stored here, retrieved on cache hit
                "timestamp":        now,
                "confidence_score": confidence_score,
                "llm_used":         llm_used,
                "doc_id":           str(uuid.uuid4()),
            }
            for text in texts
        ]
        # Embed the task query (not the report) so query-to-query similarity scores correctly.
        # page_content is just a placeholder; the report is retrieved from metadata.
        self._db.add_texts(texts=[task[:500]] * len(texts), metadatas=metadatas)

    # ── Cache management ───────────────────────────────────

    def clear(self) -> int:
        """
        Deletes all documents from the collection.
        Returns the count of deleted documents.
        """
        if self._db is None:
            return 0

        collection = self._db._collection
        all_ids = collection.get()["ids"]
        if all_ids:
            collection.delete(ids=all_ids)
        return len(all_ids)

    def collection_stats(self) -> dict:
        """Returns basic stats about the cached collection."""
        if self._db is None:
            return {
                "total_docs": 0,
                "oldest": None,
                "newest": None,
                "cache_enabled": False,
                "embedding_provider": self._embedding_provider,
                "reason": self._disabled_reason,
            }

        collection = self._db._collection
        data = collection.get(include=["metadatas"])
        count = len(data["ids"])
        timestamps = [
            m.get("timestamp", "") for m in (data["metadatas"] or []) if m
        ]
        oldest = min(timestamps) if timestamps else None
        newest = max(timestamps) if timestamps else None
        return {
            "total_docs": count,
            "oldest": oldest,
            "newest": newest,
            "cache_enabled": True,
            "embedding_provider": self._embedding_provider,
            "reason": "",
        }

    # ── Helpers ────────────────────────────────────────────

    @staticmethod
    def _calc_age_hours(timestamp_str: str) -> float:
        if not timestamp_str:
            return 0.0
        try:
            stored = datetime.fromisoformat(timestamp_str)
            now    = datetime.now(timezone.utc)
            delta  = now - stored
            return delta.total_seconds() / 3600
        except ValueError:
            return 0.0


class CacheLookupResult:
    """Simple value object returned by VectorStore.lookup()."""

    def __init__(
        self,
        hit: bool,
        docs: list[str],
        score: float,
        age_hours: float,
        metadata: list[dict],
    ) -> None:
        self.hit       = hit
        self.docs      = docs
        self.score     = score
        self.age_hours = age_hours
        self.metadata  = metadata

    def __repr__(self) -> str:
        return (
            f"CacheLookupResult(hit={self.hit}, score={self.score}, "
            f"age_hours={self.age_hours}, docs={len(self.docs)})"
        )
