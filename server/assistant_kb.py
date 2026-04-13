from __future__ import annotations

import hashlib
import importlib.util
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

from assistant_auth import AssistantAuthStore

SUPPORTED_TEXT_EXTENSIONS = {".txt", ".md", ".markdown"}
SUPPORTED_EXTENSIONS = SUPPORTED_TEXT_EXTENSIONS | {".pdf"}


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_whitespace(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _markdown_to_text(markdown: str) -> str:
    text = markdown
    text = re.sub(r"```[\s\S]*?```", " ", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"!\[[^\]]*\]\([^)]+\)", " ", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"(?m)^\s*#{1,6}\s*", "", text)
    text = re.sub(r"(?m)^\s*[-*+]\s+", "", text)
    text = re.sub(r"(?m)^\s*\d+\.\s+", "", text)
    text = re.sub(r"\*\*|__|\*|_", "", text)
    return _normalize_whitespace(text)


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


def _chunk_text(
    text: str,
    *,
    chunk_size_chars: int,
    chunk_overlap_chars: int,
    max_chunks: int,
) -> list[str]:
    if chunk_size_chars <= 0:
        raise ValueError("chunk_size_chars must be > 0")
    if chunk_overlap_chars < 0:
        raise ValueError("chunk_overlap_chars must be >= 0")
    if chunk_overlap_chars >= chunk_size_chars:
        raise ValueError("chunk_overlap_chars must be smaller than chunk_size_chars")
    if max_chunks <= 0:
        raise ValueError("max_chunks must be > 0")

    cleaned = _normalize_whitespace(text)
    if not cleaned:
        return []

    chunks: list[str] = []
    start = 0
    total = len(cleaned)
    while start < total and len(chunks) < max_chunks:
        end = min(total, start + chunk_size_chars)
        if end < total:
            split_at = cleaned.rfind("\n", start, end)
            if split_at <= start:
                split_at = cleaned.rfind(" ", start, end)
            if split_at > start:
                end = split_at

        piece = cleaned[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= total:
            break
        start = max(end - chunk_overlap_chars, start + 1)
    return chunks


class QwenEmbeddingProvider:
    def __init__(
        self,
        *,
        model_name: str,
        device: str,
        batch_size: int,
        max_length: int,
    ) -> None:
        self.model_name = model_name
        self.device = device.strip().lower()
        self.batch_size = max(1, batch_size)
        self.max_length = max(64, max_length)
        self._torch = None
        self._tokenizer = None
        self._model = None
        self._resolved_device = "cpu"

    @property
    def resolved_device(self) -> str:
        return self._resolved_device

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _lazy_load(self) -> None:
        if self._model is not None and self._tokenizer is not None and self._torch is not None:
            return

        try:
            import torch
            from transformers import AutoModel, AutoTokenizer
        except Exception as exc:
            raise RuntimeError(
                "Qwen embedding runtime dependencies missing (torch, transformers). "
                "Install them before using KB embeddings."
            ) from exc

        device = self.device
        if device in {"", "auto"}:
            if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
                device = "mps"
            else:
                device = "cpu"
        if device not in {"cpu", "mps"}:
            device = "cpu"

        tokenizer = AutoTokenizer.from_pretrained(self.model_name, trust_remote_code=True)
        model = AutoModel.from_pretrained(self.model_name, trust_remote_code=True)
        model.eval()
        model.to(device)

        self._torch = torch
        self._tokenizer = tokenizer
        self._model = model
        self._resolved_device = device

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        self._lazy_load()
        if not texts:
            return []

        torch = self._torch
        tokenizer = self._tokenizer
        model = self._model
        if torch is None or tokenizer is None or model is None:
            raise RuntimeError("embedding provider is not initialized")

        vectors: list[list[float]] = []
        for start in range(0, len(texts), self.batch_size):
            batch = texts[start : start + self.batch_size]
            encoded = tokenizer(
                batch,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            encoded = {k: v.to(self._resolved_device) for k, v in encoded.items()}
            with torch.no_grad():
                out = model(**encoded)
                hidden = out.last_hidden_state
                mask = encoded["attention_mask"].unsqueeze(-1).expand(hidden.size()).float()
                summed = (hidden * mask).sum(dim=1)
                denom = mask.sum(dim=1).clamp(min=1e-9)
                pooled = summed / denom
                pooled = torch.nn.functional.normalize(pooled, p=2, dim=1)
            vectors.extend(pooled.detach().cpu().tolist())
        return [[float(v) for v in vec] for vec in vectors]


@dataclass
class ParsedDocument:
    source_type: str
    source_name: str
    title: str
    text: str


class AssistantKB:
    def __init__(
        self,
        *,
        store: AssistantAuthStore,
        enabled: bool,
        embedding_model: str,
        embedding_device: str,
        embedding_batch_size: int,
        embedding_max_length: int,
        chunk_size_chars: int,
        chunk_overlap_chars: int,
        max_chunks_per_document: int,
        default_top_k: int,
        default_min_score: float,
    ) -> None:
        self.store = store
        self.enabled = bool(enabled)
        self.embedding_model = embedding_model
        self.chunk_size_chars = max(200, chunk_size_chars)
        self.chunk_overlap_chars = max(0, chunk_overlap_chars)
        self.max_chunks_per_document = max(1, max_chunks_per_document)
        self.default_top_k = max(1, default_top_k)
        self.default_min_score = float(default_min_score)
        self._embedder = QwenEmbeddingProvider(
            model_name=embedding_model,
            device=embedding_device,
            batch_size=max(1, embedding_batch_size),
            max_length=max(64, embedding_max_length),
        )

    def status(self, *, user_id: int) -> dict:
        counts = self.store.kb_counts(user_id=user_id)
        return {
            "enabled": self.enabled,
            "embedding_model": self.embedding_model,
            "embedding_loaded": self._embedder.loaded,
            "embedding_device": self._embedder.resolved_device,
            "dependencies": {
                "transformers": bool(importlib.util.find_spec("transformers")),
                "torch": bool(importlib.util.find_spec("torch")),
                "pypdf": bool(importlib.util.find_spec("pypdf")),
            },
            "documents": counts["documents"],
            "chunks": counts["chunks"],
        }

    def list_documents(self, *, user_id: int, limit: int = 200) -> list[dict]:
        return self.store.kb_list_documents(user_id=user_id, limit=limit)

    def delete_document(self, *, user_id: int, document_id: int) -> bool:
        return self.store.kb_delete_document(user_id=user_id, document_id=document_id)

    def ingest_text(
        self,
        *,
        user_id: int,
        title: str,
        text: str,
        source_name: str = "",
    ) -> dict:
        if not self.enabled:
            raise ValueError("knowledge base is disabled")
        clean_text = _normalize_whitespace(text)
        if not clean_text:
            raise ValueError("text is empty")
        clean_title = title.strip() or f"Text import {int(time.time())}"
        parsed = ParsedDocument(
            source_type="text",
            source_name=source_name.strip(),
            title=clean_title,
            text=clean_text,
        )
        return self._ingest_parsed(user_id=user_id, parsed=parsed)

    def ingest_document_bytes(
        self,
        *,
        user_id: int,
        filename: str,
        payload: bytes,
        title_override: str = "",
    ) -> dict:
        if not self.enabled:
            raise ValueError("knowledge base is disabled")
        if not payload:
            raise ValueError("file is empty")
        parsed = self._parse_document_bytes(filename=filename, payload=payload, title_override=title_override)
        return self._ingest_parsed(user_id=user_id, parsed=parsed)

    def _ingest_parsed(self, *, user_id: int, parsed: ParsedDocument) -> dict:
        chunks = _chunk_text(
            parsed.text,
            chunk_size_chars=self.chunk_size_chars,
            chunk_overlap_chars=self.chunk_overlap_chars,
            max_chunks=self.max_chunks_per_document,
        )
        if not chunks:
            raise ValueError("no chunks produced from content")
        embeddings = self._embedder.embed_texts(chunks)
        if len(embeddings) != len(chunks):
            raise RuntimeError("embedding count mismatch")
        token_estimates = [_estimate_tokens(chunk) for chunk in chunks]
        content_sha = _sha256_hex(parsed.text)

        result = self.store.kb_ingest_document(
            user_id=user_id,
            title=parsed.title,
            source_type=parsed.source_type,
            source_name=parsed.source_name,
            content_sha256=content_sha,
            chunks=chunks,
            embeddings=embeddings,
            token_estimates=token_estimates,
        )
        result.update(
            {
                "title": parsed.title,
                "source_type": parsed.source_type,
                "source_name": parsed.source_name,
            }
        )
        return result

    def search_user(
        self,
        *,
        user_id: int,
        query: str,
        top_k: Optional[int] = None,
        min_score: Optional[float] = None,
    ) -> list[dict]:
        if not self.enabled:
            return []
        clean_query = query.strip()
        if not clean_query:
            return []
        query_vec = self._embedder.embed_texts([clean_query])
        if not query_vec:
            return []
        return self.store.kb_search(
            user_id=user_id,
            query_embedding=query_vec[0],
            top_k=top_k if top_k is not None else self.default_top_k,
            min_score=min_score if min_score is not None else self.default_min_score,
        )

    @staticmethod
    def build_retrieved_knowledge_block(results: list[dict], *, max_chars: int = 6000) -> str:
        if not results:
            return ""
        lines: list[str] = [
            "Retrieved Knowledge (user-provided documents):",
            "Use these snippets when relevant; if irrelevant, ignore them.",
        ]
        total_chars = sum(len(line) for line in lines)
        for idx, item in enumerate(results, start=1):
            title = str(item.get("title") or "").strip() or "Untitled"
            source_name = str(item.get("source_name") or "").strip()
            score = float(item.get("score") or 0.0)
            snippet = str(item.get("content") or "").strip()
            meta = f"[{idx}] title={title}"
            if source_name:
                meta += f", source={source_name}"
            meta += f", score={score:.3f}"
            block = f"{meta}\n{snippet}"
            if total_chars + len(block) + 1 > max_chars:
                break
            lines.append(block)
            total_chars += len(block) + 1
        return "\n\n".join(lines).strip()

    def _parse_document_bytes(self, *, filename: str, payload: bytes, title_override: str) -> ParsedDocument:
        path = Path(filename)
        suffix = path.suffix.lower()
        source_name = path.name
        title = title_override.strip() or path.stem.strip() or f"Document {int(time.time())}"

        if suffix in SUPPORTED_TEXT_EXTENSIONS:
            text = payload.decode("utf-8", errors="replace")
            source_type = "markdown" if suffix in {".md", ".markdown"} else "text"
            if source_type == "markdown":
                text = _markdown_to_text(text)
            else:
                text = _normalize_whitespace(text)
            if not text:
                raise ValueError("document has no parseable text")
            return ParsedDocument(source_type=source_type, source_name=source_name, title=title, text=text)

        if suffix == ".pdf":
            try:
                from pypdf import PdfReader
            except Exception as exc:
                raise RuntimeError("PDF ingestion requires pypdf dependency") from exc

            import io

            reader = PdfReader(io.BytesIO(payload))
            pages: list[str] = []
            for page in reader.pages:
                extracted = page.extract_text() or ""
                if extracted.strip():
                    pages.append(extracted)
            text = _normalize_whitespace("\n\n".join(pages))
            if not text:
                raise ValueError("pdf has no extractable text")
            return ParsedDocument(source_type="pdf", source_name=source_name, title=title, text=text)

        allowed = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(f"unsupported file type '{suffix or '(none)'}'. Allowed: {allowed}")
