from __future__ import annotations

import base64
import hashlib
import hmac
import json
import math
import os
import re
import secrets
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

EMAIL_RE = re.compile(r"^[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}$")


def _now_ts() -> int:
    return int(time.time())


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode((data + padding).encode("ascii"))


def _sha256_hex(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _normalize_email(value: str) -> str:
    email = value.strip().lower()
    if not email:
        raise ValueError("email is required")
    if len(email) > 254:
        raise ValueError("email is too long")
    if not EMAIL_RE.match(email):
        raise ValueError("email format is invalid")
    return email


def _validate_password(value: str) -> str:
    password = value.strip()
    if len(password) < 8:
        raise ValueError("password must be at least 8 characters")
    if len(password) > 256:
        raise ValueError("password is too long")
    return password


def _hash_password(password: str, *, iterations: int = 210_000) -> str:
    salt = os.urandom(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return f"pbkdf2_sha256${iterations}${_b64url_encode(salt)}${_b64url_encode(digest)}"


def _verify_password(password: str, stored_hash: str) -> bool:
    try:
        algorithm, iter_raw, salt_raw, digest_raw = stored_hash.split("$", 3)
        if algorithm != "pbkdf2_sha256":
            return False
        iterations = int(iter_raw)
        salt = _b64url_decode(salt_raw)
        expected = _b64url_decode(digest_raw)
    except Exception:
        return False

    actual = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, iterations)
    return hmac.compare_digest(actual, expected)


@dataclass(frozen=True)
class AuthUser:
    id: int
    email: str


@dataclass(frozen=True)
class TokenBundle:
    access_token: str
    refresh_token: str
    token_type: str
    expires_in: int


class AssistantAuthStore:
    def __init__(
        self,
        *,
        db_path: Path,
        max_users: int,
        access_ttl_seconds: int,
        refresh_ttl_seconds: int,
        jwt_secret: str = "",
    ) -> None:
        if max_users <= 0:
            raise ValueError("max_users must be > 0")
        if access_ttl_seconds <= 30:
            raise ValueError("access token ttl is too short")
        if refresh_ttl_seconds <= access_ttl_seconds:
            raise ValueError("refresh token ttl must be greater than access token ttl")

        self.db_path = db_path
        self.max_users = max_users
        self.access_ttl_seconds = access_ttl_seconds
        self.refresh_ttl_seconds = refresh_ttl_seconds
        self.lock = threading.Lock()

        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.db_path.as_posix(), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys=ON")
        self.conn.execute("PRAGMA journal_mode=WAL")
        self._init_schema()
        self.jwt_secret = self._load_or_create_jwt_secret(jwt_secret.strip())
        self.cleanup_expired_refresh_tokens()

    def _init_schema(self) -> None:
        with self.lock:
            cur = self.conn.cursor()
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS users (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    email TEXT NOT NULL UNIQUE,
                    password_hash TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS refresh_tokens (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    token_hash TEXT NOT NULL UNIQUE,
                    expires_at INTEGER NOT NULL,
                    created_at INTEGER NOT NULL,
                    revoked_at INTEGER,
                    replaced_by_hash TEXT
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS messages (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
                    content TEXT NOT NULL,
                    created_at INTEGER NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS memory_items (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    mem_key TEXT NOT NULL,
                    mem_value TEXT NOT NULL,
                    updated_at INTEGER NOT NULL,
                    UNIQUE(user_id, mem_key)
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS app_config (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    updated_at INTEGER NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS kb_documents (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    title TEXT NOT NULL,
                    source_type TEXT NOT NULL,
                    source_name TEXT,
                    content_sha256 TEXT NOT NULL,
                    created_at INTEGER NOT NULL,
                    updated_at INTEGER NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS kb_chunks (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    document_id INTEGER NOT NULL REFERENCES kb_documents(id) ON DELETE CASCADE,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    chunk_index INTEGER NOT NULL,
                    content TEXT NOT NULL,
                    token_estimate INTEGER NOT NULL,
                    created_at INTEGER NOT NULL
                )
                """
            )
            cur.execute(
                """
                CREATE TABLE IF NOT EXISTS kb_chunk_vectors (
                    chunk_id INTEGER PRIMARY KEY REFERENCES kb_chunks(id) ON DELETE CASCADE,
                    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
                    embedding_json TEXT NOT NULL,
                    embedding_dim INTEGER NOT NULL,
                    created_at INTEGER NOT NULL
                )
                """
            )
            cur.execute("CREATE INDEX IF NOT EXISTS idx_messages_user_id ON messages(user_id, id DESC)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_refresh_tokens_user_id ON refresh_tokens(user_id)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_refresh_tokens_expires_at ON refresh_tokens(expires_at)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_kb_documents_user_id ON kb_documents(user_id, id DESC)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_kb_chunks_user_id ON kb_chunks(user_id, id DESC)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_kb_chunks_document_id ON kb_chunks(document_id, chunk_index)")
            cur.execute("CREATE INDEX IF NOT EXISTS idx_kb_vectors_user_id ON kb_chunk_vectors(user_id, chunk_id)")
            self.conn.commit()

    def _load_or_create_jwt_secret(self, override: str) -> str:
        if override:
            self._set_config("jwt_secret", override)
            return override

        existing = self._get_config("jwt_secret")
        if existing:
            return existing

        generated = secrets.token_urlsafe(48)
        self._set_config("jwt_secret", generated)
        return generated

    def _set_config(self, key: str, value: str) -> None:
        now = _now_ts()
        with self.lock:
            self.conn.execute(
                """
                INSERT INTO app_config(key, value, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value=excluded.value,
                    updated_at=excluded.updated_at
                """,
                (key, value, now),
            )
            self.conn.commit()

    def _get_config(self, key: str) -> Optional[str]:
        with self.lock:
            row = self.conn.execute("SELECT value FROM app_config WHERE key = ?", (key,)).fetchone()
        return str(row["value"]) if row else None

    def user_count(self) -> int:
        with self.lock:
            row = self.conn.execute("SELECT COUNT(*) AS c FROM users").fetchone()
        return int(row["c"]) if row else 0

    def signup_open(self) -> bool:
        return self.user_count() < self.max_users

    def get_user_by_id(self, user_id: int) -> Optional[AuthUser]:
        with self.lock:
            row = self.conn.execute("SELECT id, email FROM users WHERE id = ?", (user_id,)).fetchone()
        if not row:
            return None
        return AuthUser(id=int(row["id"]), email=str(row["email"]))

    def register_user(self, *, email: str, password: str) -> AuthUser:
        normalized_email = _normalize_email(email)
        validated_password = _validate_password(password)
        password_hash = _hash_password(validated_password)
        now = _now_ts()

        with self.lock:
            existing_count = self.conn.execute("SELECT COUNT(*) AS c FROM users").fetchone()
            if existing_count and int(existing_count["c"]) >= self.max_users:
                raise ValueError(f"user limit reached (max {self.max_users})")

            try:
                cur = self.conn.execute(
                    """
                    INSERT INTO users(email, password_hash, created_at, updated_at)
                    VALUES (?, ?, ?, ?)
                    """,
                    (normalized_email, password_hash, now, now),
                )
                self.conn.commit()
            except sqlite3.IntegrityError as exc:
                raise ValueError("email is already registered") from exc

        return AuthUser(id=int(cur.lastrowid), email=normalized_email)

    def authenticate_user(self, *, email: str, password: str) -> Optional[AuthUser]:
        try:
            normalized_email = _normalize_email(email)
        except ValueError:
            return None

        with self.lock:
            row = self.conn.execute(
                "SELECT id, email, password_hash FROM users WHERE email = ?",
                (normalized_email,),
            ).fetchone()

        if not row:
            return None
        if not _verify_password(password, str(row["password_hash"])):
            return None
        return AuthUser(id=int(row["id"]), email=str(row["email"]))

    def _encode_jwt(self, payload: dict) -> str:
        header = {"alg": "HS256", "typ": "JWT"}
        header_b64 = _b64url_encode(json.dumps(header, separators=(",", ":")).encode("utf-8"))
        payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        signing_input = f"{header_b64}.{payload_b64}"
        signature = hmac.new(
            self.jwt_secret.encode("utf-8"),
            signing_input.encode("utf-8"),
            hashlib.sha256,
        ).digest()
        signature_b64 = _b64url_encode(signature)
        return f"{signing_input}.{signature_b64}"

    def _decode_jwt(self, token: str) -> dict:
        try:
            header_b64, payload_b64, signature_b64 = token.split(".", 2)
        except ValueError as exc:
            raise ValueError("invalid token format") from exc

        signing_input = f"{header_b64}.{payload_b64}"
        expected_signature = hmac.new(
            self.jwt_secret.encode("utf-8"),
            signing_input.encode("utf-8"),
            hashlib.sha256,
        ).digest()
        provided_signature = _b64url_decode(signature_b64)
        if not hmac.compare_digest(expected_signature, provided_signature):
            raise ValueError("invalid token signature")

        try:
            payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
        except Exception as exc:
            raise ValueError("invalid token payload") from exc
        if not isinstance(payload, dict):
            raise ValueError("invalid token payload type")
        return payload

    def create_session_tokens(self, user: AuthUser) -> TokenBundle:
        now = _now_ts()
        access_payload = {
            "sub": str(user.id),
            "email": user.email,
            "type": "access",
            "iat": now,
            "exp": now + self.access_ttl_seconds,
        }
        access_token = self._encode_jwt(access_payload)

        refresh_token = secrets.token_urlsafe(48)
        refresh_hash = _sha256_hex(refresh_token)
        refresh_exp = now + self.refresh_ttl_seconds

        with self.lock:
            self.conn.execute(
                """
                INSERT INTO refresh_tokens(user_id, token_hash, expires_at, created_at, revoked_at, replaced_by_hash)
                VALUES (?, ?, ?, ?, NULL, NULL)
                """,
                (user.id, refresh_hash, refresh_exp, now),
            )
            self.conn.commit()

        return TokenBundle(
            access_token=access_token,
            refresh_token=refresh_token,
            token_type="bearer",
            expires_in=self.access_ttl_seconds,
        )

    def refresh_session_tokens(self, refresh_token: str) -> tuple[AuthUser, TokenBundle]:
        token = refresh_token.strip()
        if not token:
            raise ValueError("refresh_token is required")

        token_hash = _sha256_hex(token)
        now = _now_ts()

        with self.lock:
            row = self.conn.execute(
                """
                SELECT id, user_id, expires_at, revoked_at
                FROM refresh_tokens
                WHERE token_hash = ?
                """,
                (token_hash,),
            ).fetchone()
            if not row:
                raise ValueError("invalid refresh token")
            if row["revoked_at"] is not None:
                raise ValueError("refresh token has been revoked")
            if int(row["expires_at"]) <= now:
                raise ValueError("refresh token has expired")

            user_row = self.conn.execute(
                "SELECT id, email FROM users WHERE id = ?",
                (int(row["user_id"]),),
            ).fetchone()
            if not user_row:
                raise ValueError("user no longer exists")

            user = AuthUser(id=int(user_row["id"]), email=str(user_row["email"]))
            new_refresh_token = secrets.token_urlsafe(48)
            new_refresh_hash = _sha256_hex(new_refresh_token)
            new_refresh_exp = now + self.refresh_ttl_seconds

            self.conn.execute(
                """
                UPDATE refresh_tokens
                SET revoked_at = ?, replaced_by_hash = ?
                WHERE id = ?
                """,
                (now, new_refresh_hash, int(row["id"])),
            )
            self.conn.execute(
                """
                INSERT INTO refresh_tokens(user_id, token_hash, expires_at, created_at, revoked_at, replaced_by_hash)
                VALUES (?, ?, ?, ?, NULL, NULL)
                """,
                (user.id, new_refresh_hash, new_refresh_exp, now),
            )
            self.conn.commit()

        access_payload = {
            "sub": str(user.id),
            "email": user.email,
            "type": "access",
            "iat": now,
            "exp": now + self.access_ttl_seconds,
        }
        access_token = self._encode_jwt(access_payload)
        bundle = TokenBundle(
            access_token=access_token,
            refresh_token=new_refresh_token,
            token_type="bearer",
            expires_in=self.access_ttl_seconds,
        )
        return user, bundle

    def revoke_refresh_token(self, refresh_token: str) -> None:
        token = refresh_token.strip()
        if not token:
            return
        token_hash = _sha256_hex(token)
        now = _now_ts()
        with self.lock:
            self.conn.execute(
                """
                UPDATE refresh_tokens
                SET revoked_at = COALESCE(revoked_at, ?)
                WHERE token_hash = ?
                """,
                (now, token_hash),
            )
            self.conn.commit()

    def cleanup_expired_refresh_tokens(self) -> None:
        now = _now_ts()
        with self.lock:
            self.conn.execute("DELETE FROM refresh_tokens WHERE expires_at <= ?", (now,))
            self.conn.commit()

    def verify_access_token(self, token: str) -> AuthUser:
        payload = self._decode_jwt(token.strip())
        now = _now_ts()

        token_type = str(payload.get("type") or "")
        if token_type != "access":
            raise ValueError("wrong token type")

        exp = payload.get("exp")
        if not isinstance(exp, int):
            raise ValueError("token exp is missing")
        if exp <= now:
            raise ValueError("token expired")

        sub = payload.get("sub")
        if not isinstance(sub, str) or not sub.isdigit():
            raise ValueError("token subject is invalid")
        user_id = int(sub)

        user = self.get_user_by_id(user_id)
        if user is None:
            raise ValueError("user not found")
        return user

    def add_message(self, *, user_id: int, role: str, content: str) -> None:
        if not content or not content.strip():
            return
        if role not in {"user", "assistant"}:
            raise ValueError("invalid role")
        now = _now_ts()
        with self.lock:
            self.conn.execute(
                "INSERT INTO messages(user_id, role, content, created_at) VALUES (?, ?, ?, ?)",
                (user_id, role, content, now),
            )
            self.conn.commit()

    def recent_messages(self, *, user_id: int, limit: int) -> list[dict[str, str]]:
        safe_limit = max(1, min(200, limit))
        with self.lock:
            rows = self.conn.execute(
                """
                SELECT role, content
                FROM messages
                WHERE user_id = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (user_id, safe_limit),
            ).fetchall()
        items = [{"role": str(row["role"]), "content": str(row["content"])} for row in rows]
        items.reverse()
        return items

    def clear_history(self, *, user_id: int) -> None:
        with self.lock:
            self.conn.execute("DELETE FROM messages WHERE user_id = ?", (user_id,))
            self.conn.commit()

    def list_memory(self, *, user_id: int, limit: int = 100) -> list[dict[str, str]]:
        safe_limit = max(1, min(200, limit))
        with self.lock:
            rows = self.conn.execute(
                """
                SELECT mem_key, mem_value
                FROM memory_items
                WHERE user_id = ?
                ORDER BY updated_at DESC, mem_key ASC
                LIMIT ?
                """,
                (user_id, safe_limit),
            ).fetchall()
        return [{"key": str(row["mem_key"]), "value": str(row["mem_value"])} for row in rows]

    def set_memory_item(self, *, user_id: int, key: str, value: str) -> None:
        mem_key = key.strip()
        mem_value = value
        if not mem_key:
            raise ValueError("memory key is required")
        if not mem_value.strip():
            raise ValueError("memory value is required")

        now = _now_ts()
        with self.lock:
            self.conn.execute(
                """
                INSERT INTO memory_items(user_id, mem_key, mem_value, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(user_id, mem_key) DO UPDATE SET
                    mem_value=excluded.mem_value,
                    updated_at=excluded.updated_at
                """,
                (user_id, mem_key, mem_value, now),
            )
            self.conn.commit()

    def delete_memory_item(self, *, user_id: int, key: str) -> None:
        mem_key = key.strip()
        if not mem_key:
            raise ValueError("memory key is required")
        with self.lock:
            self.conn.execute("DELETE FROM memory_items WHERE user_id = ? AND mem_key = ?", (user_id, mem_key))
            self.conn.commit()

    def kb_ingest_document(
        self,
        *,
        user_id: int,
        title: str,
        source_type: str,
        source_name: Optional[str],
        content_sha256: str,
        chunks: list[str],
        embeddings: list[list[float]],
        token_estimates: list[int],
    ) -> dict:
        clean_title = title.strip()
        clean_source_type = source_type.strip().lower()
        clean_source_name = source_name.strip() if source_name else ""
        clean_hash = content_sha256.strip().lower()

        if not clean_title:
            raise ValueError("document title is required")
        if clean_source_type not in {"text", "markdown", "pdf"}:
            raise ValueError("unsupported source_type")
        if not clean_hash:
            raise ValueError("content hash is required")
        if len(chunks) == 0:
            raise ValueError("document has no chunks")
        if len(chunks) != len(embeddings) or len(chunks) != len(token_estimates):
            raise ValueError("chunk/embedding length mismatch")

        now = _now_ts()
        with self.lock:
            existing = self.conn.execute(
                """
                SELECT id
                FROM kb_documents
                WHERE user_id = ? AND content_sha256 = ?
                ORDER BY id DESC
                LIMIT 1
                """,
                (user_id, clean_hash),
            ).fetchone()
            if existing:
                return {"document_id": int(existing["id"]), "chunk_count": 0, "deduped": True}

            cur = self.conn.execute(
                """
                INSERT INTO kb_documents(user_id, title, source_type, source_name, content_sha256, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (user_id, clean_title, clean_source_type, clean_source_name, clean_hash, now, now),
            )
            document_id = int(cur.lastrowid)

            chunk_count = 0
            for idx, raw_chunk in enumerate(chunks):
                chunk = raw_chunk
                if not chunk or not chunk.strip():
                    continue
                token_estimate = int(token_estimates[idx]) if idx < len(token_estimates) else 0
                chunk_cur = self.conn.execute(
                    """
                    INSERT INTO kb_chunks(document_id, user_id, chunk_index, content, token_estimate, created_at)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (document_id, user_id, idx, chunk, max(0, token_estimate), now),
                )
                chunk_id = int(chunk_cur.lastrowid)

                emb = embeddings[idx] if idx < len(embeddings) else []
                if len(emb) == 0:
                    raise ValueError("missing embedding for chunk")
                emb_payload = [float(v) for v in emb]
                self.conn.execute(
                    """
                    INSERT INTO kb_chunk_vectors(chunk_id, user_id, embedding_json, embedding_dim, created_at)
                    VALUES (?, ?, ?, ?, ?)
                    """,
                    (chunk_id, user_id, json.dumps(emb_payload, separators=(",", ":")), len(emb_payload), now),
                )
                chunk_count += 1

            if chunk_count == 0:
                self.conn.execute("DELETE FROM kb_documents WHERE id = ? AND user_id = ?", (document_id, user_id))
                self.conn.commit()
                raise ValueError("no valid content chunks to store")

            self.conn.commit()
        return {"document_id": document_id, "chunk_count": chunk_count, "deduped": False}

    def kb_list_documents(self, *, user_id: int, limit: int = 200) -> list[dict]:
        safe_limit = max(1, min(500, limit))
        with self.lock:
            rows = self.conn.execute(
                """
                SELECT d.id,
                       d.title,
                       d.source_type,
                       d.source_name,
                       d.content_sha256,
                       d.created_at,
                       d.updated_at,
                       COUNT(c.id) AS chunk_count
                FROM kb_documents d
                LEFT JOIN kb_chunks c ON c.document_id = d.id
                WHERE d.user_id = ?
                GROUP BY d.id
                ORDER BY d.id DESC
                LIMIT ?
                """,
                (user_id, safe_limit),
            ).fetchall()
        return [
            {
                "document_id": int(row["id"]),
                "title": str(row["title"]),
                "source_type": str(row["source_type"]),
                "source_name": str(row["source_name"] or ""),
                "content_sha256": str(row["content_sha256"]),
                "chunk_count": int(row["chunk_count"]),
                "created_at": int(row["created_at"]),
                "updated_at": int(row["updated_at"]),
            }
            for row in rows
        ]

    def kb_delete_document(self, *, user_id: int, document_id: int) -> bool:
        with self.lock:
            cur = self.conn.execute(
                "DELETE FROM kb_documents WHERE id = ? AND user_id = ?",
                (document_id, user_id),
            )
            self.conn.commit()
            return int(cur.rowcount) > 0

    def kb_counts(self, *, user_id: int) -> dict[str, int]:
        with self.lock:
            doc_row = self.conn.execute(
                "SELECT COUNT(*) AS c FROM kb_documents WHERE user_id = ?",
                (user_id,),
            ).fetchone()
            chunk_row = self.conn.execute(
                "SELECT COUNT(*) AS c FROM kb_chunks WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        return {
            "documents": int(doc_row["c"]) if doc_row else 0,
            "chunks": int(chunk_row["c"]) if chunk_row else 0,
        }

    def kb_search(
        self,
        *,
        user_id: int,
        query_embedding: list[float],
        top_k: int,
        min_score: float,
    ) -> list[dict]:
        if len(query_embedding) == 0:
            return []
        safe_top_k = max(1, min(50, top_k))
        qvec = [float(v) for v in query_embedding]
        qnorm = math.sqrt(sum(v * v for v in qvec))
        if qnorm <= 0.0:
            return []

        with self.lock:
            rows = self.conn.execute(
                """
                SELECT v.chunk_id,
                       v.embedding_json,
                       c.content,
                       c.chunk_index,
                       d.id AS document_id,
                       d.title,
                       d.source_type,
                       d.source_name
                FROM kb_chunk_vectors v
                JOIN kb_chunks c ON c.id = v.chunk_id
                JOIN kb_documents d ON d.id = c.document_id
                WHERE v.user_id = ?
                """,
                (user_id,),
            ).fetchall()

        scored: list[dict] = []
        for row in rows:
            try:
                emb = [float(v) for v in json.loads(str(row["embedding_json"]))]
            except Exception:
                continue
            if len(emb) != len(qvec):
                continue
            vnorm = math.sqrt(sum(v * v for v in emb))
            if vnorm <= 0.0:
                continue
            dot = sum(a * b for a, b in zip(qvec, emb))
            score = dot / (qnorm * vnorm)
            if score < float(min_score):
                continue
            scored.append(
                {
                    "score": float(score),
                    "chunk_id": int(row["chunk_id"]),
                    "document_id": int(row["document_id"]),
                    "title": str(row["title"]),
                    "source_type": str(row["source_type"]),
                    "source_name": str(row["source_name"] or ""),
                    "chunk_index": int(row["chunk_index"]),
                    "content": str(row["content"]),
                }
            )

        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:safe_top_k]
