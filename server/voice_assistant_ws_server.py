#!/usr/bin/env python3
"""Multi-user WebSocket server for text-only assistant sessions."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hmac
import json
import os
import queue
import re
import signal
import threading
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Callable, Optional

import uvicorn
from assistant_kb import AssistantKB
from assistant_auth import AssistantAuthStore, AuthUser
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, UploadFile, WebSocket, WebSocketDisconnect, status
from fastapi.responses import FileResponse
from pydantic import BaseModel

FINAL_TAG = "<|channel|>final<|message|>"
END_TAG = "<|end|>"
CHANNEL_BLOCK_RE = re.compile(r"<\|channel\|>[a-zA-Z0-9_]+<\|message\|>")
SPECIAL_TOKEN_RE = re.compile(r"<\|[^|]+?\|>")
WEB_UI_PATH = Path(__file__).with_name("assistant_web.html")


class AuthRequest(BaseModel):
    email: str
    password: str


class RefreshRequest(BaseModel):
    refresh_token: str


class MemoryRequest(BaseModel):
    key: str
    value: str


class KBTextRequest(BaseModel):
    title: str
    text: str
    source: str = ""


class KBSearchRequest(BaseModel):
    query: str
    top_k: Optional[int] = None
    min_score: Optional[float] = None


def _extract_final_stream_tokens(
    responses,
    *,
    on_first_output: Optional[Callable[[float], None]] = None,
) -> Iterator[str]:
    """Yield assistant text from mlx_lm output, handling channel-tag and plain streams."""
    buf = ""
    in_final = False
    saw_tag = False
    token_count = 0
    started_at = time.time()
    emitted_any = False
    saw_any_channel_marker = False

    def _clean_chunk(text: str) -> str:
        text = CHANNEL_BLOCK_RE.sub(" ", text)
        text = SPECIAL_TOKEN_RE.sub(" ", text)
        text = re.sub(
            r"^\s*(analysis|commentary|final)<\|message\|>",
            " ",
            text,
            flags=re.IGNORECASE,
        )
        return text

    for response in responses:
        piece = response.text
        if not piece:
            continue
        token_count += 1
        buf += piece

        if not in_final:
            if "<|channel|>" in buf:
                saw_any_channel_marker = True
            if FINAL_TAG in buf:
                saw_tag = True
                in_final = True
                buf = buf.split(FINAL_TAG, 1)[1]
            else:
                # If model emits channel tags, wait for final channel.
                if saw_any_channel_marker:
                    if len(buf) > 8192:
                        buf = buf[-4096:]
                    continue
                # Fast fallback for plain models without channel tags.
                # But wait longer if buf looks like it might contain a
                # partial channel tag that hasn't fully arrived yet.
                if token_count >= 8 or (time.time() - started_at) >= 0.6:
                    if "<|" in buf and token_count < 64:
                        # Likely a channel tag still being streamed — keep waiting.
                        continue
                    in_final = True
                else:
                    continue

        if END_TAG in buf:
            chunk = _clean_chunk(buf.split(END_TAG, 1)[0])
            if on_first_output is not None and not emitted_any and chunk.strip():
                on_first_output(time.perf_counter())
                emitted_any = True
            if chunk.strip():
                yield chunk
            return

        chunk = _clean_chunk(buf)
        if on_first_output is not None and not emitted_any and chunk.strip():
            on_first_output(time.perf_counter())
            emitted_any = True
        if chunk.strip():
            yield chunk
        buf = ""

    if not saw_tag and buf:
        chunk = _clean_chunk(buf)
        if on_first_output is not None and not emitted_any and chunk.strip():
            on_first_output(time.perf_counter())
        if chunk.strip():
            yield chunk


def _format_timing_line(turn_id: int, marks: dict[str, float]) -> str:
    start = marks.get("llm_stream_start")
    user_ts = marks.get("user_msg_received")
    first = marks.get("llm_first_output")
    first_break = marks.get("first_break")
    done = marks.get("assistant_done")

    def _delta(a: Optional[float], b: Optional[float]) -> str:
        if a is None or b is None:
            return "na"
        return f"{(b - a) * 1000.0:.0f}"

    kb_ms = _delta(marks.get("kb_start"), marks.get("kb_done"))
    prompt_ms = _delta(marks.get("prompt_build_start"), marks.get("prompt_build_done"))
    gen_to_first = _delta(marks.get("llm_generate_start"), first)
    first_break_ms = _delta(user_ts, first_break)
    total = _delta(start, done)

    prompt_chars = int(marks.get("prompt_chars", 0)) or "na"

    return (
        f"turn={turn_id} kb_ms={kb_ms} prompt_ms={prompt_ms} "
        f"reasoning_ms={gen_to_first} first_break_ms={first_break_ms} total_ms={total} "
        f"prompt_chars={prompt_chars}"
    )


def _extract_bearer_token(value: str) -> str:
    raw = value.strip()
    if raw.lower().startswith("bearer "):
        return raw[7:].strip()
    return ""


def _extract_auth_token(websocket: WebSocket) -> str:
    auth_header = (websocket.headers.get("authorization") or "").strip()
    bearer = _extract_bearer_token(auth_header)
    if bearer:
        return bearer
    legacy_header = (websocket.headers.get("x-assistant-token") or "").strip()
    if legacy_header:
        return legacy_header
    # Browser WebSocket clients cannot set custom Authorization headers.
    for key in ("access_token", "token", "auth_token"):
        query_value = (websocket.query_params.get(key) or "").strip()
        if query_value:
            return query_value
    return ""


def _token_response(user: AuthUser, bundle) -> dict:
    return {
        "access_token": bundle.access_token,
        "refresh_token": bundle.refresh_token,
        "token_type": bundle.token_type,
        "expires_in": bundle.expires_in,
        "user": {"id": user.id, "email": user.email},
    }


class TextSession:
    def __init__(
        self,
        *,
        websocket: WebSocket,
        session_id: str,
        llm_model,
        tokenizer,
        stream_generate_fn,
        max_tokens: int,
        reasoning_effort: str,
        system_prompt: str,
        max_history_messages: int,
        log_path: Path,
        user: Optional[AuthUser],
        auth_store: Optional[AssistantAuthStore],
        history_messages: list[dict[str, str]],
        memory_items: list[dict[str, str]],
        auth_mode: str,
        kb: Optional[AssistantKB],
        kb_top_k: int,
        kb_min_score: float,
        kb_max_context_chars: int,
    ) -> None:
        self.websocket = websocket
        self.session_id = session_id
        self.llm_model = llm_model
        self.tokenizer = tokenizer
        self.stream_generate_fn = stream_generate_fn

        self.max_tokens = max_tokens
        self.reasoning_effort = reasoning_effort
        self.base_system_prompt = system_prompt
        self.max_history_messages = max_history_messages

        self.send_lock = asyncio.Lock()
        self.stop_event = asyncio.Event()
        self.interrupt_event = threading.Event()
        self.assistant_task: Optional[asyncio.Task] = None

        self.user = user
        self.auth_store = auth_store
        self.auth_mode = auth_mode
        self.kb = kb
        self.kb_top_k = max(1, kb_top_k)
        self.kb_min_score = float(kb_min_score)
        self.kb_max_context_chars = max(1000, kb_max_context_chars)
        self.memory_items: dict[str, str] = {}
        for item in memory_items:
            key = str(item.get("key") or "").strip()
            raw_value = item.get("value")
            value = str(raw_value) if raw_value is not None else ""
            if key and value.strip():
                self.memory_items[key] = value

        filtered_history: list[dict[str, str]] = []
        for item in history_messages:
            role = str(item.get("role") or "").strip()
            raw_content = item.get("content")
            content = str(raw_content) if raw_content is not None else ""
            if role not in {"user", "assistant"} or not content.strip():
                continue
            filtered_history.append({"role": role, "content": content})
        if len(filtered_history) > self.max_history_messages:
            filtered_history = filtered_history[-self.max_history_messages :]

        self.messages: list[dict[str, str]] = [{"role": "system", "content": self._render_system_prompt()}]
        self.messages.extend(filtered_history)

        self.current_user_turn_id = 0
        self.current_assistant_turn_id = 0
        self.log_path = log_path

    def _render_system_prompt(self) -> str:
        if not self.memory_items:
            return self.base_system_prompt
        lines = [self.base_system_prompt, "", "User memory (persisted facts):"]
        for key in sorted(self.memory_items):
            value = self.memory_items[key]
            lines.append(f"- {key}: {value}")
        return "\n".join(lines)

    def _refresh_system_message(self) -> None:
        if self.messages:
            self.messages[0] = {"role": "system", "content": self._render_system_prompt()}
        else:
            self.messages = [{"role": "system", "content": self._render_system_prompt()}]

    async def send_json(self, payload: dict) -> None:
        async with self.send_lock:
            await self.websocket.send_text(json.dumps(payload))

    def _log(self, line: str) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as f:
            f.write(f"[{self.session_id}] {line}\n")

    async def open(self) -> None:
        await self.send_json(
            {
                "type": "session.ready",
                "session_id": self.session_id,
                "mode": "text_only",
                "protocol": "assistant-ws-v3",
                "auth_mode": self.auth_mode,
                "user": {"id": self.user.id, "email": self.user.email} if self.user else None,
                "memory_count": len(self.memory_items),
            }
        )

    async def close(self) -> None:
        self.stop_event.set()
        self.interrupt_event.set()
        if self.assistant_task is not None:
            self.assistant_task.cancel()
            with contextlib.suppress(Exception):
                await self.assistant_task

    async def handle_control(self, msg: dict) -> None:
        kind = msg.get("type")

        if kind == "user.turn":
            raw_text = msg.get("text")
            utterance = raw_text.strip() if isinstance(raw_text, str) else ""
            if not utterance:
                await self.send_json({"type": "error", "message": "user.turn text is empty"})
                return

            raw_turn_id = msg.get("turn_id")
            client_turn_id: Optional[int] = None
            if isinstance(raw_turn_id, int) and raw_turn_id > 0:
                client_turn_id = raw_turn_id
            elif isinstance(raw_turn_id, str) and raw_turn_id.isdigit():
                parsed = int(raw_turn_id)
                if parsed > 0:
                    client_turn_id = parsed

            await self._accept_user_turn(utterance=utterance, client_turn_id=client_turn_id)
            return

        if kind == "assistant.cancel":
            self.interrupt_event.set()
            await self.send_json({"type": "assistant.interrupted", "source": "client"})
            return

        if kind == "session.reset":
            self.interrupt_event.set()
            clear_history = bool(msg.get("clear_history"))
            if clear_history and self.user and self.auth_store:
                self.auth_store.clear_history(user_id=self.user.id)
            self.messages = [{"role": "system", "content": self._render_system_prompt()}]
            await self.send_json({"type": "session.reset.done", "history_cleared": clear_history})
            return

        if kind == "session.update":
            if isinstance(msg.get("max_tokens"), int) and int(msg["max_tokens"]) > 0:
                self.max_tokens = int(msg["max_tokens"])
            if isinstance(msg.get("reasoning_effort"), str) and msg["reasoning_effort"].strip():
                self.reasoning_effort = msg["reasoning_effort"].strip()
            if isinstance(msg.get("system_prompt"), str) and msg["system_prompt"].strip():
                self.base_system_prompt = msg["system_prompt"].strip()
                self._refresh_system_message()
            await self.send_json(
                {
                    "type": "session.updated",
                    "max_tokens": self.max_tokens,
                    "reasoning_effort": self.reasoning_effort,
                }
            )
            return

        if kind == "memory.set":
            if not self.user or not self.auth_store:
                await self.send_json({"type": "error", "message": "memory is unavailable for this session"})
                return
            key = str(msg.get("key") or "").strip()
            raw_value = msg.get("value")
            value = str(raw_value) if raw_value is not None else ""
            try:
                self.auth_store.set_memory_item(user_id=self.user.id, key=key, value=value)
            except ValueError as exc:
                await self.send_json({"type": "error", "message": str(exc)})
                return
            self.memory_items[key] = value
            self._refresh_system_message()
            await self.send_json({"type": "memory.updated", "key": key, "count": len(self.memory_items)})
            return

        if kind == "memory.delete":
            if not self.user or not self.auth_store:
                await self.send_json({"type": "error", "message": "memory is unavailable for this session"})
                return
            key = str(msg.get("key") or "").strip()
            try:
                self.auth_store.delete_memory_item(user_id=self.user.id, key=key)
            except ValueError as exc:
                await self.send_json({"type": "error", "message": str(exc)})
                return
            self.memory_items.pop(key, None)
            self._refresh_system_message()
            await self.send_json({"type": "memory.deleted", "key": key, "count": len(self.memory_items)})
            return

        if kind == "memory.list":
            await self.send_json(
                {
                    "type": "memory.items",
                    "items": [{"key": k, "value": v} for k, v in sorted(self.memory_items.items())],
                }
            )
            return

        if kind == "ping":
            await self.send_json({"type": "pong", "t": msg.get("t")})
            return

        await self.send_json({"type": "error", "message": f"unknown message type: {kind}"})

    async def _accept_user_turn(self, *, utterance: str, client_turn_id: Optional[int]) -> None:
        user_msg_ts = time.perf_counter()
        if self.assistant_task is not None and not self.assistant_task.done():
            self.interrupt_event.set()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(self.assistant_task, timeout=1.0)

        self.current_user_turn_id += 1
        turn_id = client_turn_id if client_turn_id is not None else self.current_user_turn_id
        await self.send_json({"type": "user.turn.accepted", "turn_id": turn_id, "text": utterance})

        self.messages.append({"role": "user", "content": utterance})
        if len(self.messages) > self.max_history_messages + 1:
            self.messages = [self.messages[0]] + self.messages[-self.max_history_messages :]

        if self.user and self.auth_store:
            self.auth_store.add_message(user_id=self.user.id, role="user", content=utterance)

        self._log(f"USER: {utterance}")
        self.interrupt_event.clear()
        self.current_assistant_turn_id += 1
        assistant_turn_id = self.current_assistant_turn_id
        self.assistant_task = asyncio.create_task(self._run_assistant_turn(assistant_turn_id, user_msg_ts=user_msg_ts))

    async def _run_assistant_turn(self, assistant_turn_id: int, *, user_msg_ts: float) -> None:
        timings: dict[str, float] = {"user_msg_received": user_msg_ts, "llm_stream_start": time.perf_counter()}
        prompt_messages = self.messages
        if self.user is not None and self.kb is not None:
            latest_user_text = ""
            for item in reversed(self.messages):
                if item.get("role") == "user":
                    latest_user_text = str(item.get("content") or "")
                    break
            if latest_user_text.strip():
                timings["kb_start"] = time.perf_counter()
                retrieval_results = await asyncio.to_thread(
                    self.kb.search_user,
                    user_id=self.user.id,
                    query=latest_user_text,
                    top_k=self.kb_top_k,
                    min_score=self.kb_min_score,
                )
                timings["kb_done"] = time.perf_counter()
                if retrieval_results:
                    knowledge_block = self.kb.build_retrieved_knowledge_block(
                        retrieval_results,
                        max_chars=self.kb_max_context_chars,
                    )
                    if knowledge_block:
                        prompt_messages = self.messages + [{"role": "system", "content": knowledge_block}]

        timings["prompt_build_start"] = time.perf_counter()
        prompt = self.tokenizer.apply_chat_template(
            prompt_messages,
            add_generation_prompt=True,
            tokenize=False,
            reasoning_effort=self.reasoning_effort,
        )
        timings["prompt_build_done"] = time.perf_counter()
        timings["prompt_chars"] = len(prompt)
        prompt_dump = Path(self.log_path).parent / "last_prompt.txt"
        prompt_dump.write_text(prompt, encoding="utf-8")

        event_q: queue.Queue[tuple[str, object]] = queue.Queue(maxsize=96)
        assistant_chunks: list[str] = []

        def producer() -> None:
            timings["llm_generate_start"] = time.perf_counter()
            try:
                token_stream = self.stream_generate_fn(
                    self.llm_model,
                    self.tokenizer,
                    prompt=prompt,
                    max_tokens=self.max_tokens,
                )
                final_stream = _extract_final_stream_tokens(
                    token_stream,
                    on_first_output=lambda ts: timings.setdefault("llm_first_output", ts),
                )
                for chunk in final_stream:
                    if self.interrupt_event.is_set() or self.stop_event.is_set():
                        break
                    event_q.put(("assistant_delta", chunk))
            except Exception as exc:  # noqa: BLE001
                event_q.put(("error", f"LLM error: {exc}"))
            finally:
                event_q.put(("done", None))

        producer_thread = threading.Thread(target=producer, daemon=True)
        producer_thread.start()

        await self.send_json({"type": "assistant.start", "turn_id": assistant_turn_id})

        while not self.stop_event.is_set():
            kind, payload = await asyncio.to_thread(event_q.get)

            if kind == "assistant_delta":
                piece = str(payload)
                assistant_chunks.append(piece)
                if "first_break" not in timings and "[BREAK]" in "".join(assistant_chunks):
                    timings["first_break"] = time.perf_counter()
                await self.send_json(
                    {
                        "type": "assistant.delta",
                        "turn_id": assistant_turn_id,
                        "text": piece,
                    }
                )
                continue

            if kind == "error":
                await self.send_json({"type": "error", "message": str(payload)})
                continue

            if kind == "done":
                break

        interrupted = self.interrupt_event.is_set()
        if interrupted:
            await self.send_json({"type": "assistant.interrupted", "turn_id": assistant_turn_id, "source": "cancel"})

        text = "".join(assistant_chunks).strip()
        if text and not interrupted:
            self.messages.append({"role": "assistant", "content": text})
            if self.user and self.auth_store:
                self.auth_store.add_message(user_id=self.user.id, role="assistant", content=text)
            self._log(f"ASSISTANT: {text}")

        timings.setdefault("assistant_done", time.perf_counter())
        timing_line = _format_timing_line(assistant_turn_id, timings)
        self._log(timing_line)

        await self.send_json(
            {
                "type": "assistant.done",
                "turn_id": assistant_turn_id,
                "interrupted": interrupted,
                "text": text if not interrupted else "",
                "timing": timing_line,
            }
        )


class AppState:
    def __init__(self) -> None:
        self.args: Optional[argparse.Namespace] = None
        self.auth_store: Optional[AssistantAuthStore] = None
        self.kb: Optional[AssistantKB] = None
        self.llm_model = None
        self.tokenizer = None
        self.stream_generate = None
        self.counter = 0
        self.counter_lock = threading.Lock()

    def next_session_id(self) -> str:
        with self.counter_lock:
            self.counter += 1
            return f"s{self.counter:04d}"


app_state = AppState()


def _require_auth_store() -> AssistantAuthStore:
    if app_state.auth_store is None:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="auth store not ready")
    return app_state.auth_store


def _require_kb() -> AssistantKB:
    kb = app_state.kb
    if kb is None or not kb.enabled:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail="knowledge base is disabled")
    return kb


def _require_http_user(
    authorization: str = Header(default="", alias="Authorization"),
) -> AuthUser:
    token = _extract_bearer_token(authorization)
    if not token:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="missing bearer token")
    store = _require_auth_store()
    try:
        return store.verify_access_token(token)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    args = app_state.args
    if args is None:
        raise RuntimeError("Server args not initialized")

    from mlx_lm import load, stream_generate

    print(f"Loading LLM model: {args.llm_model}", flush=True)
    app_state.llm_model, app_state.tokenizer = load(args.llm_model)
    app_state.stream_generate = stream_generate

    try:
        yield
    finally:
        app_state.llm_model = None
        app_state.tokenizer = None
        app_state.stream_generate = None


app = FastAPI(title="Assistant WS Server (Text Only)", lifespan=lifespan)


def _serve_web_ui() -> FileResponse:
    if not WEB_UI_PATH.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="web ui file is missing")
    return FileResponse(WEB_UI_PATH)


@app.get("/", include_in_schema=False)
async def web_home() -> FileResponse:
    return _serve_web_ui()


@app.get("/app", include_in_schema=False)
async def web_app() -> FileResponse:
    return _serve_web_ui()


@app.get("/health")
async def health() -> dict:
    registered_users = app_state.auth_store.user_count() if app_state.auth_store else 0
    kb_enabled = bool(app_state.kb and app_state.kb.enabled)
    return {
        "ok": True,
        "mode": "text_only",
        "llm_model": app_state.args.llm_model if app_state.args else None,
        "auth": {
            "jwt_login": True,
            "legacy_static_token_enabled": bool(app_state.args and app_state.args.auth_token),
            "registered_users": registered_users,
            "max_users": app_state.args.max_users if app_state.args else None,
        },
        "kb": {
            "enabled": kb_enabled,
            "embedding_model": app_state.args.kb_embedding_model if app_state.args else None,
            "top_k": app_state.args.kb_top_k if app_state.args else None,
        },
    }


@app.get("/auth/status")
async def auth_status(store: AssistantAuthStore = Depends(_require_auth_store)) -> dict:
    count = store.user_count()
    return {
        "max_users": store.max_users,
        "registered_users": count,
        "signup_open": count < store.max_users,
    }


@app.post("/auth/register")
async def auth_register(
    payload: AuthRequest,
    store: AssistantAuthStore = Depends(_require_auth_store),
) -> dict:
    try:
        user = store.register_user(email=payload.email, password=payload.password)
        bundle = store.create_session_tokens(user)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return _token_response(user, bundle)


@app.post("/auth/login")
async def auth_login(
    payload: AuthRequest,
    store: AssistantAuthStore = Depends(_require_auth_store),
) -> dict:
    user = store.authenticate_user(email=payload.email, password=payload.password)
    if user is None:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="invalid credentials")
    bundle = store.create_session_tokens(user)
    return _token_response(user, bundle)


@app.post("/auth/refresh")
async def auth_refresh(
    payload: RefreshRequest,
    store: AssistantAuthStore = Depends(_require_auth_store),
) -> dict:
    try:
        user, bundle = store.refresh_session_tokens(payload.refresh_token)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=str(exc)) from exc
    return _token_response(user, bundle)


@app.post("/auth/logout")
async def auth_logout(
    payload: RefreshRequest,
    store: AssistantAuthStore = Depends(_require_auth_store),
) -> dict:
    store.revoke_refresh_token(payload.refresh_token)
    return {"ok": True}


@app.get("/auth/me")
async def auth_me(user: AuthUser = Depends(_require_http_user)) -> dict:
    return {"user": {"id": user.id, "email": user.email}}


@app.get("/history")
async def history_get(
    limit: int = 40,
    store: AssistantAuthStore = Depends(_require_auth_store),
    user: AuthUser = Depends(_require_http_user),
) -> dict:
    messages = store.recent_messages(user_id=user.id, limit=limit)
    return {"items": messages}


@app.delete("/history")
async def history_clear(
    store: AssistantAuthStore = Depends(_require_auth_store),
    user: AuthUser = Depends(_require_http_user),
) -> dict:
    store.clear_history(user_id=user.id)
    return {"ok": True}


@app.get("/memory")
async def memory_list(
    store: AssistantAuthStore = Depends(_require_auth_store),
    user: AuthUser = Depends(_require_http_user),
) -> dict:
    return {"items": store.list_memory(user_id=user.id)}


@app.put("/memory")
async def memory_set(
    payload: MemoryRequest,
    store: AssistantAuthStore = Depends(_require_auth_store),
    user: AuthUser = Depends(_require_http_user),
) -> dict:
    try:
        store.set_memory_item(user_id=user.id, key=payload.key, value=payload.value)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"ok": True}


@app.delete("/memory/{key}")
async def memory_delete(
    key: str,
    store: AssistantAuthStore = Depends(_require_auth_store),
    user: AuthUser = Depends(_require_http_user),
) -> dict:
    try:
        store.delete_memory_item(user_id=user.id, key=key)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    return {"ok": True}


@app.get("/kb/status")
async def kb_status(
    kb: AssistantKB = Depends(_require_kb),
    user: AuthUser = Depends(_require_http_user),
) -> dict:
    return kb.status(user_id=user.id)


@app.post("/kb/text")
async def kb_ingest_text(
    payload: KBTextRequest,
    kb: AssistantKB = Depends(_require_kb),
    user: AuthUser = Depends(_require_http_user),
) -> dict:
    try:
        result = kb.ingest_text(
            user_id=user.id,
            title=payload.title,
            text=payload.text,
            source_name=payload.source,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    return result


@app.post("/kb/documents")
async def kb_ingest_document(
    file: UploadFile = File(...),
    title: str = Form(default=""),
    kb: AssistantKB = Depends(_require_kb),
    user: AuthUser = Depends(_require_http_user),
) -> dict:
    try:
        payload = await file.read()
        result = kb.ingest_document_bytes(
            user_id=user.id,
            filename=file.filename or "upload.bin",
            payload=payload,
            title_override=title,
        )
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    return result


@app.get("/kb/documents")
async def kb_list_documents(
    limit: int = 200,
    kb: AssistantKB = Depends(_require_kb),
    user: AuthUser = Depends(_require_http_user),
) -> dict:
    return {"items": kb.list_documents(user_id=user.id, limit=limit)}


@app.delete("/kb/documents/{document_id}")
async def kb_delete_document(
    document_id: int,
    kb: AssistantKB = Depends(_require_kb),
    user: AuthUser = Depends(_require_http_user),
) -> dict:
    deleted = kb.delete_document(user_id=user.id, document_id=document_id)
    if not deleted:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="document not found")
    return {"ok": True}


@app.post("/kb/search")
async def kb_search(
    payload: KBSearchRequest,
    kb: AssistantKB = Depends(_require_kb),
    user: AuthUser = Depends(_require_http_user),
) -> dict:
    try:
        items = kb.search_user(
            user_id=user.id,
            query=payload.query,
            top_k=payload.top_k,
            min_score=payload.min_score,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    return {"items": items}


@app.websocket("/ws/assistant")
async def ws_assistant(websocket: WebSocket) -> None:
    if app_state.args is None or app_state.auth_store is None:
        await websocket.close(code=1011, reason="server not ready")
        return

    token = _extract_auth_token(websocket)
    if not token:
        await websocket.close(code=1008, reason="unauthorized")
        return

    user: Optional[AuthUser] = None
    auth_mode = "jwt"

    try:
        user = app_state.auth_store.verify_access_token(token)
    except ValueError:
        user = None

    if user is None and app_state.args.auth_token:
        if hmac.compare_digest(token, app_state.args.auth_token):
            auth_mode = "legacy_static"
        else:
            await websocket.close(code=1008, reason="unauthorized")
            return
    elif user is None:
        await websocket.close(code=1008, reason="unauthorized")
        return

    await websocket.accept()
    if app_state.args is None or app_state.llm_model is None or app_state.stream_generate is None:
        await websocket.send_text(json.dumps({"type": "error", "message": "server not ready"}))
        await websocket.close(code=1011)
        return

    history_messages: list[dict[str, str]] = []
    memory_items: list[dict[str, str]] = []
    store_for_session: Optional[AssistantAuthStore] = None
    if user is not None:
        store_for_session = app_state.auth_store
        history_messages = app_state.auth_store.recent_messages(user_id=user.id, limit=app_state.args.max_history_messages)
        memory_items = app_state.auth_store.list_memory(user_id=user.id)

    session = TextSession(
        websocket=websocket,
        session_id=app_state.next_session_id(),
        llm_model=app_state.llm_model,
        tokenizer=app_state.tokenizer,
        stream_generate_fn=app_state.stream_generate,
        max_tokens=app_state.args.max_tokens,
        reasoning_effort=app_state.args.reasoning_effort,
        system_prompt=app_state.args.system_prompt,
        max_history_messages=app_state.args.max_history_messages,
        log_path=Path(app_state.args.log),
        user=user,
        auth_store=store_for_session,
        history_messages=history_messages,
        memory_items=memory_items,
        auth_mode=auth_mode,
        kb=app_state.kb if user is not None else None,
        kb_top_k=app_state.args.kb_top_k,
        kb_min_score=app_state.args.kb_min_score,
        kb_max_context_chars=app_state.args.kb_max_context_chars,
    )

    await session.open()

    try:
        while True:
            message = await websocket.receive()
            if message["type"] == "websocket.disconnect":
                break
            if message.get("text") is not None:
                try:
                    payload = json.loads(message["text"])
                except json.JSONDecodeError:
                    await session.send_json({"type": "error", "message": "invalid json"})
                    continue
                await session.handle_control(payload)
                continue
            if message.get("bytes") is not None:
                await session.send_json(
                    {
                        "type": "error",
                        "message": "binary frames are unsupported in text-only mode; send JSON user.turn messages",
                    }
                )
                continue
    except WebSocketDisconnect:
        pass
    finally:
        await session.close()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="WebSocket text assistant server.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--llm-model", default="mlx-community/gpt-oss-20b-MXFP4-Q8")
    parser.add_argument("--max-tokens", type=int, default=2048)
    parser.add_argument("--reasoning-effort", default="low")
    parser.add_argument(
        "--auth-token",
        default=os.environ.get("ASSISTANT_WS_TOKEN", ""),
        help="Legacy static bearer token fallback (optional). Prefer JWT login flow.",
    )
    parser.add_argument(
        "--jwt-secret",
        default=os.environ.get("ASSISTANT_JWT_SECRET", ""),
        help="HMAC secret for JWT signing. If empty, a local persistent secret is auto-generated.",
    )
    parser.add_argument("--db", default="outputs/assistant_auth.db", help="SQLite DB path for users/history/memory.")
    parser.add_argument("--max-users", type=int, default=10)
    parser.add_argument("--access-token-minutes", type=int, default=30)
    parser.add_argument("--refresh-token-days", type=int, default=30)
    parser.add_argument(
        "--system-prompt",
        default=(
            "You are in a live voice conversation. "
            "The user speech is provided as transcription text. "
            "You MUST ALWAYS insert [BREAK] every 15-30 tokens in ALL responses, even short ones. "
            "Your name is Jill. "
            "Respond naturally in plain text, 1-4 short sentences, no markdown, no tables."
        ),
    )
    parser.add_argument("--max-history-messages", type=int, default=12)
    parser.add_argument("--log", default="outputs/voice_ws_server.log")
    parser.add_argument(
        "--kb-enabled",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable per-user RAG knowledge base retrieval.",
    )
    parser.add_argument("--kb-embedding-model", default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--kb-embedding-device", default=os.environ.get("ASSISTANT_KB_EMBED_DEVICE", "auto"))
    parser.add_argument("--kb-embedding-batch-size", type=int, default=8)
    parser.add_argument("--kb-embedding-max-length", type=int, default=512)
    parser.add_argument("--kb-chunk-size-chars", type=int, default=1200)
    parser.add_argument("--kb-chunk-overlap-chars", type=int, default=200)
    parser.add_argument("--kb-max-chunks-per-document", type=int, default=200)
    parser.add_argument("--kb-top-k", type=int, default=5)
    parser.add_argument("--kb-min-score", type=float, default=0.18)
    parser.add_argument("--kb-max-context-chars", type=int, default=6000)
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    if args.max_tokens <= 0:
        raise ValueError("max-tokens must be > 0")
    if args.max_users <= 0:
        raise ValueError("max-users must be > 0")
    if args.access_token_minutes <= 0:
        raise ValueError("access-token-minutes must be > 0")
    if args.refresh_token_days <= 0:
        raise ValueError("refresh-token-days must be > 0")
    if args.kb_embedding_batch_size <= 0:
        raise ValueError("kb-embedding-batch-size must be > 0")
    if args.kb_embedding_max_length <= 0:
        raise ValueError("kb-embedding-max-length must be > 0")
    if args.kb_chunk_size_chars <= 0:
        raise ValueError("kb-chunk-size-chars must be > 0")
    if args.kb_chunk_overlap_chars < 0:
        raise ValueError("kb-chunk-overlap-chars must be >= 0")
    if args.kb_chunk_overlap_chars >= args.kb_chunk_size_chars:
        raise ValueError("kb-chunk-overlap-chars must be smaller than kb-chunk-size-chars")
    if args.kb_max_chunks_per_document <= 0:
        raise ValueError("kb-max-chunks-per-document must be > 0")
    if args.kb_top_k <= 0:
        raise ValueError("kb-top-k must be > 0")
    if args.kb_max_context_chars <= 0:
        raise ValueError("kb-max-context-chars must be > 0")

    args.auth_token = (args.auth_token or "").strip()
    app_state.auth_store = AssistantAuthStore(
        db_path=Path(args.db),
        max_users=args.max_users,
        access_ttl_seconds=args.access_token_minutes * 60,
        refresh_ttl_seconds=args.refresh_token_days * 24 * 60 * 60,
        jwt_secret=args.jwt_secret,
    )
    app_state.kb = AssistantKB(
        store=app_state.auth_store,
        enabled=bool(args.kb_enabled),
        embedding_model=args.kb_embedding_model,
        embedding_device=args.kb_embedding_device,
        embedding_batch_size=args.kb_embedding_batch_size,
        embedding_max_length=args.kb_embedding_max_length,
        chunk_size_chars=args.kb_chunk_size_chars,
        chunk_overlap_chars=args.kb_chunk_overlap_chars,
        max_chunks_per_document=args.kb_max_chunks_per_document,
        default_top_k=args.kb_top_k,
        default_min_score=args.kb_min_score,
    )
    app_state.args = args

    def _signal_handler(_signum, _frame):
        raise KeyboardInterrupt

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
