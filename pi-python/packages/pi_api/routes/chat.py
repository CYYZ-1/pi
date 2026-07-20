"""Chat routes for the pi_api.

Provides three chat endpoints:
- POST /chat          — Non-streaming chat completion
- POST /chat/stream   — SSE streaming chat
- POST /chat/stream/ws — WebSocket streaming chat
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import APIRouter, HTTPException, WebSocket, WebSocketDisconnect
from sse_starlette.sse import EventSourceResponse

from pi_ai.types import ThinkingLevel

from pi_api.schemas import (
    ChatRequest,
    ChatResponse,
    StreamEventData,
    WebSocketMessage,
    assistant_message_to_response,
)
from pi_api.dependencies import (
    ApiAgent,
    get_session_manager,
    get_default_tools,
    resolve_model,
)
from pi_api.session import Session

router = APIRouter(prefix="/chat", tags=["chat"])


# ─── Helper ───────────────────────────────────────────────────────────────────

def _prepare_session(request: ChatRequest) -> tuple[Session, str | None]:
    """Resolve or create a session from the request parameters."""
    manager = get_session_manager()

    # Resolve model
    model = None
    if request.model:
        try:
            model = resolve_model(request.model)
        except KeyError as e:
            raise HTTPException(status_code=400, detail=str(e))

    # Resolve thinking level
    thinking_level = ThinkingLevel(request.thinking_level)

    # Get or create session
    session = manager.get_or_create_session(
        session_id=request.session_id,
        model=model,
        system_prompt=request.system,
        thinking_level=thinking_level,
        tools=get_default_tools() or None,
    )

    # Update model/thinking if session already existed but params changed
    if model is not None:
        session.agent.set_model(model)
    if request.system is not None:
        session.agent.set_system_prompt(request.system)
    session.agent._context.thinking_level = thinking_level

    return session, request.session_id or session.session_id


def _get_prompt_text(request: ChatRequest) -> str:
    """Extract the prompt text from the request."""
    if request.prompt:
        return request.prompt

    if request.messages:
        # Use the last user message as the prompt
        for msg in reversed(request.messages):
            if msg.role == "user":
                if isinstance(msg.content, str):
                    return msg.content
                # Concatenate text blocks
                parts = []
                for block in msg.content:
                    if hasattr(block, "text"):
                        parts.append(block.text)
                return "".join(parts)

    raise HTTPException(status_code=400, detail="No prompt or user message provided")


# ─── POST /chat ───────────────────────────────────────────────────────────────

@router.post("", response_model=ChatResponse)
async def chat(request: ChatRequest) -> ChatResponse:
    """Send a message and get a complete response (non-streaming)."""
    session, session_id = _prepare_session(request)
    prompt = _get_prompt_text(request)

    api_agent = ApiAgent(session.agent)

    try:
        result = await api_agent.complete(prompt)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent error: {e}")

    return ChatResponse(
        content=result.get("content", ""),
        thinking=result.get("thinking", ""),
        model=result.get("model"),
        stop_reason=result.get("stop_reason"),
        usage=result.get("usage"),
        cost=result.get("cost"),
        tool_calls=result.get("tool_calls", []),
        session_id=session_id,
        error=result.get("error"),
    )


# ─── POST /chat/stream ───────────────────────────────────────────────────────

@router.post("/stream")
async def chat_stream(request: ChatRequest) -> EventSourceResponse:
    """Send a message and receive streaming Agent events via SSE."""
    session, session_id = _prepare_session(request)
    prompt = _get_prompt_text(request)

    api_agent = ApiAgent(session.agent)

    async def event_generator():
        """Generate SSE events from the agent's streaming output."""
        try:
            async for event in api_agent.stream_events(prompt):
                # Attach session_id to the event data
                event_data = event.copy()
                if "data" not in event_data:
                    event_data["data"] = {}
                event_data["data"]["session_id"] = session_id

                yield {
                    "event": event_data.get("type", "message"),
                    "data": json.dumps(event_data, default=str),
                }
        except Exception as e:
            yield {
                "event": "error",
                "data": json.dumps({"type": "error", "data": {"error": str(e)}}),
            }

    return EventSourceResponse(event_generator())


# ─── WebSocket /chat/stream/ws ────────────────────────────────────────────────

@router.websocket("/stream/ws")
async def chat_stream_ws(websocket: WebSocket) -> None:
    """WebSocket endpoint for bidirectional streaming chat.

    Client sends JSON messages with format:
        {"type": "prompt", "prompt": "Hello!", "model": "anthropic:claude-sonnet-4-20250514"}
        {"type": "abort"}
        {"type": "reset"}

    Server sends JSON events matching AgentEvent format:
        {"type": "agent_start", "data": {...}}
        {"type": "message_update", "data": {"delta": "...", "type": "text"}}
        {"type": "agent_end", "data": {...}}
    """
    await websocket.accept()

    manager = get_session_manager()
    session: Session | None = None
    session_id: str | None = None

    try:
        while True:
            # Receive message from client
            raw = await websocket.receive_text()

            try:
                msg_data = json.loads(raw)
                ws_msg = WebSocketMessage(**msg_data)
            except (json.JSONDecodeError, ValueError) as e:
                await websocket.send_json({
                    "type": "error",
                    "data": {"error": f"Invalid message format: {e}"},
                })
                continue

            # Handle different message types
            if ws_msg.type == "abort":
                if session is not None:
                    session.agent.abort()
                await websocket.send_json({
                    "type": "agent_end",
                    "data": {"cancelled": True},
                })
                continue

            if ws_msg.type == "reset":
                if session is not None:
                    session.reset()
                await websocket.send_json({
                    "type": "reset",
                    "data": {"session_id": session_id},
                })
                continue

            # Handle prompt
            if ws_msg.type == "prompt":
                if not ws_msg.prompt:
                    await websocket.send_json({
                        "type": "error",
                        "data": {"error": "No prompt provided"},
                    })
                    continue

                # Resolve or create session
                model = None
                if ws_msg.model:
                    try:
                        model = resolve_model(ws_msg.model)
                    except KeyError as e:
                        await websocket.send_json({
                            "type": "error",
                            "data": {"error": str(e)},
                        })
                        continue

                thinking_level = ThinkingLevel(
                    ws_msg.thinking_level or "off"
                )

                session = manager.get_or_create_session(
                    session_id=ws_msg.session_id or session_id,
                    model=model,
                    thinking_level=thinking_level,
                    tools=get_default_tools() or None,
                )
                session_id = session.session_id

                # Update model if changed
                if model is not None:
                    session.agent.set_model(model)
                session.agent._context.thinking_level = thinking_level

                # Stream events back to the client
                api_agent = ApiAgent(session.agent)

                async def send_event(event: dict[str, Any]) -> None:
                    """Send an event dict as a WebSocket JSON message."""
                    event.setdefault("data", {})
                    event["data"]["session_id"] = session_id
                    await websocket.send_json(event, default=str)

                try:
                    await api_agent.websocket_loop(ws_msg.prompt, send_event)
                except Exception as e:
                    await websocket.send_json({
                        "type": "error",
                        "data": {"error": str(e)},
                    })

    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_json({
                "type": "error",
                "data": {"error": f"Server error: {e}"},
            })
        except Exception:
            pass
    finally:
        # Clean up session if it was temporary
        pass
