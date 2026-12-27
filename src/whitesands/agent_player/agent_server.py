"""One in-process MCP server and one outbound connection to the platform.

Every start() is its own session. The game calls turn() to decide whose turn
it is. The platform chooses the action.
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import re
import uuid
from dataclasses import dataclass
from typing import Any, Callable

from whitesands.agent_player.errors import ConnectionLostError, SessionEndedError, TurnFailedError
from whitesands.agent_player.events import AgentEvent
from whitesands.agent_player.logger import log
from whitesands.agent_player.mcp import InMemoryTransport, SessionActionLog, SessionMcpServer
from whitesands.agent_player.memory import SessionMemory, default_memory_path
from whitesands.agent_player.platform_connection import PlatformConnection
from whitesands.agent_player.protocol import (
    DEFAULT_AGENT_INSTRUCTIONS,
    PLATFORM_URL,
    Relationship,
    Step,
    Subgoal,
    TokenUsage,
    TurnReport,
    relationships_from_wire,
    turn_report_from_wire,
)
from whitesands.agent_player.reflect import reflect_player
from whitesands.agent_player.turn_gate import TurnGate

DEFAULT_TURN_TIMEOUT_MS = 60_000
MAX_ACTIONS_PER_TURN = 4
MAX_SUBGOAL_NOTES = 5
_CHARACTER_ID = re.compile(
    r"^[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$"
)

EventListener = Callable[[AgentEvent], None]


@dataclass(frozen=True)
class TurnResult:
    """What the agent did on one granted turn."""

    action: str
    args: dict[str, Any]
    result: Any
    attempts: int
    usage: TokenUsage
    steps: list[Step] | None = None


@dataclass
class StartSession:
    """What an inline platform receives for one player."""

    session_id: str
    session_token: str
    name: str
    tools: list[dict[str, Any]]
    instructions: str
    transport: Any
    on_turn_result: Callable[[TurnReport], None]
    goal: str | None = None
    player_id: str = ""
    logger: Any = None
    on_event: Callable[[AgentEvent], None] | None = None
    on_usage: Callable[[int], Any] | None = None
    max_actions: int | None = None
    subgoals: bool | None = None


class AgentHandle:
    """One started player. turn() grants that character one chance to act."""

    def __init__(
        self,
        session_id: str,
        turn: Callable[..., Any],
        stop: Callable[[], Any],
        on: Callable[[EventListener], Callable[[], None]],
        observe: Callable[[str, str | None], None],
        relationships: Callable[[], dict[str, Relationship]],
        subgoals: Callable[[], list[Subgoal]],
        is_busy: Callable[[], bool],
    ) -> None:
        self.session_id = session_id
        self._turn = turn
        self._stop = stop
        self._on = on
        self._observe = observe
        self._relationships = relationships
        self._subgoals = subgoals
        self._is_busy = is_busy

    async def turn(self, *, timeout_ms: int | None = None, signal: Any = None) -> TurnResult:
        """Grant this session one turn.

        Resolves with what the agent did, or raises after a second failed
        action, a timeout, or a lost connection.
        """
        return await self._turn(timeout_ms=timeout_ms, signal=signal)

    async def stop(self) -> None:
        """Stop the remote agent for this session. The AgentServer stays up."""
        await self._stop()

    def on(self, listener: EventListener) -> Callable[[], None]:
        """Subscribe to this session's action, retry, and failure events."""
        return self._on(listener)

    def observe(self, text: str, about: str | None = None) -> None:
        """Tell the character about something, without starting a turn.

        The platform keeps it when this session was started with ``memory=True``.
        An empty text, a session that is not keeping platform memory, or a socket
        that is down drops the event.
        """
        self._observe(text, about)

    def relationships(self) -> dict[str, Relationship]:
        """How this character feels about each person, keyed by lower-case name."""
        return self._relationships()

    def subgoals(self) -> list[Subgoal]:
        """The subgoals the model is working on in this session."""
        return self._subgoals()

    def is_busy(self) -> bool:
        """True while a turn is being played."""
        return self._is_busy()


class _Session:
    def __init__(
        self,
        session_id: str,
        token: str,
        name: str,
        gate: TurnGate,
        server: SessionMcpServer,
    ) -> None:
        self.id = session_id
        self.token = token
        self.name = name
        self.gate = gate
        self.server = server
        self.listeners: set[EventListener] = set()
        self.mux: Any = None
        self.memory = False
        self.relationships: dict[str, Relationship] = {}
        self.subgoals: list[Subgoal] = []
        self.actions: SessionActionLog | None = None


class AgentServer:
    def __init__(
        self,
        *,
        platform_key: str | None = None,
        platform_url: str | None = None,
        inline: Any = None,
        instructions: str | None = None,
        turn_timeout_ms: int | None = None,
        on_event: EventListener | None = None,
        logger: Any = None,
        memory_path: str | None | bool = None,
    ) -> None:
        resolved_key = platform_key if platform_key is not None else os.environ.get("WSI_PLATFORM_KEY")
        if inline is None and not resolved_key:
            raise RuntimeError(
                "Set WSI_PLATFORM_KEY or pass platform_key, unless an inline platform is provided"
            )
        self._platform_key = resolved_key or "inline"
        self._platform_url = platform_url or PLATFORM_URL
        self._inline = inline
        self._server_instructions = instructions
        self._turn_timeout_ms = turn_timeout_ms
        self._logger = logger
        self._memory_path = memory_path
        self._connection: PlatformConnection | None = None
        self._sessions: dict[str, _Session] = {}
        self._listeners: set[EventListener] = set()
        self._ended: dict[str, Callable[[], Exception]] = {}
        self._background: set[asyncio.Task[Any]] = set()
        self._memory: SessionMemory | None = None
        self._started = False
        self._closing = False
        if on_event is not None:
            self._listeners.add(on_event)

    async def __aenter__(self) -> AgentServer:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        await self.close()

    async def connect(self) -> None:
        """Open the outbound platform connection. No-op for an inline platform."""
        if self._inline is not None or self._started:
            self._started = True
            return
        self._connection = PlatformConnection(
            self._platform_url,
            self._platform_key,
            on_envelope=self._handle_envelope,
            on_disconnect=lambda: self._emit(AgentEvent(type="disconnected")),
            on_reconnect=lambda: self._emit(AgentEvent(type="reconnected")),
            on_session_lost=self._end_session,
            on_error=lambda error: log(self._logger, "error", str(error)),
            on_give_up=self._lose_connection,
            sessions=lambda: [
                {"session_id": session.id, "session_token": session.token}
                for session in self._sessions.values()
            ],
            logger=self._logger,
        )
        await self._connection.connect()
        self._started = True

    async def start(
        self,
        instance: object,
        *,
        name: str | None = None,
        goal: str | None = None,
        instructions: str | None = None,
        player_id: str | None = None,
        memory: bool = False,
        max_actions: int | None = None,
        subgoals: bool | None = None,
        own_instructions: bool = False,
    ) -> AgentHandle:
        """Reflect the player into tools, register a session, and return a handle.

        A connection to the platform uses one key for the whole game. ``player_id``
        is the character UUID from the Players page and is required for that
        connection. The offline test platform does not require one.

        ``memory=True`` keeps memory and relationships on the platform and leaves
        the local ``done`` list off the view. ``max_actions`` is how many game
        actions one turn may play, 1 to 4. ``subgoals=False`` takes the platform's
        subgoal tools away. ``own_instructions=True`` sends only this start's
        ``instructions``, without the default prompt.
        """
        character_id = _require_player_id(player_id, required=self._inline is None)
        _check_max_actions(max_actions)
        await self.connect()
        reflected = reflect_player(instance)
        session_id = str(uuid.uuid4())
        session_token = str(uuid.uuid4())
        gate = TurnGate()
        player_name = name or type(instance).__name__ or "player"
        store = None if memory else self._action_memory()
        actions = SessionActionLog(store, session_id, player_name) if store is not None else None
        server = SessionMcpServer(
            reflected,
            gate,
            name=f"agent-player:{player_name}",
            actions=actions,
        )
        prompt = _join_instructions(
            self._server_instructions,
            instructions,
            own_instructions=own_instructions,
        )
        session = _Session(session_id, session_token, player_name, gate, server)
        session.memory = memory is True
        session.actions = actions

        if self._inline is not None:
            server_transport, client_transport = InMemoryTransport.create_linked_pair()
            await server.connect(server_transport)
            self._sessions[session_id] = session
            await self._inline.start_session(
                StartSession(
                    session_id=session_id,
                    session_token=session_token,
                    name=player_name,
                    tools=reflected.tools,
                    instructions=prompt,
                    transport=client_transport,
                    on_turn_result=gate.complete_turn,
                    goal=goal,
                    player_id=character_id,
                    logger=self._logger,
                    on_event=self._emit,
                    max_actions=max_actions,
                    subgoals=subgoals,
                )
            )
        else:
            connection = self._connection
            if connection is None:
                raise RuntimeError("Not connected")
            mux = connection.create_transport(session_id)
            await server.connect(mux)
            session.mux = mux
            self._sessions[session_id] = session
            started = connection.begin_wait(session_id, "start")
            body: dict[str, Any] = {
                "type": "start_session",
                "sessionId": session_id,
                "sessionToken": session_token,
                "name": player_name,
                "tools": reflected.tools,
                "instructions": prompt,
                "playerId": character_id,
            }
            if goal:
                body["goal"] = goal
            if memory:
                body["memory"] = True
            if max_actions is not None:
                body["maxActions"] = max_actions
            if subgoals is False:
                body["subgoals"] = False
            try:
                connection.send(body)
                ack = await started
            except Exception as exc:
                if not started.done():
                    connection.cancel_wait(session_id, "start")
                if not _closed_during_start(exc):
                    try:
                        await self._stop_session(session_id)
                    except Exception:
                        pass
                raise
            if isinstance(ack, dict):
                session.relationships.update(relationships_from_wire(ack.get("relationships")))

        return self._handle(session_id)

    def on(self, listener: EventListener) -> Callable[[], None]:
        """Subscribe to every session, plus connection events."""
        self._listeners.add(listener)

        def unsubscribe() -> None:
            self._listeners.discard(listener)

        return unsubscribe

    def interrupt(self) -> None:
        """Close the platform socket from any thread.

        A start() blocked on the handshake or on session_started returns
        because the connection closed. Sessions stay in place, and a turn()
        waiting for a turn result keeps waiting. close() stops the sessions.
        """
        connection = self._connection
        if connection is None:
            return
        connection.interrupt()

    async def close(self) -> None:
        """Stop every session and close the platform connection."""
        if self._closing:
            return
        self._closing = True
        try:
            for session_id in list(self._sessions):
                await self._stop_session(session_id)
            if self._inline is not None and hasattr(self._inline, "close"):
                await self._inline.close()
            if self._connection is not None:
                await self._connection.close()
                self._connection = None
            if self._memory is not None:
                self._memory.close()
                self._memory = None
            self._started = False
            if self._background:
                await asyncio.gather(*list(self._background), return_exceptions=True)
        finally:
            self._closing = False

    def _handle(self, session_id: str) -> AgentHandle:
        return AgentHandle(
            session_id,
            lambda **kwargs: self._turn(session_id, **kwargs),
            lambda: self._stop_session(session_id),
            lambda listener: self._on_session(session_id, listener),
            lambda text, about=None: self._observe(session_id, text, about),
            lambda: self._relationships(session_id),
            lambda: self._subgoals(session_id),
            lambda: self._is_busy(session_id),
        )

    async def _turn(self, session_id: str, *, timeout_ms: int | None = None, signal: Any = None) -> TurnResult:
        session = self._sessions.get(session_id)
        if session is None:
            ended = self._ended.get(session_id)
            if ended is not None:
                raise ended()
            raise RuntimeError(f"Unknown session {session_id}")
        if timeout_ms is None:
            timeout_ms = self._turn_timeout_ms if self._turn_timeout_ms is not None else DEFAULT_TURN_TIMEOUT_MS
        outcome = await session.gate.run_turn(timeout_ms=timeout_ms, signal=signal)
        if not outcome.ok:
            if outcome.connection_lost:
                raise ConnectionLostError(outcome.error or "Connection to the platform was lost")
            raise TurnFailedError(outcome.error or "turn failed", outcome.attempt_details)
        return TurnResult(
            action=outcome.action or "unknown",
            args=dict(outcome.args or {}),
            result=outcome.result,
            attempts=outcome.attempts or 1,
            usage=outcome.usage or TokenUsage(),
            steps=outcome.steps,
        )

    def _on_session(self, session_id: str, listener: EventListener) -> Callable[[], None]:
        session = self._sessions.get(session_id)
        if session is None:
            return lambda: None
        session.listeners.add(listener)

        def unsubscribe() -> None:
            session.listeners.discard(listener)

        return unsubscribe

    def _emit(self, event: AgentEvent) -> None:
        session = self._sessions.get(event.session_id) if event.session_id else None
        if session is not None and event.type == "subgoal" and not event.error:
            _apply_subgoal(session.subgoals, event.action, event.args or {})
        for listener in list(self._listeners):
            listener(event)
        if session is None:
            return
        for listener in list(session.listeners):
            listener(event)

    def _lose_connection(self, reason: str) -> None:
        """Reconnecting stopped for good, so no session on this connection can go on."""
        message = f"Connection to the platform was lost: {reason}"
        for session in list(self._sessions.values()):
            self._drop_session(session, lambda: ConnectionLostError(message))
        self._emit(AgentEvent(type="connectionLost", error=reason))

    def _handle_envelope(self, envelope: dict[str, Any]) -> None:
        kind = envelope.get("type")
        session_id = envelope.get("sessionId")
        session = self._sessions.get(session_id) if isinstance(session_id, str) else None
        if kind == "mcp":
            if session is not None and session.mux is not None:
                session.mux.receive(envelope.get("message"))
            return
        if kind == "turn_result":
            if session is not None:
                session.gate.complete_turn(turn_report_from_wire(envelope))
            return
        if kind == "session_event":
            self._emit_wire_event(envelope)
            return
        if kind == "error":
            log(self._logger, "error", str(envelope.get("message") or ""))
            return
        if kind == "session_stopped" and isinstance(session_id, str):
            reason = envelope.get("error")
            self._end_session(session_id, reason if isinstance(reason, str) else None)

    def _end_session(self, session_id: str, reason: str | None) -> None:
        """The platform ended a session this server still holds."""
        session = self._sessions.get(session_id)
        if session is None:
            return
        message = f"The platform ended this session: {reason}" if reason else "The platform ended this session"
        log(self._logger, "warn", f"{session.name}: {message}")
        self._drop_session(session, lambda: SessionEndedError(message))
        event = AgentEvent(type="sessionEnded", session_id=session_id, error=reason or "")
        for listener in list(self._listeners):
            listener(event)
        for listener in list(session.listeners):
            listener(event)

    def _drop_session(self, session: _Session, error: Callable[[], Exception]) -> None:
        """Forget a session that ended on its own. The running turn and every later one raise error()."""
        self._sessions.pop(session.id, None)
        self._ended[session.id] = error
        session.gate.fail_turn(error())
        session.gate.reset()
        if session.actions is not None:
            session.actions.forget()
        self._close_server_soon(session.server)

    def _close_server_soon(self, server: SessionMcpServer) -> None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _close() -> None:
            try:
                await server.close()
            except Exception:
                pass

        task = loop.create_task(_close())
        self._background.add(task)
        task.add_done_callback(self._background.discard)

    def _observe(self, session_id: str, text: str, about: str | None) -> None:
        session = self._sessions.get(session_id)
        connection = self._connection
        if session is None or not session.memory or not text or connection is None or not connection.connected:
            return
        body: dict[str, Any] = {"type": "observe", "sessionId": session_id, "text": text}
        if about:
            body["about"] = about
        try:
            connection.send(body)
        except Exception:
            return

    def _relationships(self, session_id: str) -> dict[str, Relationship]:
        session = self._sessions.get(session_id)
        if session is None:
            return {}
        return dict(session.relationships)

    def _subgoals(self, session_id: str) -> list[Subgoal]:
        session = self._sessions.get(session_id)
        return copy.deepcopy(session.subgoals) if session is not None else []

    def _is_busy(self, session_id: str) -> bool:
        session = self._sessions.get(session_id)
        return session is not None and session.gate.busy

    def _emit_wire_event(self, envelope: dict[str, Any]) -> None:
        session_id = str(envelope.get("sessionId") or "")
        name = envelope.get("event")
        action = envelope.get("action")
        args = envelope.get("args") if isinstance(envelope.get("args"), dict) else None
        if name == "action":
            self._emit(
                AgentEvent(
                    type="action",
                    session_id=session_id,
                    action=str(action or "unknown"),
                    args=dict(args or {}),
                )
            )
            return
        if name == "retry":
            self._emit(
                AgentEvent(
                    type="retry",
                    session_id=session_id,
                    action=str(action or "unknown"),
                    args=dict(args or {}),
                    error=str(envelope.get("error") or "action failed"),
                )
            )
            return
        if name == "subgoal":
            error = envelope.get("error")
            self._emit(
                AgentEvent(
                    type="subgoal",
                    session_id=session_id,
                    action=str(action) if action else None,
                    args=dict(args) if args else None,
                    error=error if isinstance(error, str) and error else None,
                )
            )
            return
        if name in ("memory", "relationship"):
            if envelope.get("error"):
                return
            raw = args or {}
            about = raw.get("about") if isinstance(raw.get("about"), str) else ""
            if name == "memory":
                note = raw.get("note")
                self._emit(
                    AgentEvent(
                        type="memory",
                        session_id=session_id,
                        about=about,
                        note="" if note is None else str(note),
                    )
                )
                return
            label = str(raw.get("label") or "stranger")
            because = str(raw.get("because") or "")
            session = self._sessions.get(session_id)
            if session is not None:
                session.relationships[about.lower()] = Relationship(
                    about=about,
                    affinity=_whole(raw.get("affinity")),
                    label=label,
                    note=because or None,
                )
            self._emit(
                AgentEvent(
                    type="relationship",
                    session_id=session_id,
                    about=about,
                    affinity=_whole(raw.get("affinity")),
                    label=label,
                    change=_whole(raw.get("change")),
                    because=because,
                )
            )
            return
        if name != "turnFailed":
            return
        self._emit(
            AgentEvent(
                type="turnFailed",
                session_id=session_id,
                error=str(envelope.get("error") or "turn failed"),
                action=str(action) if action else None,
                args=dict(args) if args else None,
            )
        )

    async def _stop_session(self, session_id: str) -> None:
        session = self._sessions.pop(session_id, None)
        if session is None:
            return
        session.gate.reset()
        if session.actions is not None:
            session.actions.forget()
        if self._inline is not None:
            await self._inline.stop_session(session_id)
        elif self._connection is not None:
            connection = self._connection
            waiter = connection.begin_wait(session_id, "stop")
            try:
                connection.send({"type": "stop_session", "sessionId": session_id})
            except Exception:
                connection.cancel_wait(session_id, "stop")
            try:
                await waiter
            except Exception:
                pass
        try:
            await session.server.close()
        except Exception:
            pass

    def _action_memory(self) -> SessionMemory | None:
        if self._memory_path is False:
            return None
        if self._memory is None:
            path = self._memory_path if isinstance(self._memory_path, str) else default_memory_path()
            self._memory = SessionMemory(path)
        return self._memory


def _require_player_id(raw: str | None, *, required: bool) -> str:
    character_id = raw.strip() if isinstance(raw, str) else ""
    if not character_id:
        if required:
            raise RuntimeError("playerId is required. Copy the character ID from the web app")
        return ""
    if _CHARACTER_ID.fullmatch(character_id) is None:
        raise RuntimeError(
            "playerId "
            + json.dumps(character_id)
            + " is not a character ID. Copy the ID from the character in the web app"
        )
    return character_id


def _check_max_actions(value: Any) -> None:
    if value is None:
        return
    if isinstance(value, bool) or not isinstance(value, int) or not 1 <= value <= MAX_ACTIONS_PER_TURN:
        raise ValueError(f"max_actions must be from 1 to {MAX_ACTIONS_PER_TURN}")


def _apply_subgoal(subgoals: list[Subgoal], action: str | None, args: dict[str, Any]) -> None:
    """Keep the handle's list in step with the platform's subgoal board."""
    subgoal_id = str(args.get("id") or "")
    if not subgoal_id:
        return
    if action == "add_subgoal":
        subgoals.append(Subgoal(subgoal_id, str(args.get("objective") or "").strip()))
        return
    subgoal = next((item for item in subgoals if item.id == subgoal_id), None)
    if subgoal is None:
        return
    if action == "complete_subgoal":
        subgoals.remove(subgoal)
    elif action == "update_subgoal":
        note = str(args.get("progress") or "").strip()
        subgoal.progress = [*subgoal.progress, note][-MAX_SUBGOAL_NOTES:]


def _closed_during_start(error: BaseException) -> bool:
    return isinstance(error, RuntimeError) and str(error) == "platform connection closed"


def _whole(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return int(value)


def _join_instructions(
    server_instructions: str | None,
    start_instructions: str | None,
    *,
    own_instructions: bool = False,
) -> str:
    if own_instructions:
        return start_instructions or ""
    base = DEFAULT_AGENT_INSTRUCTIONS if server_instructions is None else server_instructions
    parts = [part for part in (base, start_instructions) if part]
    return "\n\n".join(parts)
