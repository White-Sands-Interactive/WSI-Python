"""Per-session loop: wait, read the view, ask the model, play its actions, retry once.

Subgoal calls are applied here and are not a move.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Protocol

from whitesands.agent_player.events import AgentEvent
from whitesands.agent_player.logger import log
from whitesands.agent_player.mcp import InMemoryTransport, McpClient, SessionMuxTransport, ToolPayload
from whitesands.agent_player.protocol import Attempt, Step, TokenUsage, TurnReport
from whitesands.agent_player.subgoals import SUBGOAL_INSTRUCTIONS, SubgoalBoard, is_subgoal_tool

Transport = InMemoryTransport | SessionMuxTransport


@dataclass(frozen=True)
class ToolCall:
    name: str
    arguments: dict[str, Any]

    @staticmethod
    def from_value(value: ToolCall | dict[str, Any]) -> ToolCall:
        if isinstance(value, ToolCall):
            return value
        arguments = value.get("arguments") or {}
        return ToolCall(str(value["name"]), dict(arguments) if isinstance(arguments, dict) else {})


@dataclass(frozen=True)
class ModelDecision:
    """tool_calls holds every call when the model made more than one, and then replaces tool_call."""

    tool_call: ToolCall
    usage: TokenUsage
    tool_calls: list[ToolCall] | None = None


class ModelClient(Protocol):
    """Ask the model for its next tool call. Raising fails the turn, not the session."""

    async def decide(
        self,
        *,
        instructions: str,
        tools: list[dict[str, Any]],
        messages: list[dict[str, Any]],
    ) -> ModelDecision: ...


# One entry per model decision. A list plays several actions in one turn, up to max_actions.
ScriptEntry = ToolCall | dict[str, Any] | list[ToolCall | dict[str, Any]]


class _ModelRequestError(Exception):
    """The model could not answer. This turn fails and the next one asks it again."""


@dataclass(frozen=True)
class _Played:
    error: str | None = None
    result: ToolPayload | None = None


@dataclass
class SessionLoop:
    """Same wait, act, and retry loop the hosted platform runs. No network."""

    session_id: str
    transport: Transport
    instructions: str
    model: ModelClient
    on_turn_result: Callable[[TurnReport], None]
    goal: str | None = None
    logger: Any = None
    on_usage: Callable[[int], Awaitable[None] | None] | None = None
    on_event: Callable[[dict[str, Any]], None] | None = None
    max_actions: int | None = None
    subgoals: bool | None = None
    _board: SubgoalBoard = field(default_factory=SubgoalBoard, init=False, repr=False)
    _client: McpClient | None = field(default=None, init=False, repr=False)
    _stopped: bool = field(default=False, init=False, repr=False)
    _run_task: Any = field(default=None, init=False, repr=False)

    async def start(self) -> None:
        if self._run_task is not None:
            return
        client = McpClient()
        await client.connect(self.transport)
        self._client = client
        self._run_task = asyncio.create_task(self._guarded())

    async def stop(self) -> None:
        self._stopped = True
        client = self._client
        self._client = None
        if client is not None:
            try:
                await client.close()
            except Exception:
                pass
        task = self._run_task
        self._run_task = None
        if task is not None:
            task.cancel()
            try:
                await task
            except (asyncio.CancelledError, Exception):
                pass

    async def _guarded(self) -> None:
        try:
            await self._run()
        except asyncio.CancelledError:
            return
        except Exception as exc:
            if self._stopped:
                return
            message = str(exc) or exc.__class__.__name__
            log(self.logger, "error", f"session {self.session_id} crashed: {message}")
            self.on_turn_result(TurnReport(ok=False, error=message, attempts=0))

    async def _run(self) -> None:
        client = self._client
        if client is None:
            return
        listed = await client.list_tools()
        action_tools = [tool for tool in listed if self._is_move(tool["name"])]
        while not self._stopped:
            view = await self._call_tool("wait", {})
            if self._stopped:
                break
            if view.is_error:
                self.on_turn_result(TurnReport(ok=False, error=view.text, attempts=0))
                continue
            usage = TokenUsage(0, 0)
            attempts: list[Attempt] = []
            try:
                report = await self._play_turn(action_tools, view.text, usage, attempts)
            except _ModelRequestError as exc:
                log(self.logger, "warn", f"session {self.session_id}: {exc}")
                report = TurnReport(
                    ok=False, error=str(exc), attempts=len(attempts), attempt_details=attempts, usage=usage
                )
            self.on_turn_result(report)

    async def _play_turn(
        self,
        action_tools: list[dict[str, Any]],
        view: str,
        usage: TokenUsage,
        attempts: list[Attempt],
    ) -> TurnReport:
        """One turn: subgoal calls are free, and the first action gets one retry."""
        self._board.begin_turn()
        messages: list[dict[str, Any]] = [{"role": "user", "content": self._turn_prompt(view)}]
        while True:
            moves: list[ToolCall] = []
            for call in await self._decide(action_tools, messages, usage):
                if self._subgoals_on and is_subgoal_tool(call.name) and self._board.open:
                    messages.extend(self._use_subgoal(call))
                else:
                    moves.append(call)
            if not moves:
                continue
            first, *rest = moves[: self.max_actions or 1]
            played = await self._play(first)
            if played.error is None:
                steps = [Step(first.name, first.arguments, _json(played))]
                # A later action that fails ends the turn. The ones before it stand.
                for call in rest:
                    later = await self._play(call)
                    steps.append(Step(call.name, call.arguments, _json(later), later.error))
                    if later.error is not None:
                        break
                return TurnReport(
                    ok=True,
                    action=first.name,
                    args=first.arguments,
                    result=_json(played),
                    attempts=len(attempts) + 1,
                    usage=usage,
                    steps=steps if len(steps) > 1 else None,
                )

            if attempts and not self._is_move(first.name):
                error = f"Retry returned {first.name} instead of an action (after: {attempts[0].error})"
                self._emit({"event": "turnFailed", "error": error})
                return TurnReport(ok=False, error=error, attempts=1, attempt_details=attempts, usage=usage)

            retrying = not attempts
            attempts.append(Attempt(first.name, first.arguments, played.error))
            event = {"action": first.name, "args": first.arguments, "error": played.error}
            if not retrying:
                log(self.logger, "warn", f"session {self.session_id} retry {first.name} failed: {played.error}")
                self._emit({"event": "turnFailed", **event})
                return TurnReport(ok=False, error=played.error, attempts=2, attempt_details=attempts, usage=usage)
            log(
                self.logger,
                "warn",
                f"session {self.session_id} action {first.name} failed: {played.error}; retrying once",
            )
            self._emit({"event": "retry", **event})
            text = played.result.text if played.result is not None else ""
            messages.extend(_retry_messages(first, text or played.error, played.error, view))

    @property
    def _subgoals_on(self) -> bool:
        return self.subgoals is not False

    def _is_move(self, name: str) -> bool:
        """wait and see are how the loop reads state, and subgoal calls are bookkeeping. Neither is a move."""
        return name not in ("wait", "see") and not (self._subgoals_on and is_subgoal_tool(name))

    async def _play(self, call: ToolCall) -> _Played:
        if call.name in ("wait", "see"):
            return _Played(error=f"{call.name} is not an action")
        if not self._is_move(call.name):
            return _Played(error="subgoal tools are closed for this turn")
        self._emit({"event": "action", "action": call.name, "args": call.arguments})
        result = await self._call_tool(call.name, call.arguments)
        return _Played(_tool_error_message(result) if result.is_error else None, result)

    def _use_subgoal(self, call: ToolCall) -> list[dict[str, Any]]:
        outcome = self._board.apply(call.name, call.arguments)
        args = {**call.arguments, "id": outcome.id} if outcome.id else dict(call.arguments)
        self._emit({"event": "subgoal", "action": call.name, "args": args, "error": outcome.error})
        messages: list[dict[str, Any]] = [
            {"role": "assistant", "content": _called(call)},
            {
                "role": "tool",
                "name": call.name,
                "content": f"{outcome.text}\n\n{self._board.list_text()}",
                "isError": outcome.error is not None,
            },
        ]
        if not self._board.open:
            messages.append(
                {
                    "role": "user",
                    "content": "Subgoal tools are closed for this turn. Call exactly one game action. "
                    "Do not call wait or see.",
                }
            )
        return messages

    def _turn_prompt(self, view: str) -> str:
        if not self._subgoals_on:
            return f"It is your turn. Current view:\n{view}\nCall exactly one action tool."
        return "\n".join(
            [
                "It is your turn. Current view:",
                view,
                "",
                self._board.list_text(),
                "",
                "You may call add_subgoal, update_subgoal, or complete_subgoal. Those are not a move.",
                "Otherwise call exactly one action tool.",
            ]
        )

    def _prompt(self) -> str:
        parts = [self.instructions]
        if self.goal:
            parts.append(f"Your goal: {self.goal}")
        if self._subgoals_on:
            parts.append(SUBGOAL_INSTRUCTIONS)
        if (self.max_actions or 1) > 1:
            parts.append(
                f"You may call up to {self.max_actions} action tools in one reply. "
                "They run in the order you call them, so you can speak and then act."
            )
        return "\n\n".join(part for part in parts if part)

    async def _decide(
        self,
        action_tools: list[dict[str, Any]],
        messages: list[dict[str, Any]],
        usage: TokenUsage,
    ) -> list[ToolCall]:
        try:
            decision = await self.model.decide(
                instructions=self._prompt(),
                tools=[*action_tools, *self._board.tools()] if self._subgoals_on else action_tools,
                messages=messages,
            )
        except Exception as exc:
            raise _ModelRequestError(f"model request failed: {str(exc) or exc.__class__.__name__}") from exc
        usage.prompt_tokens += decision.usage.prompt_tokens
        usage.completion_tokens += decision.usage.completion_tokens
        total = decision.usage.prompt_tokens + decision.usage.completion_tokens
        if self.on_usage is not None:
            maybe = self.on_usage(total)
            if maybe is not None:
                await maybe
        return decision.tool_calls or [decision.tool_call]

    async def _call_tool(self, name: str, args: dict[str, Any]) -> ToolPayload:
        client = self._client
        if client is None:
            raise RuntimeError("Client not connected")
        return await client.call_tool(name, args)

    def _emit(self, event: dict[str, Any]) -> None:
        if self.on_event is not None:
            self.on_event(event)


def loop_event_to_agent_event(session_id: str, event: dict[str, Any]) -> AgentEvent:
    name = event.get("event")
    if name == "action":
        return AgentEvent(
            type="action",
            session_id=session_id,
            action=event.get("action") or "unknown",
            args=dict(event.get("args") or {}),
        )
    if name == "retry":
        return AgentEvent(
            type="retry",
            session_id=session_id,
            action=event.get("action") or "unknown",
            args=dict(event.get("args") or {}),
            error=event.get("error") or "action failed",
        )
    action = event.get("action")
    args = event.get("args")
    if name == "subgoal":
        return AgentEvent(
            type="subgoal",
            session_id=session_id,
            action=action or None,
            args=dict(args) if args else None,
            error=event.get("error") or None,
        )
    return AgentEvent(
        type="turnFailed",
        session_id=session_id,
        error=event.get("error") or "turn failed",
        action=action if action else None,
        args=dict(args) if isinstance(args, dict) else None,
    )


def _json(played: _Played) -> Any:
    return played.result.json if played.result is not None else None


def _called(call: ToolCall) -> str:
    return f"Called {call.name}({json.dumps(call.arguments, separators=(',', ':'), ensure_ascii=False)})"


def _retry_messages(call: ToolCall, result: str, error: str, view: str) -> list[dict[str, Any]]:
    return [
        {"role": "assistant", "content": _called(call)},
        {"role": "tool", "name": call.name, "content": result, "isError": True},
        {
            "role": "user",
            "content": "\n".join(
                [
                    f"Action {call.name} failed: {error}",
                    "Retry once with a different legal action (or different arguments).",
                    "Do not repeat the same failing call. Do not call wait or see.",
                    f"Current view was:\n{view}",
                ]
            ),
        },
    ]


def _tool_error_message(result: ToolPayload) -> str:
    if isinstance(result.json, dict) and "error" in result.json:
        return str(result.json["error"])
    return result.text


def create_scripted_model(script: list[ScriptEntry]) -> ModelClient:
    """Return predetermined tool calls in order. When the queue is exhausted, always return wait."""
    entries = [
        [ToolCall.from_value(call) for call in (entry if isinstance(entry, list) else [entry])] for entry in script
    ]
    index = {"value": 0}

    class _Scripted:
        async def decide(
            self,
            *,
            instructions: str,
            tools: list[dict[str, Any]],
            messages: list[dict[str, Any]],
        ) -> ModelDecision:
            del instructions, tools, messages
            cursor = index["value"]
            index["value"] = cursor + 1
            calls = entries[cursor] if cursor < len(entries) else []
            first = calls[0] if calls else ToolCall("wait", {})
            return ModelDecision(first, TokenUsage(1, 1), calls if len(calls) > 1 else None)

    return _Scripted()
