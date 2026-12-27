"""Wire protocol between AgentServer and the platform. Version 1.

The Node and C# SDKs speak this same version. A change to the wire format has
to land in every copy. Game code uses AgentServer and does not import this module.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

PROTOCOL_VERSION = 1
SDK_VERSION = "1.4.0"

# How long a disconnected session can be resumed. Shared by both sides.
SESSION_RESUME_GRACE_MS = 30_000

# MCP revision echoed during initialize. Matches the platform client.
MCP_PROTOCOL_VERSION = "2025-06-18"

PLATFORM_URL = "wss://api.whitesandsint.com"

SEE_DESCRIPTION = (
    "Read the current game view for this player. Prefer wait, which returns this after the game grants a turn."
)
WAIT_DESCRIPTION = "Block until the game calls turn() for this session, then return the current see() view."

DEFAULT_AGENT_INSTRUCTIONS = "\n".join(
    [
        "You are a remote game agent. Tools are provided by the game.",
        # The platform calls wait and see itself and never offers them to the model. Telling the model to call wait
        # made most turns spend their retry on "wait is not an action".
        "Each turn starts with a message that holds the current view of the game. Reply by calling exactly one of your action tools. The platform reads the game for you: wait and see are not tools you can call.",
        "The view's done list is what this character has already called in this session, oldest first. Use it when choosing the next action.",
        "If an action tool returns an error, retry once with a corrected action. A second failure ends the turn as failed.",
    ]
)


@dataclass
class TokenUsage:
    prompt_tokens: int = 0
    completion_tokens: int = 0


@dataclass(frozen=True)
class Attempt:
    action: str
    args: dict[str, Any]
    error: str


@dataclass(frozen=True)
class Step:
    """One game action inside a turn that played more than one."""

    action: str
    args: dict[str, Any]
    result: Any = None
    error: str | None = None


@dataclass
class Subgoal:
    """One active subgoal the model set for this session. progress holds its newest notes, oldest first."""

    id: str
    objective: str
    progress: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Relationship:
    """How a character feels about one person. affinity runs from -100 to 100."""

    about: str
    affinity: int
    label: str
    note: str | None = None


@dataclass
class TurnReport:
    ok: bool
    error: str | None = None
    action: str | None = None
    args: dict[str, Any] | None = None
    result: Any = None
    attempts: int = 0
    attempt_details: list[Attempt] = field(default_factory=list)
    usage: TokenUsage | None = None
    connection_lost: bool = False
    steps: list[Step] | None = None


def turn_report_from_wire(data: dict[str, Any]) -> TurnReport:
    """Read a turn_result object. Wire fields stay camelCase."""
    usage_raw = data.get("usage")
    usage = None
    if isinstance(usage_raw, dict):
        usage = TokenUsage(
            int(usage_raw.get("promptTokens") or 0),
            int(usage_raw.get("completionTokens") or 0),
        )
    details: list[Attempt] = []
    for item in data.get("attemptDetails") or []:
        if not isinstance(item, dict):
            continue
        args = item.get("args")
        details.append(
            Attempt(
                action=str(item.get("action") or ""),
                args=dict(args) if isinstance(args, dict) else {},
                error=str(item.get("error") or ""),
            )
        )
    args = data.get("args")
    return TurnReport(
        ok=bool(data.get("ok")),
        error=data.get("error") if isinstance(data.get("error"), str) else None,
        action=data.get("action") if isinstance(data.get("action"), str) else None,
        args=dict(args) if isinstance(args, dict) else None,
        result=data.get("result"),
        attempts=int(data.get("attempts") or 0),
        attempt_details=details,
        usage=usage,
        connection_lost=bool(data.get("connectionLost")),
        steps=_steps_from_wire(data.get("steps")),
    )


def relationships_from_wire(data: Any) -> dict[str, Relationship]:
    """Read session_started.relationships, keyed by about in lower case."""
    found: dict[str, Relationship] = {}
    if not isinstance(data, list):
        return found
    for item in data:
        if not isinstance(item, dict):
            continue
        about = item.get("about")
        if not isinstance(about, str):
            continue
        note = item.get("note")
        found[about.lower()] = Relationship(
            about=about,
            affinity=_whole(item.get("affinity")),
            label=str(item.get("label") or "stranger"),
            note=note if isinstance(note, str) and note else None,
        )
    return found


def _steps_from_wire(data: Any) -> list[Step] | None:
    if not isinstance(data, list) or not data:
        return None
    steps: list[Step] = []
    for item in data:
        if not isinstance(item, dict):
            continue
        args = item.get("args")
        error = item.get("error")
        steps.append(
            Step(
                action=str(item.get("action") or ""),
                args=dict(args) if isinstance(args, dict) else {},
                result=item.get("result"),
                error=error if isinstance(error, str) and error else None,
            )
        )
    return steps or None


def _whole(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0
    return int(value)
