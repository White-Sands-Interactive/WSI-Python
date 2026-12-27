"""Events emitted while a session acts, or while the platform connection changes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class AgentEvent:
    """One action, retry, failure, memory change, or connection change.

    ``disconnected``, ``reconnected``, and ``connectionLost`` have no session
    id. The other events do. ``type`` is ``action``, ``retry``, ``turnFailed``, ``subgoal``,
    ``memory``, ``relationship``, ``sessionEnded``, ``disconnected``,
    ``reconnected``, or ``connectionLost``. After ``connectionLost`` the SDK has
    stopped trying to reconnect, and every session has ended.
    """

    type: str
    session_id: str | None = None
    action: str | None = None
    args: dict[str, Any] | None = None
    error: str | None = None
    about: str | None = None
    note: str | None = None
    affinity: int | None = None
    label: str | None = None
    change: int | None = None
    because: str | None = None
