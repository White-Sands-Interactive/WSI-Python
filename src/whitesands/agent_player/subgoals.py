"""The offline copy of the platform's subgoal tools. Limits and texts match the hosted loop."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

MAX_ACTIVE = 8
MAX_CHARACTERS = 240
MAX_NOTES = 5
MAX_CALLS_PER_TURN = 4

SUBGOAL_INSTRUCTIONS = (
    "Subgoals last until you complete them, and only while this session is alive. "
    "The session goal stays for the whole session. "
    "Call add_subgoal to add one, update_subgoal to record progress, and complete_subgoal to retire it. "
    "Those calls are not a game move. After them, call exactly one game action."
)


def _tool(name: str, description: str, properties: dict[str, Any]) -> dict[str, Any]:
    return {
        "name": name,
        "description": description,
        "inputSchema": {
            "type": "object",
            "properties": properties,
            "required": list(properties),
            "additionalProperties": False,
        },
    }


def _tools(ids: list[str]) -> list[dict[str, Any]]:
    """The active ids are listed, so a model can only pick a real one."""
    subgoal_id: dict[str, Any] = {"type": "string", "enum": ids} if ids else {"type": "string"}
    return [
        _tool(
            "add_subgoal",
            "Add a subgoal for this session. It stays until you complete it. This is not a game move.",
            {"objective": {"type": "string", "description": "What this subgoal is, in one sentence."}},
        ),
        _tool(
            "update_subgoal",
            "Record progress on an active subgoal. This is not a game move.",
            {
                "id": subgoal_id,
                "progress": {"type": "string", "description": "What has happened toward this subgoal."},
            },
        ),
        _tool(
            "complete_subgoal",
            "Complete an active subgoal and drop it. This is not a game move.",
            {"id": subgoal_id},
        ),
    ]


def is_subgoal_tool(name: str) -> bool:
    return name in ("add_subgoal", "update_subgoal", "complete_subgoal")


@dataclass(frozen=True)
class SubgoalOutcome:
    text: str
    id: str | None = None
    error: str | None = None


@dataclass
class _Item:
    id: str
    objective: str
    notes: list[str] = field(default_factory=list)


class SubgoalBoard:
    """One session's active subgoals. Completing one removes it."""

    def __init__(self) -> None:
        self._items: list[_Item] = []
        self._next = 0
        self._calls = 0

    def begin_turn(self) -> None:
        self._calls = 0

    @property
    def open(self) -> bool:
        return self._calls < MAX_CALLS_PER_TURN

    def tools(self) -> list[dict[str, Any]]:
        return _tools([item.id for item in self._items]) if self.open else []

    def list_text(self) -> str:
        if not self._items:
            return "Active subgoals: none."
        lines = ["Active subgoals:"]
        for item in self._items:
            lines.append(f"{item.id}. {item.objective}")
            lines.append(f"   progress: {'; '.join(item.notes) or 'none'}")
        return "\n".join(lines)

    def apply(self, name: str, args: dict[str, Any]) -> SubgoalOutcome:
        """Run one subgoal call. A refused call still counts toward the per-turn cap."""
        if not self.open:
            return _refuse("subgoal tools are closed for this turn")
        self._calls += 1
        if name == "add_subgoal":
            return self._add(_arg_text(args.get("objective")))
        subgoal_id = _arg_text(args.get("id"))
        if not subgoal_id:
            return _refuse("id is required")
        if name == "update_subgoal":
            return self._update(subgoal_id, _arg_text(args.get("progress")))
        return self._complete(subgoal_id)

    def _add(self, objective: str) -> SubgoalOutcome:
        if not objective:
            return _refuse("objective is required")
        if len(objective) > MAX_CHARACTERS:
            return _refuse(f"objective must be {MAX_CHARACTERS} characters or less")
        if len(self._items) >= MAX_ACTIVE:
            return _refuse(f"{MAX_ACTIVE} active subgoals is the maximum. Complete one before adding another.")
        self._next += 1
        item = _Item(str(self._next), objective)
        self._items.append(item)
        return SubgoalOutcome(f"Added subgoal {item.id}: {objective}.", item.id)

    def _update(self, subgoal_id: str, progress: str) -> SubgoalOutcome:
        if not progress:
            return _refuse("progress is required")
        if len(progress) > MAX_CHARACTERS:
            return _refuse(f"progress must be {MAX_CHARACTERS} characters or less")
        item = self._find(subgoal_id)
        if item is None:
            return _refuse(f"no active subgoal with id {subgoal_id}", subgoal_id)
        item.notes = [*item.notes, progress][-MAX_NOTES:]
        return SubgoalOutcome(f"Updated subgoal {subgoal_id}.", subgoal_id)

    def _complete(self, subgoal_id: str) -> SubgoalOutcome:
        item = self._find(subgoal_id)
        if item is None:
            return _refuse(f"no active subgoal with id {subgoal_id}", subgoal_id)
        self._items.remove(item)
        text = f"Completed subgoal {subgoal_id} ({item.objective}). It is no longer active."
        return SubgoalOutcome(text, subgoal_id)

    def _find(self, subgoal_id: str) -> _Item | None:
        return next((item for item in self._items if item.id == subgoal_id), None)


def _refuse(error: str, subgoal_id: str | None = None) -> SubgoalOutcome:
    return SubgoalOutcome(error, subgoal_id, error)


def _arg_text(value: Any) -> str:
    """Models sometimes send an id as a number."""
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return ""
    return str(int(value)) if value >= 0 and value == int(value) else ""
