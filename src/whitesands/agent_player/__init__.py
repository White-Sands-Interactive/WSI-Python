"""Start a remote game agent from a player class.

The SDK publishes the class as tools. The model runs on the platform, so the
game process never holds the model key.
"""

from whitesands.agent_player.agent_server import AgentHandle, AgentServer, TurnResult
from whitesands.agent_player.reflect import bind_dynamic
from whitesands.agent_player.errors import (
    ConnectionLostError,
    PlatformAuthError,
    ProtocolVersionError,
    SessionEndedError,
    TurnFailedError,
    TurnTimeoutError,
)
from whitesands.agent_player.events import AgentEvent
from whitesands.agent_player.protocol import Attempt, Relationship, Step, Subgoal, TokenUsage
from whitesands.agent_player.turn_gate import AbortSignal
from whitesands.agent_player.world import Activity, Body, Character, CharacterAction, Need, World

__version__ = "1.4.0"

__all__ = [
    "AbortSignal",
    "Activity",
    "AgentEvent",
    "AgentHandle",
    "AgentServer",
    "Attempt",
    "Body",
    "Character",
    "CharacterAction",
    "ConnectionLostError",
    "Need",
    "PlatformAuthError",
    "ProtocolVersionError",
    "Relationship",
    "SessionEndedError",
    "Step",
    "Subgoal",
    "TokenUsage",
    "TurnFailedError",
    "TurnResult",
    "TurnTimeoutError",
    "World",
    "bind_dynamic",
]
