# Changelog

## 1.3.0

- A platform session requires `player_id`, the character UUID from the web app. One platform key covers every character in the game. `start_session` sends that id as `playerId`. The offline test platform does not require one. A character this key cannot play fails `start()` with the platform's reason.
- `start()` takes `memory`, `max_actions`, `subgoals`, and `own_instructions`. `memory=True` keeps memory and relationships on the platform, leaves the local `done` list off the view, and adds `observe()` and `relationships()`.
- `turn()` includes `steps` when one turn played more than one game action. Subgoal calls are not steps. The platform owns `add_subgoal`, `update_subgoal`, and `complete_subgoal`. The SDK passes `subgoals` and emits a `subgoal` event.
- `session_stopped` for a session this process did not stop, or a refused resume, raises `SessionEndedError` from the turn in flight and from later `turn()` calls, and emits `sessionEnded`.

## 1.2.0

- `bind_dynamic` registers a tool from a name, description, argument schema, and callback.
- `AgentServer.interrupt()` closes the platform socket from another thread. Sessions stay until `close()`, and an in-flight `turn()` keeps waiting.

## 1.1.1

- `examples/tictactoe.py` lets you play X while the agent plays O by calling `place`.
- `examples/station.py` is a station shift. You and the crew walk, talk, and close faults.

## 1.1.0

- The SDK connects to `wss://api.whitesandsint.com`. The address is not configurable.

## 1.0.0

First release of the Python agent player SDK. It speaks the same protocol as `@whitesands/agent-player` 1.0.0 and `WhiteSands.AgentPlayer` 1.0.0.

- `AgentServer` reads `WSI_PLATFORM_KEY` and connects to `wss://api.whitesandsint.com`.
- Player classes become tools. Argument schemas are declared on `agent`.
- `turn()` returns the action, arguments, result, attempt count, and token usage.
- Typed errors, event listeners, turn timeouts, abort signals, and `async with`.
- Reconnect with session resume, heartbeat, and a protocol version handshake.
- `create_test_platform` runs the production loop offline.
- Action history is written to `.wsi/agent-memory.sqlite`. Pass `memory_path=False` to turn it off.
