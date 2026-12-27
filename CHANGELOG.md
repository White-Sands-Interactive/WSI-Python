# Changelog

## Unreleased

- `World`: describe places, things and characters once. It builds each character's view and actions, carries speech, runs shared activities with players, and decides when a character gets a turn. It behaves like `World` in the other SDKs.
- `AgentServer(platform_url=...)` connects to another platform. Without it the SDK uses `wss://api.whitesandsint.com`, as before.
- `handle.subgoals()` returns the subgoals the model is working on, and `handle.is_busy()` tells whether a turn is being played.
- A `connectionLost` event is emitted when the SDK stops trying to reconnect. Every session has then ended, and `turn()` raises `ConnectionLostError` at once.
- A login the platform refuses during a reconnect now ends the connection. Turns waiting on it used to wait out their timeout.
- A socket whose resume failed is closed before the next attempt, and a resume wait ends with its socket. A leftover wait could close the next, healthy socket.
- `max_actions` outside 1 to 4 raises `ValueError`. It and `player_id` are checked before connecting.
- `done` keeps the newest 50 actions and folds older ones into one first entry, `{"summary": {"move": 12}, "lastError": "..."}`. A session's rows are deleted when it ends.
- `create_test_platform` also takes your own model, plays the subgoal tools, and plays several actions in one turn when a script entry is a list. A model that raises fails that turn, not the session.
- The SDK reports its real version to the platform. 1.3.0 reported 1.2.0.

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
