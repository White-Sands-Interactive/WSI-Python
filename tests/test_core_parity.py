"""Behavior every White Sands SDK shares. The same checks exist in the other four."""

import asyncio
import json
import tomllib
from pathlib import Path

import pytest

import whitesands.agent_player as sdk
from test_platform_connection import PLAYER_ID, Pawn, _abort, _fake_platform, _wait_for
from whitesands.agent_player import AgentServer, ConnectionLostError, SessionEndedError, Subgoal, TurnFailedError
from whitesands.agent_player.memory import SessionMemory
from whitesands.agent_player.protocol import SDK_VERSION, TokenUsage
from whitesands.agent_player.testing import ModelDecision, ToolCall, create_test_platform


class Counter:
    def __init__(self):
        self.x = 0

    def see(self):
        return {"x": self.x}

    def move(self, dx):
        self.x += dx
        return {"x": self.x}


class Fragile(Counter):
    def crash(self):
        raise RuntimeError("crashed")


MOVE = {"name": "move", "arguments": {"dx": 1}}


def online(platform, **options):
    return AgentServer(platform_key="pk_test", platform_url=platform["url"], memory_path=False, **options)


async def send(platform, **envelope):
    await platform["sockets"][-1].send(json.dumps(envelope))


def test_the_address_is_ours_unless_the_game_passes_one(monkeypatch):
    monkeypatch.setenv("WSI_PLATFORM_URL", "ws://127.0.0.1:1")
    assert AgentServer(platform_key="pk_test")._platform_url == "wss://api.whitesandsint.com"
    assert AgentServer(platform_key="pk_test", platform_url="ws://127.0.0.1:9")._platform_url == "ws://127.0.0.1:9"


def test_the_reported_version_is_the_package_version():
    manifest = tomllib.loads((Path(__file__).parent.parent / "pyproject.toml").read_text())
    assert SDK_VERSION == sdk.__version__ == manifest["project"]["version"]


def test_the_handle_keeps_the_active_subgoals():
    async def run():
        platform = await _fake_platform()
        agents = online(platform)
        agent = await agents.start(Pawn(), player_id=PLAYER_ID)
        events = []
        agent.on(events.append)

        async def subgoal(action, args, **extra):
            await send(
                platform, type="session_event", sessionId=agent.session_id, event="subgoal", action=action, args=args, **extra
            )

        await subgoal("add_subgoal", {"id": "1", "objective": "Find wood"})
        await subgoal("add_subgoal", {"id": "2", "objective": "Build a raft"})
        for note in range(1, 7):
            await subgoal("update_subgoal", {"id": "1", "progress": f"note {note}"})
        await subgoal("complete_subgoal", {"id": "2"})
        await subgoal("complete_subgoal", {"id": "9"}, error="no active subgoal with id 9")
        await _wait_for(lambda: len(events) == 10)
        notes = [f"note {note}" for note in range(2, 7)]
        assert agent.subgoals() == [Subgoal(id="1", objective="Find wood", progress=notes)]
        agent.subgoals()[0].progress.append("changed by the game")
        assert agent.subgoals()[0].progress == notes
        await agents.close()
        await platform["close"]()

    asyncio.run(run())


def test_max_actions_and_the_character_are_checked_before_connecting():
    async def run():
        platform = await _fake_platform()
        agents = online(platform)
        for wrong in (0, 5, 1.5, True, "2"):
            with pytest.raises(ValueError, match="max_actions must be from 1 to 4"):
                await agents.start(Pawn(), player_id=PLAYER_ID, max_actions=wrong)
        with pytest.raises(RuntimeError, match="playerId is required"):
            await agents.start(Pawn())
        assert platform["sockets"] == []
        await agents.start(Pawn(), player_id=PLAYER_ID, max_actions=4)
        started = next(item for item in platform["received"] if item["type"] == "start_session")
        assert started["maxActions"] == 4
        await agents.close()
        await platform["close"]()

    asyncio.run(run())


def test_a_stop_nobody_asked_for_ends_the_session_even_without_a_reason():
    async def run():
        platform = await _fake_platform()
        events = []
        agents = online(platform, on_event=events.append)
        agent = await agents.start(Pawn(), player_id=PLAYER_ID)
        turn = asyncio.create_task(agent.turn(timeout_ms=5_000))
        await asyncio.sleep(0.02)
        assert agent.is_busy()
        await send(platform, type="session_stopped", sessionId=agent.session_id)
        with pytest.raises(SessionEndedError):
            await turn
        assert not agent.is_busy()
        asked = await agents.start(Pawn(), player_id=PLAYER_ID)
        await asked.stop()
        assert [event.type for event in events] == ["sessionEnded"]
        await agents.close()
        await platform["close"]()

    asyncio.run(run())


def test_a_login_refused_on_reconnect_is_connection_lost():
    async def run():
        platform = await _fake_platform()
        events = []
        agents = online(platform, on_event=events.append)
        agent = await agents.start(Pawn(), player_id=PLAYER_ID)
        turn = asyncio.create_task(agent.turn(timeout_ms=5_000))
        await asyncio.sleep(0.02)
        platform["control"]["hello_err"] = {"code": "AUTH", "message": "key revoked"}
        _abort(platform["sockets"][0])
        with pytest.raises(ConnectionLostError):
            await turn
        with pytest.raises(ConnectionLostError):
            await agent.turn(timeout_ms=5_000)
        lost = [event for event in events if event.type == "connectionLost"]
        assert [event.error for event in lost] == ["key revoked"]
        await agents.close()
        await platform["close"]()

    asyncio.run(run())


def test_a_resume_wait_ends_with_its_socket():
    async def run():
        platform = await _fake_platform()
        events = []
        agents = online(platform, on_event=lambda event: events.append(event.type))
        agent = await agents.start(Pawn(), player_id=PLAYER_ID)
        platform["control"]["drop_resumes"] = 1
        _abort(platform["sockets"][0])
        await _wait_for(lambda: events.count("disconnected") == 2)
        await agent.stop()
        await _wait_for(lambda: "reconnected" in events)
        assert list(agents._connection._pending) == []
        await asyncio.sleep(0.6)
        assert len(platform["sockets"]) == 3
        await agents.close()
        await platform["close"]()

    asyncio.run(run())


def test_a_resume_that_fails_drops_its_socket(monkeypatch):
    async def run():
        platform = await _fake_platform()
        agents = online(platform)
        await agents.start(Pawn(), player_id=PLAYER_ID)
        connection = agents._connection
        begin_wait = connection.begin_wait
        failed = []

        def first_resume_times_out(session_id, kind, timeout_ms=15_000):
            if kind == "resume" and not failed:
                failed.append(connection._ws)
                future = asyncio.get_running_loop().create_future()
                future.set_exception(TimeoutError("Timed out waiting for session resume"))
                return future
            return begin_wait(session_id, kind, timeout_ms)

        monkeypatch.setattr(connection, "begin_wait", first_resume_times_out)
        _abort(platform["sockets"][0])
        await _wait_for(lambda: len(platform["sockets"]) == 3)
        await _wait_for(lambda: failed[0].state.name == "CLOSED")
        await agents.close()
        await platform["close"]()

    asyncio.run(run())


def test_offline_subgoals_are_not_a_move():
    async def run():
        world = Counter()
        events = []
        agents = AgentServer(
            memory_path=False,
            on_event=events.append,
            inline=create_test_platform(
                [
                    {"name": "add_subgoal", "arguments": {"objective": " Reach five "}},
                    {"name": "update_subgoal", "arguments": {"id": 1, "progress": "started"}},
                    {"name": "complete_subgoal", "arguments": {"id": "7"}},
                    MOVE,
                    {"name": "complete_subgoal", "arguments": {"id": "1"}},
                    {"name": "move", "arguments": {"dx": 2}},
                ]
            ),
        )
        agent = await agents.start(world)
        assert (await agent.turn()).attempts == 1
        assert agent.subgoals() == [Subgoal(id="1", objective="Reach five", progress=["started"])]
        errors = [event.error for event in events if event.type == "subgoal"]
        assert errors == [None, None, "no active subgoal with id 7"]
        await agent.turn()
        assert agent.subgoals() == []
        assert world.x == 3
        await agents.close()

    asyncio.run(run())


def test_offline_takes_a_model_and_can_leave_subgoals_out():
    async def run():
        offered = []

        class Model:
            async def decide(self, *, instructions, tools, messages):
                offered.append([tool["name"] for tool in tools])
                return ModelDecision(ToolCall("move", {"dx": 1}), TokenUsage(1, 1))

        agents = AgentServer(memory_path=False, inline=create_test_platform(Model()))
        await (await agents.start(Counter(), subgoals=False)).turn()
        await (await agents.start(Counter())).turn()
        assert offered == [["move"], ["move", "add_subgoal", "update_subgoal", "complete_subgoal"]]
        await agents.close()

    asyncio.run(run())


def test_offline_plays_several_actions_and_stops_at_the_first_that_fails():
    async def run():
        world = Fragile()
        crash = {"name": "crash", "arguments": {}}
        agents = AgentServer(
            memory_path=False,
            inline=create_test_platform([[MOVE, MOVE, MOVE], [MOVE, crash, MOVE], MOVE]),
        )
        agent = await agents.start(world, max_actions=2)
        assert len((await agent.turn()).steps) == 2
        assert world.x == 2
        second = await agent.turn()
        assert second.action == "move"
        assert [(step.action, step.error) for step in second.steps] == [("move", None), ("crash", "crashed")]
        assert (await agent.turn()).steps is None
        await agents.close()

    asyncio.run(run())


def test_offline_a_model_that_raises_fails_the_turn_not_the_session():
    async def run():
        class Model:
            calls = 0

            async def decide(self, *, instructions, tools, messages):
                self.calls += 1
                if self.calls == 1:
                    raise RuntimeError("rate limited")
                return ModelDecision(ToolCall("move", {"dx": 1}), TokenUsage(1, 1))

        agents = AgentServer(memory_path=False, inline=create_test_platform(Model()))
        agent = await agents.start(Counter())
        with pytest.raises(TurnFailedError, match="model request failed: rate limited"):
            await agent.turn()
        assert (await agent.turn(timeout_ms=2_000)).action == "move"
        await agents.close()

    asyncio.run(run())


def test_a_sessions_history_is_deleted_when_it_stops(tmp_path):
    async def run():
        path = str(tmp_path / "memory.sqlite")
        agents = AgentServer(memory_path=path, inline=create_test_platform([MOVE]))
        agent = await agents.start(Counter())
        await agent.turn()
        file = SessionMemory(path)
        assert len(file.done(agent.session_id)) == 1
        await agent.stop()
        assert file.done(agent.session_id) == []
        file.close()
        await agents.close()

    asyncio.run(run())
