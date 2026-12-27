"""World. The same checks exist in the other four SDKs, and world-fixture.json is the same file in each."""

import asyncio
import json
import math
from pathlib import Path

import pytest

from whitesands.agent_player import (
    Activity,
    AgentServer,
    CharacterAction,
    ConnectionLostError,
    Need,
    SessionEndedError,
    TokenUsage,
    TurnResult,
    TurnTimeoutError,
    World,
)
from whitesands.agent_player.reflect import reflect_player
from whitesands.agent_player.testing import ToolCall, create_test_platform


class Body:
    def __init__(self, x, y):
        self.at = (x, y)
        self.said = []
        self.played = []

    def get_position(self):
        return self.at

    async def move_to(self, goal):
        await asyncio.sleep(0.03)
        self.at = goal
        return True

    def walk_toward(self, goal):
        self.at = goal

    def stop(self):
        pass

    def say(self, text, towards):
        self.said.append(text)

    def emote(self, name, seconds):
        self.played.append((name, seconds))


class Session:
    """What the fake server knows about one character."""

    def __init__(self, options):
        self.options = options
        self.tools = {}
        self.descriptors = []
        self.views = []
        self.observed = []
        self.turns = self.stops = self.starts = 0


class FakeServer:
    """An AgentServer whose agents play a scripted list of tool calls, one per turn.

    ``fail(turn, starts)`` may return an error for a turn. ``refuse`` lists errors
    for the next starts.
    """

    def __init__(self, scripts=None, fail=lambda turn, starts: None):
        self.scripts = scripts or {}
        self.fail = fail
        self.refuse = []
        self.sessions = {}

    async def start(self, player, **options):
        if self.refuse:
            raise self.refuse.pop(0)
        reflected = reflect_player(player)
        session = self.sessions.setdefault(options["name"], Session(options))
        session.tools = {tool.name: tool for tool in reflected.actions}
        session.starts += 1
        return FakeAgent(self, session, reflected.see)

    async def act(self, name, action, **args):
        return await self.sessions[name].tools[action].invoke(args)


class FakeAgent:
    def __init__(self, server, session, see):
        self.server, self.session, self.see, self.generation = server, session, see, session.starts

    async def turn(self):
        session = self.session
        session.turns += 1
        failure = self.server.fail(session.turns, self.generation)
        if failure:
            raise failure
        session.views.append(await self.see.invoke({}))
        script = self.server.scripts.get(session.options["name"])
        action, args = script.pop(0) if script else ("idle", {})
        result = await session.tools[action].invoke(args)
        return TurnResult(action, args, result, 1, TokenUsage(10, 2))

    async def stop(self):
        self.session.stops += 1

    def on(self, listener):
        return lambda: None

    def observe(self, text, about=None):
        self.session.observed.append(text)

    def relationships(self):
        return {}

    def is_busy(self):
        return False


async def until(label, ready, seconds=6):
    deadline = asyncio.get_running_loop().time() + seconds
    while not ready():
        assert asyncio.get_running_loop().time() < deadline, f"timed out waiting for {label}"
        await asyncio.sleep(0.01)


def test_the_guide_actions_and_view_match_every_sdk():
    async def run():
        server = FakeServer()
        world = World(
            server,
            name="Sandy Shores",
            about="A small beach town.",
            rules="Be kind.",
            clock=lambda: "Tuesday 14:30",
            needs={"food": Need(per_minute=1, start=40)},
        )
        world.add_place("cafe", description="Mia's cafe", position=(0, 0))
        world.add_place("pier", position=(200, 0))
        dance = Activity("Dance", status="dancing", shared=True)
        world.add_thing("juke_box", place="cafe", position=(2, 0), activities={"dance": dance})
        world.add_thing(
            "stove",
            place="cafe",
            position=(4, 0),
            activities={"cook": Activity("Cook a meal", needs="flour"), "clean": Activity("Clean it")},
        )
        mia = await world.add_character(
            id="mia-id", name="Mia", body=Body(0, 0), home="cafe", instructions="Speak softly.", carrying=["coffee"]
        )
        finn = await world.add_character(id="finn-id", name="Finn", body=Body(10.4, 0))
        finn.set_status("fishing")
        world.things["stove"].used_by = "Finn"
        world.add_person("Alex", lambda: (0, 5))
        world.person_activity("Alex", "juke_box", "dance")
        session = server.sessions["Mia"]
        actions = []
        for tool in session.tools.values():
            args = []
            for name, schema in tool.descriptor["inputSchema"]["properties"].items():
                args.append({"name": name, "enum": schema["enum"]} if "enum" in schema else {"name": name})
            actions.append({"name": tool.name, "description": tool.description, "args": args})
        actual = {"guide": session.options["instructions"], "actions": actions, "view": mia._view()}
        assert actual == json.loads((Path(__file__).parent / "world-fixture.json").read_text())

    asyncio.run(run())


def test_a_character_gets_turns_only_when_something_happens():
    async def run():
        server = FakeServer(
            {
                "Mia": [
                    ("say", {"text": "Hi Alex!", "to": "Alex"}),
                    ("use", {"thing": "stove", "activity": "cook"}),
                    ("go_to", {"place": "beach"}),
                ]
            }
        )
        world = World(server, name="Test Town", idle_seconds=600, needs={"food": Need(1, start=40)})
        world.add_place("cafe", position=(0, 0))
        world.add_place("beach", position=(200, 0))
        cook = Activity("Cook a meal", seconds=0.1, effects={"food": 50}, gives="meal")
        world.add_thing("stove", place="cafe", position=(2, 0), activities={"cook": cook})
        body = Body(0, 0)
        mia = await world.add_character(id="mia-id", name="Mia", body=body, home="cafe")
        mia._wake = None
        spot = [(60, 0)]
        world.add_person("Alex", lambda: spot[0])
        speech = []
        world.on(lambda event: speech.append(event) if event["type"] == "speech" else None)
        world.start()
        session = server.sessions["Mia"]
        options = session.options
        assert (options["player_id"], options["memory"], options["max_actions"]) == ("mia-id", True, 3)
        assert options["subgoals"] is False and options["own_instructions"] is True

        # Out of earshot: nobody hears, nobody gets a turn.
        assert world.say("Alex", "Anyone there?") == 0
        await asyncio.sleep(0.7)
        assert session.turns == 0

        # Walking up is noticed, and speaking gets an answer.
        spot[0] = (5, 0)
        await until("the greeting", lambda: "Alex walked up to you." in session.observed)
        world.say("Alex", "Hello!")
        await until("an answer", lambda: body.said == ["Hi Alex!"])
        assert (speech[-1]["speaker"], speech[-1]["to"]) == ("Mia", "Alex")
        assert 'Alex said to you: "Hello!"' in session.views[0]["why_you_are_acting_now"]

        # The next turn cooks. Finishing is a new reason to act, and that turn walks to the beach.
        mia.notice("test: act again", urgent=True)
        await until("the meal", lambda: "meal" in mia.carrying)
        assert mia.needs["food"] > 85
        await until("the beach", lambda: mia.place() == "beach")
        assert mia.turns == session.turns and mia.tokens == 12 * mia.turns
        world.stop()

    asyncio.run(run())


def test_characters_and_players_do_things_together():
    async def run():
        server = FakeServer()
        world = World(server, name="Test Town", follow_seconds=1.5)
        world.add_place("plaza", position=(0, 0), radius=20)
        world.add_place("pier", position=(100, 0), radius=20)
        finished = []
        dance = Activity(
            "Dance", seconds=0.3, shared=True, emote="dance", done=lambda who, thing: finished.append((who.name, thing.id))
        )
        world.add_thing("boombox", place="plaza", position=(2, 0), activities={"dance": dance})
        world.add_thing("bed", place="plaza", position=(-5, 0), activities={"sleep": Activity("Sleep", seconds=0.1)})
        fish = Activity("Fish", seconds=0.3, shared=True, gives="fish")
        world.add_thing("rod", place="pier", position=(100, 0), activities={"fish": fish})
        body = Body(0, 5)
        spin = CharacterAction(
            "spin", "Spin around", lambda who, args: f"{who.name} spins {args['times']} times", {"times": int}
        )
        juno = await world.add_character(id="juno", name="Juno", body=body, actions=[spin])
        finn = await world.add_character(id="finn", name="Finn", body=Body(60, 0))
        spot = [(1, 1)]
        world.add_person("Alex", lambda: spot[0])
        world.add_person("Al", lambda: None)
        events = []
        world.on(events.append)
        juno_saw, finn_saw = server.sessions["Juno"].observed, server.sessions["Finn"].observed

        assert await server.act("Juno", "spin", times=2) == "Juno spins 2 times"
        with pytest.raises(ValueError, match="plaza.*pier"):
            await server.act("Juno", "go_to", place="moon")

        # A player starts dancing. Juno joins, and they dance together.
        world.person_activity("Alex", "boombox", "dance")
        assert "Alex started dance at the boombox." in juno_saw
        joined = await server.act("Juno", "join", person="alex")
        assert joined == {"started": "dance", "takes_seconds": 0.3, "with": "Alex"}
        await until("dancing together", lambda: "You and Alex are dance together at the boombox." in juno_saw)
        # Someone with a similar name leaving changes nothing.
        world.remove_person("Al")
        world._check_together(world.things["boombox"])
        assert [event for event in events if event["type"] == "together"] == [
            {"type": "together", "character": "Juno", "person": "Alex", "thing": "boombox", "activity": "dance"}
        ]
        assert body.played == [("dance", 0.3)]
        await until("the dance", lambda: "You finished: dance at boombox, together with Alex." in juno_saw)
        assert finished == [("Juno", "boombox")]

        world.person_activity("Alex", None)
        with pytest.raises(ValueError, match="Alex is not doing anything you can join"):
            await server.act("Juno", "join", person="Alex")
        with pytest.raises(ValueError, match="sleep is not something you can do together"):
            await server.act("Juno", "invite", person="Alex", thing="bed", activity="sleep")

        # Finn invites Alex fishing: he goes and starts, then Alex arrives and joins.
        invited = await server.act("Finn", "invite", person="Alex", thing="rod", activity="fish")
        assert invited["invited"] == "Alex"
        invite = {"type": "invite", "from": "Finn", "to": "Alex", "thing": "rod", "activity": "fish"}
        assert {**invite, "place": "pier", "text": "fish"} in events
        await until("Finn to start", lambda: finn.status == "fish")
        spot[0] = (99, 1)
        world.person_activity("Alex", "rod", "fish")
        assert "You and Alex are fish together at the rod." in finn_saw
        await until("a fish", lambda: "fish" in finn.carrying)
        world.person_activity("Alex", None)

        # give walks over by itself.
        spot[0] = (70, 0)
        assert await server.act("Finn", "give", item="fish", to="Alex") == {"walking_to": "Alex", "will_give": "fish"}
        await until("the gift", lambda: "You walked over and gave fish to Alex." in finn_saw)
        assert world.people["Alex"].carrying == ["fish"]

        # follow keeps up, and ends after follow_seconds.
        spot[0] = (40, 0)
        assert await server.act("Juno", "follow", person="Alex") == {"following": "Alex", "for_seconds": 1.5}
        await until("Juno to catch up", lambda: math.dist(body.at, spot[0]) < 8)
        await until("the walk to end", lambda: "You stopped walking with Alex." in juno_saw)
        assert [event["on"] for event in events if event["type"] == "follow"] == [True, False]
        assert juno.status is None

    asyncio.run(run())


def test_a_body_that_raises_does_not_leave_a_character_stuck():
    class Broken(Body):
        async def move_to(self, goal):
            raise RuntimeError("no path")

    async def run():
        warnings = []
        server = FakeServer()
        world = World(server, name="Test Town", warn=warnings.append)
        world.add_place("cafe", position=(0, 0))
        world.add_thing("stove", position=(50, 0), activities={"cook": Activity("Cook")})
        mia = await world.add_character(id="mia-id", name="Mia", body=Broken(0, 0))
        await server.act("Mia", "use", thing="stove", activity="cook")
        await until("the report", lambda: "You could not reach stove." in server.sessions["Mia"].observed)
        assert mia.status is None and world.things["stove"].used_by is None
        assert warnings == ["Mia: body failed: no path"]

    asyncio.run(run())


def test_a_failed_turn_is_retried_soon_and_an_empty_world_takes_no_turns():
    async def run():
        server = FakeServer(fail=lambda turn, starts: RuntimeError("vendor reset") if turn <= 2 else None)
        world = World(server, name="Test Town", idle_seconds=600, retry_seconds=0.1)
        juno = await world.add_character(id="juno", name="Juno", body=Body(0, 0))
        juno._wake = 0
        world.start()
        await asyncio.sleep(0.7)
        assert server.sessions["Juno"].turns == 0
        world.add_person("Alex", lambda: None)
        await until("a third try", lambda: server.sessions["Juno"].turns == 3 and juno._failures == 0)
        world.stop()

    asyncio.run(run())


@pytest.mark.parametrize("failure", [SessionEndedError("ended"), TurnTimeoutError("timed out")])
def test_a_dead_session_is_replaced(failure):
    async def run():
        server = FakeServer(fail=lambda turn, starts: failure if starts == 1 else None)
        world = World(server, name="Test Town", idle_seconds=0.01, retry_seconds=0.01, pause_when_empty=False)
        events = []
        world.on(events.append)
        mia = await world.add_character(id="mia-id", name="Mia", body=Body(0, 0))
        mia._wake = 0
        # The first new session is refused, so it is asked for again.
        server.refuse.append(RuntimeError("platform restarting"))
        world.start()
        await until("a turn", lambda: any(event["type"] == "turn" and event["ok"] for event in events))
        world.stop()
        assert [event for event in events if event["type"] == "restarted"] == [{"type": "restarted", "character": "Mia"}]
        assert server.sessions["Mia"].starts == 2

    asyncio.run(run())


def test_a_lost_connection_stops_the_world():
    async def run():
        server = FakeServer(fail=lambda turn, starts: ConnectionLostError("gone"))
        warnings = []
        world = World(
            server, name="Test Town", idle_seconds=0.01, retry_seconds=0.01, pause_when_empty=False, warn=warnings.append
        )
        (await world.add_character(id="mia-id", name="Mia", body=Body(0, 0)))._wake = 0
        world.start()
        await until("the world to stop", lambda: warnings == ["stopped giving turns: gone"])
        await asyncio.sleep(0.7)
        assert server.sessions["Mia"].turns == 1

    asyncio.run(run())


def test_pause_closes_sessions_and_resume_opens_new_ones():
    async def run():
        server = FakeServer()
        world = World(server, name="Test Town", idle_seconds=0.01, turns_per_minute=6000, pause_when_empty=False)
        (await world.add_character(id="mia-id", name="Mia", body=Body(0, 0)))._wake = 0
        session = server.sessions["Mia"]
        world.start()
        await until("a turn", lambda: session.turns > 0)
        await world.pause()
        turns = session.turns
        await asyncio.sleep(0.7)
        assert (session.turns, session.stops, session.starts) == (turns, 1, 1)
        await world.resume()
        assert session.starts == 2
        await until("another turn", lambda: session.turns > turns)
        world.stop()

    asyncio.run(run())


def test_world_runs_on_the_offline_platform():
    async def run():
        script = [[ToolCall("say", {"text": "Hello", "to": ""}), ToolCall("go_to", {"place": "pier"})]]
        async with AgentServer(inline=create_test_platform(script), memory_path=False) as agents:
            world = World(agents, name="Test Town", pause_when_empty=False)
            world.add_place("pier", position=(50, 0))
            body = Body(0, 0)
            events = []
            world.on(events.append)
            mia = await world.add_character(id="3f6c2d1e-8b7a-4c5d-9e0f-1a2b3c4d5e6f", name="Mia", body=body)
            mia._wake = 0
            world.start()
            await until("the pier", lambda: mia.place() == "pier")
            world.stop()
        assert body.said == ["Hello"]
        assert [event["action"] for event in events if event["type"] == "action"] == ["say", "go_to"]

    asyncio.run(run())
