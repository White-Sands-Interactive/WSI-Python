"""World: a living world on top of the agent player.

A game describes its world once: places, things characters can use, and the
characters themselves. World turns that into what each character sees and can
do, decides when a character needs a turn, and carries speech and events
between characters and human players. The game does not write a view or an
action per character. Who a character is comes from its story in the White
Sands web app.

World behaves the same in all five SDKs: the guide text, the action names, the
view, the events and the defaults match. It uses no engine API: a body is any
object with get_position, move_to, stop and say. Call it from the asyncio event
loop that runs the AgentServer.
"""

from __future__ import annotations

import asyncio
import math
import random
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Literal, Protocol, Sequence

from whitesands.agent_player.agent_server import AgentHandle, AgentServer
from whitesands.agent_player.errors import ConnectionLostError, SessionEndedError, TurnTimeoutError
from whitesands.agent_player.events import AgentEvent
from whitesands.agent_player.reflect import bind_dynamic

DEFAULT_EMOTES = ("wave", "laugh", "cheer", "dance", "point", "shrug")
# Turns in a row that may time out before the character gets a new session.
RESTART_AFTER_TIMEOUTS = 3
TICK_SECONDS = 0.5

# (x, y) or (x, y, z)
Position = Sequence[float]
WorldEvent = dict[str, Any]


class Body(Protocol):
    """The physical side of a character, supplied by the game.

    These are optional: ``walk_toward(goal)`` takes a few steps without waiting,
    ``emote(name, seconds)`` where seconds is None for a single emote,
    ``face(position)``, ``set_status(text)`` and a list of ``emotes``.
    """

    def get_position(self) -> Position: ...

    async def move_to(self, goal: Position) -> bool:
        """Walk to a position. True on arrival, False if interrupted or unreachable."""
        ...

    def stop(self) -> None: ...

    def say(self, text: str, towards: Position | None) -> str | None:
        """Show a spoken line. May return the text as shown, when the game filters it."""
        ...


@dataclass
class Activity:
    """Something a character can do with a thing."""

    description: str
    # How long it takes.
    seconds: float = 5
    # Shown while it runs, such as "making coffee". Defaults to the activity name.
    status: str | None = None
    # Change to the character's needs when it finishes, such as {"food": 40}.
    effects: dict[str, float] = field(default_factory=dict)
    # An item the character carries afterwards.
    gives: str | None = None
    # An item the character must carry. It is used up.
    needs: str | None = None
    # Emote played while it runs.
    emote: str | None = None
    # Called with the character and the thing when it finishes.
    done: Callable[[Character, Thing], Any] | None = None
    # Several people can do it at the same time, and doing it at the same time as
    # someone else is noticed as doing it together. Otherwise one user at a time.
    shared: bool = False


@dataclass
class Need:
    """100 is satisfied, 0 is desperate. per_minute is how fast it falls."""

    per_minute: float
    start: float | None = None


@dataclass
class CharacterAction:
    """An action only this game has. One with the name of a standard action replaces it."""

    name: str
    description: str
    # Called with the character and the arguments. May be a coroutine function.
    run: Callable[[Character, dict[str, Any]], Any]
    args: dict[str, Any] | None = None


@dataclass
class Place:
    name: str
    description: str
    position: Position
    radius: float


@dataclass(eq=False)
class Thing:
    id: str
    name: str
    place: str | None
    position: Position
    activities: dict[str, Activity]
    used_by: str | None = None

    def activity_text(self, activity: str) -> str:
        return self.activities[activity].status or activity.replace("_", " ")


@dataclass(eq=False)
class Person:
    """A human player."""

    name: str
    get_position: Callable[[], Position | None]
    carrying: list[str] = field(default_factory=list)
    doing: tuple[Thing, str] | None = None


@dataclass(eq=False)
class _Doing:
    thing: Thing
    activity: str
    started: bool = False


class _Player:
    """Holds the tools one character serves to the platform."""


def _distance(a: Position, b: Position) -> float:
    return math.dist((*a, 0.0)[:3], (*b, 0.0)[:3])


def _next_to(to: Position, start: Position, gap: float) -> Position:
    """The point ``gap`` away from ``to``, on the side ``start`` is on."""
    distance = _distance(to, start)
    if distance <= 0.1:
        return to
    return tuple(a + (b - a) / distance * gap for a, b in zip(to, start))


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _one_of(names: Sequence[str]) -> Any:
    return Literal[tuple(names)] if names else str


class Character:
    """One character in the world. World.add_character() makes it."""

    kind = "resident"

    def __init__(self, world: World, name: str, body: Any, home: str | None, carrying: Sequence[str]) -> None:
        self.world = world
        self.name = name
        self.body = body
        self.home = home
        self.status: str | None = None
        self.carrying = list(carrying)
        self.needs: dict[str, float] = {}
        self.turns = 0
        self.tokens = 0
        self.agent: AgentHandle | None = None
        self._inbox: list[str] = []
        self._wake: float | None = time.monotonic() + 2 + random.random() * 6
        self._busy = False
        self._greeted: dict[str, float] = {}
        self._need_warned: set[str] = set()
        # Turns in a row that failed, and that timed out.
        self._failures = 0
        self._timeouts = 0
        # The session is gone. The next turn opens a new one first.
        self._needs_session = False
        self._open: Callable[[], Awaitable[None]] | None = None
        # What it is doing, or walking to.
        self._doing: _Doing | None = None
        # Players it has been told it is doing this with.
        self._together: set[str] = set()
        self._task = 0
        self._following: str | None = None
        self._chat_count = 0
        self._chat_reset_at = 0.0

    def position(self) -> Position:
        return self.body.get_position()

    def place(self) -> str | None:
        return self.world.place_at(self.position())

    def set_status(self, status: str | None) -> None:
        self.status = status
        self._use_body("set_status", status)
        self.world._emit({"type": "status", "character": self.name, "status": status})

    def notice(self, text: str, *, about: str | None = None, turn: bool = False, urgent: bool = False) -> None:
        """Tell this character something happened.

        It goes into its memory and its next view. ``turn`` asks for a turn, and
        ``urgent`` asks for one now.
        """
        self._inbox.append(text)
        del self._inbox[:-12]
        if self.agent is not None:
            self.agent.observe(text, about)
        if urgent:
            self._wake_in(0.2)
        elif turn:
            # Nobody is watching a character far from every human, so its
            # follow-up turns (arrived, finished an activity) can wait.
            world = self.world
            far = world.far_delay > 0 and not world._human_near(self.position(), world.active_radius)
            self._wake_in(world.far_delay if far else 2.5)

    def feeling_for(self, name: str) -> tuple[float, str]:
        """How this character feels about someone, from the platform: (affinity, label)."""
        relationship = self.agent.relationships().get(name.lower()) if self.agent is not None else None
        return (relationship.affinity, relationship.label) if relationship else (0, "stranger")

    # A game's body may raise. That must not leave the character stuck halfway through an activity.
    def _use_body(self, method: str, *args: Any) -> None:
        call = getattr(self.body, method, None)
        if call is None:
            return
        try:
            call(*args)
        except Exception as error:
            self.world._warn(f"{self.name}: body failed: {error}")

    def _wake_in(self, seconds: float) -> None:
        at = time.monotonic() + seconds
        if self._wake is None or at < self._wake:
            self._wake = at

    def _may_reply_to_character(self) -> bool:
        now = time.monotonic()
        if now > self._chat_reset_at:
            self._chat_count = 0
            self._chat_reset_at = now + self.world.chat_pause
        self._chat_count += 1
        return self._chat_count <= self.world.chat_replies

    def _view(self) -> dict[str, Any]:
        world = self.world
        here = self.position()
        place = world.place_at(here)
        why = self._inbox or ["Nothing new has happened. Carry on with your day."]
        self._inbox = []

        nearby: list[dict[str, Any]] = []

        def add(name: str, who: str, at: Position | None, doing: str | None) -> None:
            if at is None:
                return
            distance = _distance(at, here)
            if distance > world.sight:
                return
            row = {
                "name": name,
                "who": who,
                "steps_away": math.floor(distance + 0.5),
                "can_hear_you": distance <= world.hearing,
                "you_feel": self.feeling_for(name)[1],
            }
            if doing:
                row["doing"] = doing
            nearby.append(row)

        for other in world.characters.values():
            if other is not self:
                add(other.name, "resident", other.position(), other.status)
        for person in world.people.values():
            doing = None
            if person.doing:
                thing, activity = person.doing
                doing = f"{thing.activity_text(activity)} at the {thing.name}"
            add(person.name, "player", person.get_position(), doing)
        nearby.sort(key=lambda row: row["steps_away"])

        things: list[dict[str, Any]] = []
        for thing in world.things.values():
            if len(things) >= 12:
                break
            if not ((place and thing.place == place) or _distance(thing.position, here) <= 30):
                continue
            row: dict[str, Any] = {
                "thing": thing.id,
                "activities": sorted(
                    f"{name}: {activity.description}"
                    + (f" (needs {activity.needs})" if activity.needs else "")
                    + (" (shared)" if activity.shared else "")
                    for name, activity in thing.activities.items()
                ),
            }
            if thing.used_by and thing.used_by != self.name:
                row["in_use_by"] = thing.used_by
            things.append(row)

        you: dict[str, Any] = {
            "at": place or "outdoors, between places",
            "doing": self.status or "nothing in particular",
        }
        if self.needs:
            you["needs"] = {need: math.floor(value) for need, value in self.needs.items()}
        if self.carrying:
            you["carrying"] = list(self.carrying)
        view: dict[str, Any] = {"time": world.clock()} if world.clock else {}
        view.update(why_you_are_acting_now=why, you=you, people_nearby=nearby[:8], things_here=things)
        return view

    # Movement ---------------------------------------------------------------

    def _interrupt(self) -> int:
        """Stop whatever the body is doing so a new movement can start."""
        self._task += 1
        self._end_doing()
        self._end_following()
        self.body.stop()
        return self._task

    def _end_doing(self) -> None:
        if self._doing and self._doing.thing.used_by == self.name:
            self._doing.thing.used_by = None
        self._doing = None
        self._together.clear()

    def _end_following(self) -> None:
        person, self._following = self._following, None
        if person:
            self.world._emit({"type": "follow", "character": self.name, "person": person, "on": False})

    async def _move(self, goal: Position) -> bool:
        try:
            return await self.body.move_to(goal) is not False
        except Exception as error:
            self.world._warn(f"{self.name}: body failed: {error}")
            return False

    async def _walk(self, token: int, goal: Position, status: str) -> bool:
        # The task may start after another movement already replaced it.
        if self._task != token:
            return False
        self.set_status(status)
        reached = await self._move(goal)
        if self._task != token:
            return False
        self.set_status(None)
        return reached

    def _find(self, person: str) -> tuple[str, Position]:
        """Someone this character can see, and where they are. Raises a reason the model can read."""
        name = self.world.resolve(person)
        at = self.world.position_of(name) if name else None
        if name is None or at is None or name == self.name:
            raise ValueError(f"you cannot see anyone called {person}")
        if _distance(at, self.position()) > self.world.sight:
            raise ValueError(f"{name} is too far away to see")
        return name, at

    async def _walk_over(self, token: int, at: Position, status: str) -> bool:
        return await self._walk(token, _next_to(at, self.position(), 4), status)

    # Actions ----------------------------------------------------------------

    def _say(self, text: str, to: str) -> dict[str, Any]:
        text = _clip(text.strip(), 240)
        if not text:
            raise ValueError("say needs some text")
        world = self.world
        target = world.resolve(to)
        text = self.body.say(text, world.position_of(target) if target else None) or text
        said: dict[str, Any] = {"said": text}
        if world._speech(self.name, text, target) == 0:
            said["note"] = "Nobody was close enough to hear you."
        return said

    def _go_to(self, place: str) -> dict[str, Any]:
        target = self.world.places.get(place)
        if target is None:
            raise ValueError(f"no such place: {place}")
        if self.place() == place and not self.status:
            raise ValueError(f"you are already at {place}")
        token = self._interrupt()

        async def go() -> None:
            if await self._walk(token, target.position, f"walking to {place}"):
                self.notice(f"You arrived at {place}.", turn=True)
            elif self._task == token:
                self.notice(f"You could not get to {place}.", turn=True)

        self.world._spawn(go())
        return {"walking_to": place}

    def _approach(self, person: str) -> dict[str, Any]:
        name, at = self._find(person)
        if _distance(at, self.position()) <= 7:
            return {"note": f"You are already next to {name}."}
        token = self._interrupt()

        async def go() -> None:
            if await self._walk_over(token, at, f"walking over to {name}"):
                self.notice(f"You walked up to {name}.", turn=True)

        self.world._spawn(go())
        return {"walking_to": name}

    def _use(self, thing_id: str, activity_name: str) -> dict[str, Any]:
        thing = self.world.things.get(thing_id)
        if thing is None:
            raise ValueError(f"there is no thing called {thing_id}")
        activity = thing.activities.get(activity_name)
        if activity is None:
            raise ValueError(f"{thing_id} has no activity {activity_name}. It has: {', '.join(sorted(thing.activities))}")
        if not activity.shared and thing.used_by and thing.used_by != self.name:
            raise ValueError(f"{thing.used_by} is using {thing_id} right now")
        if activity.needs and activity.needs not in self.carrying:
            raise ValueError(f"you need {activity.needs} to do that")
        token = self._interrupt()
        if not activity.shared:
            thing.used_by = self.name
        self._doing = _Doing(thing, activity_name)
        self.world._spawn(self._perform(token, self._doing, activity))
        return {"started": activity_name, "takes_seconds": activity.seconds}

    async def _perform(self, token: int, doing: _Doing, activity: Activity) -> None:
        """Walk to a thing, do the activity, and tell the character how it went."""
        world, thing, name = self.world, doing.thing, doing.activity
        if _distance(thing.position, self.position()) > 6 and not await self._walk(
            token, thing.position, f"walking to {thing.name}"
        ):
            if self._task == token:
                self._end_doing()
                self.notice(f"You could not reach {thing.id}.", turn=True)
            return
        if self._task != token:
            return
        self._use_body("face", thing.position)
        self.set_status(thing.activity_text(name))
        if activity.emote:
            self._use_body("emote", activity.emote, activity.seconds)
        doing.started = True
        world._check_together(thing)
        await asyncio.sleep(activity.seconds)
        if self._task != token:
            return
        companions = sorted(person.name for person in world.people.values() if person.doing == (thing, name))
        self._end_doing()
        self.set_status(None)
        outcome: list[str] = []
        if activity.needs in self.carrying:
            self.carrying.remove(activity.needs)
        for need, change in activity.effects.items():
            if need in self.needs:
                self.needs[need] = min(100, max(0, self.needs[need] + change))
                outcome.append(f"{need} is now {math.floor(self.needs[need])}")
        if activity.gives:
            self.carrying.append(activity.gives)
            outcome.append(f"you now carry {activity.gives}")
        if activity.done:
            try:
                activity.done(self, thing)
            except Exception as error:
                world._warn(f"{thing.id} {name}: done failed: {error}")
        text = f"You finished: {name.replace('_', ' ')} at {thing.name}"
        if activity.shared and companions:
            text += f", together with {' and '.join(companions)}"
        if outcome:
            text += f" ({', '.join(outcome)})"
        self.notice(text + ".", about=companions[0] if companions else None, turn=True)

    def _join(self, person: str) -> dict[str, Any]:
        other = self.world.people.get(self.world.resolve(person) or "")
        if other is None:
            raise ValueError(f"you cannot see anyone called {person}")
        self._find(other.name)
        if other.doing is None:
            raise ValueError(f"{other.name} is not doing anything you can join")
        thing, activity = other.doing
        if not thing.activities[activity].shared:
            raise ValueError(f"{other.name} is doing something only one person can do")
        return {**self._use(thing.id, activity), "with": other.name}

    def _invite(self, person: str, thing_id: str, activity_name: str) -> dict[str, Any]:
        world = self.world
        name = world.resolve(person)
        if name is None or name not in world.people:
            raise ValueError(f"you cannot see a player called {person}")
        thing = world.things.get(thing_id)
        activity = thing.activities.get(activity_name) if thing else None
        if thing is None or activity is None:
            raise ValueError(f"there is no activity {activity_name} at {thing_id}")
        if not activity.shared:
            raise ValueError(f"{activity_name} is not something you can do together")
        started = self._use(thing_id, activity_name)
        world._emit(
            {
                "type": "invite",
                "from": self.name,
                "to": name,
                "thing": thing_id,
                "activity": activity_name,
                "place": thing.place,
                "text": thing.activity_text(activity_name),
            }
        )
        return {**started, "invited": name}

    def _follow(self, person: str) -> dict[str, Any]:
        name, at = self._find(person)
        token = self._interrupt()
        self._following = name
        self.set_status(f"walking with {name}")
        self.world._emit({"type": "follow", "character": self.name, "person": name, "on": True})
        self.world._spawn(self._follow_along(token, name, self.world.place_at(at)))
        return {"following": name, "for_seconds": self.world.follow_seconds}

    async def _follow_along(self, token: int, name: str, last_place: str | None) -> None:
        world = self.world
        until = time.monotonic() + world.follow_seconds
        settled: str | None = None
        settled_at = 0.0
        lost = False
        while self._task == token and time.monotonic() < until:
            goal = world.position_of(name)
            if goal is None:
                break
            here = self.position()
            gap = _distance(goal, here)
            if gap > world.sight * 1.5:
                lost = True
                break
            moved = False
            if gap > 7:
                target = _next_to(goal, here, 4)
                if gap < 40 and hasattr(self.body, "walk_toward"):
                    self._use_body("walk_toward", target)
                else:
                    moved = await self._move(target)
            if not moved:
                await asyncio.sleep(0.4)
            if self._task != token:
                return
            # Tell the follower once they have arrived somewhere together.
            place = world.place_at(goal)
            if place is None or place == last_place or gap > 12:
                continue
            if settled != place:
                settled, settled_at = place, time.monotonic()
            elif time.monotonic() - settled_at > 2:
                last_place = place
                self.notice(f"You and {name} arrived at {place} together.", about=name, turn=True)
        if self._task != token:
            return
        self.set_status(None)
        self._end_following()
        text = f"You lost sight of {name}." if lost else f"You stopped walking with {name}."
        self.notice(text, about=name, turn=True)

    def _give(self, item: str, to: str) -> dict[str, Any]:
        if item not in self.carrying:
            raise ValueError(f"you are not carrying {item}")
        name, at = self._find(to)
        if _distance(at, self.position()) <= 12:
            self._hand_over(item, name)
            return {"gave": item, "to": name}
        token = self._interrupt()

        async def go() -> None:
            if not await self._walk_over(token, at, f"taking {item} to {name}"):
                return
            if self._hand_over(item, name):
                text = f"You walked over and gave {item} to {name}."
            else:
                text = f"You walked over but could not give {item} to {name}."
            self.notice(text, about=name, turn=True)

        self.world._spawn(go())
        return {"walking_to": name, "will_give": item}

    def _hand_over(self, item: str, name: str) -> bool:
        world = self.world
        at = world.position_of(name)
        if item not in self.carrying or at is None or _distance(at, self.position()) > 12:
            return False
        self.carrying.remove(item)
        other = world.characters.get(name)
        if other:
            other.carrying.append(item)
            other.notice(f"{self.name} gave you {item}.", about=self.name, urgent=True)
        else:
            world.people[name].carrying.append(item)
        world._emit({"type": "give", "from": self.name, "to": name, "item": item})
        return True

    def _emote(self, emote: str) -> dict[str, Any]:
        self._use_body("emote", emote, None)
        self.world._emit({"type": "emote", "character": self.name, "emote": emote})
        return {"did": emote}

    def _tools(self, custom: Sequence[CharacterAction]) -> object:
        """The player object this character serves to the platform."""
        player = _Player()

        def add(name: str, description: str, args: dict[str, Any], run: Callable[..., Any]) -> None:
            bind_dynamic(player, name, description, args, lambda given: run(*given.values()))

        def described(text: str) -> dict[str, str]:
            return {"type": "string", "description": text}

        add("see", "Read what this character sees right now.", {}, self._view)
        add(
            "say",
            "Say one or two short sentences out loud. Set to when you are talking to one person.",
            {
                "text": described("What you say, in your own voice."),
                "to": described("Name of the person you are talking to. Empty to talk to everyone near you."),
            },
            self._say,
        )
        add(
            "go_to",
            "Walk to a place. You are told when you arrive.",
            {"place": _one_of(list(self.world.places))},
            self._go_to,
        )
        add(
            "approach",
            "Walk up to someone you can see, to talk or do something together.",
            {"person": str},
            self._approach,
        )
        add(
            "use",
            "Do an activity with a thing listed in things_here. You walk to it first. You are told when you finish.",
            {"thing": str, "activity": str},
            self._use,
        )
        add(
            "join",
            "Join a player in the shared activity they are doing right now (see what they are doing in people_nearby).",
            {"person": str},
            self._join,
        )
        add(
            "follow",
            "Walk along with someone wherever they go, for a while. Use it when someone asks you to come with them. "
            "Any other movement stops it.",
            {"person": str},
            self._follow,
        )
        add(
            "invite",
            "Invite a player to do a shared activity with you. You go and start it at once; they can join you there.",
            {"person": str, "thing": str, "activity": str},
            self._invite,
        )
        add(
            "give",
            "Give something you are carrying to someone. If they are not next to you, you walk over first.",
            {"item": str, "to": str},
            self._give,
        )
        add(
            "emote",
            "Show a feeling with your body.",
            {"emote": _one_of(getattr(self.body, "emotes", None) or DEFAULT_EMOTES)},
            self._emote,
        )
        add("idle", "Do nothing new for now and carry on as you are.", {}, lambda: {"ok": True})
        for action in custom:
            bind_dynamic(
                player, action.name, action.description, action.args, lambda given, run=action.run: run(self, given)
            )
        return player


class World:
    """Places, things, characters and players, and who gets a turn when.

    ``hearing`` is how far speech carries and ``sight`` how far a character sees.
    A character with nothing to react to gets a turn about every ``idle_seconds``,
    ``far_slowdown`` times rarer when no human is within ``active_radius``. Such a
    character also waits ``far_delay`` before a turn for something it did itself
    (0 turns that off). A human within ``greet_distance`` is noticed (0 turns it off).
    ``turns_per_minute`` caps the whole world. A character replies to another at most
    ``chat_replies`` times per ``chat_pause`` seconds. After a failed turn the next
    try waits ``retry_seconds``, and three times longer for each further failure, up
    to ``idle_seconds``. ``follow_seconds`` is how long follow keeps walking.
    With ``pause_when_empty`` nobody takes a turn while no human is in the world.
    ``warn`` receives warnings.
    """

    def __init__(
        self,
        server: AgentServer,
        *,
        name: str,
        about: str = "",
        rules: str = "",
        clock: Callable[[], str] | None = None,
        hearing: float = 35,
        sight: float = 80,
        idle_seconds: float = 45,
        far_slowdown: float = 3,
        active_radius: float = 120,
        far_delay: float = 20,
        greet_distance: float = 12,
        turns_per_minute: float = 30,
        chat_replies: int = 2,
        chat_pause: float = 90,
        max_actions: int = 3,
        needs: dict[str, Need] | None = None,
        memory: bool = True,
        pause_when_empty: bool = True,
        retry_seconds: float = 3,
        follow_seconds: float = 120,
        warn: Callable[[str], None] | None = None,
    ) -> None:
        self.name = name
        self.about = about
        self.rules = rules
        self.clock = clock
        self.hearing = hearing
        self.sight = sight
        self.idle_seconds = idle_seconds
        self.far_slowdown = far_slowdown
        self.active_radius = active_radius
        self.far_delay = far_delay
        self.greet_distance = greet_distance
        self.turns_per_minute = turns_per_minute
        self.chat_replies = chat_replies
        self.chat_pause = chat_pause
        self.max_actions = max_actions
        self.pause_when_empty = pause_when_empty
        self.retry_seconds = retry_seconds
        self.follow_seconds = follow_seconds
        self.places: dict[str, Place] = {}
        self.things: dict[str, Thing] = {}
        self.characters: dict[str, Character] = {}
        self.people: dict[str, Person] = {}
        self.turns_used = 0
        self._server = server
        self._need_defs = dict(needs or {})
        self._memory = memory
        self._warn = warn or (lambda _message: None)
        self._listeners: list[Callable[[WorldEvent], None]] = []
        self._tasks: set[asyncio.Task[Any]] = set()
        self._ticker: asyncio.Task[None] | None = None
        # True after pause(), until resume() opens the sessions again.
        self._paused = False
        self._budget = 0.0
        self._budget_at = time.monotonic()
        self._last_tick = time.monotonic()

    def on(self, listener: Callable[[WorldEvent], None]) -> Callable[[], None]:
        """Listen for world events. Returns a function that unsubscribes.

        An event is a dict with a ``type``:

        - speech: speaker, text, to
        - status: character, status
        - action: character, action, args
        - thinking: character, on
        - turn: character, ok, result, error
        - relationship: character, about, affinity, label, change, because
        - memory: character, about, note
        - give: from, to, item
        - emote: character, emote
        - together: character, person, thing, activity
        - invite: from, to, thing, activity, place, text
        - follow: character, person, on
        - restarted: character. Its session ended and a new one was started.
        """
        self._listeners.append(listener)

        def unsubscribe() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        return unsubscribe

    def _emit(self, event: WorldEvent) -> None:
        for listener in list(self._listeners):
            try:
                listener(event)
            except Exception as error:
                self._warn(f"world listener failed: {error}")

    def _spawn(self, work: Any) -> None:
        # The event loop only keeps weak references to tasks.
        task = asyncio.get_running_loop().create_task(work)
        self._tasks.add(task)
        task.add_done_callback(self._finished)

    def _finished(self, task: asyncio.Task[Any]) -> None:
        self._tasks.discard(task)
        if not task.cancelled() and task.exception() is not None:
            self._warn(f"world task failed: {task.exception()}")

    # What is in the world ---------------------------------------------------

    def add_place(self, name: str, *, position: Position, description: str = "", radius: float = 22) -> None:
        if name in self.places:
            raise ValueError(f"place already exists: {name}")
        self.places[name] = Place(name, description, position, radius)

    def add_thing(
        self,
        id: str,
        *,
        position: Position,
        activities: dict[str, Activity],
        name: str | None = None,
        place: str | None = None,
    ) -> None:
        if id in self.things:
            raise ValueError(f"thing already exists: {id}")
        self.things[id] = Thing(id, name or id.replace("_", " "), place, position, activities)

    def add_person(self, name: str, get_position: Callable[[], Position | None]) -> None:
        """Add a human player. get_position returns None while they have no body."""
        self.people[name] = Person(name, get_position)

    def remove_person(self, name: str) -> None:
        self.person_activity(name, None)
        self.people.pop(name, None)

    def person_activity(self, name: str, thing_id: str | None, activity: str = "") -> None:
        """A human player started doing an activity of a thing, or stopped (None).

        Characters near them notice, and a character doing the same shared
        activity is told they are doing it together.
        """
        person = self.people.get(name)
        if person is None:
            return
        thing = None
        if thing_id is not None:
            thing = self.things.get(thing_id)
            if thing is None:
                raise ValueError(f"there is no thing called {thing_id}")
            if activity not in thing.activities:
                raise ValueError(f"{thing_id} has no activity {activity}")
        doing = (thing, activity) if thing else None
        if person.doing == doing:
            return
        person.doing = doing
        for character in self.characters.values():
            character._together.discard(name)
        if thing is None:
            return
        at = person.get_position()
        for character in self.characters.values():
            theirs = character._doing
            same = theirs is not None and theirs.thing is thing and theirs.activity == activity
            if same or at is None or _distance(character.position(), at) > self.hearing:
                continue
            # A free character gets a turn, so it can join in. A busy one sees it in its next view.
            text = f"{name} started {thing.activity_text(activity)} at the {thing.name}."
            character.notice(text, about=name, turn=not character.status)
        self._check_together(thing)

    def _check_together(self, thing: Thing) -> None:
        """Tell characters who is doing the same shared activity with them, once per activity."""
        for character in self.characters.values():
            doing = character._doing
            if doing is None or not doing.started or doing.thing is not thing:
                continue
            if not thing.activities[doing.activity].shared:
                continue
            for person in self.people.values():
                if person.doing != (thing, doing.activity) or person.name in character._together:
                    continue
                character._together.add(person.name)
                text = f"You and {person.name} are {thing.activity_text(doing.activity)} together at the {thing.name}."
                character.notice(text, about=person.name, turn=True)
                self._emit(
                    {
                        "type": "together",
                        "character": character.name,
                        "person": person.name,
                        "thing": thing.id,
                        "activity": doing.activity,
                    }
                )

    def place_at(self, position: Position) -> str | None:
        inside = [
            (distance, place.name)
            for place in self.places.values()
            if (distance := _distance(place.position, position)) <= place.radius
        ]
        return min(inside, key=lambda entry: entry[0])[1] if inside else None

    def position_of(self, name: str) -> Position | None:
        if name in self.characters:
            return self.characters[name].position()
        return self.people[name].get_position() if name in self.people else None

    def resolve(self, name: str | None) -> str | None:
        """Match a name the model wrote to someone in the world, ignoring case."""
        wanted = (name or "").strip().lower()
        return next((known for known in (*self.characters, *self.people) if known.lower() == wanted), None)

    def _human_near(self, position: Position, range: float) -> bool:
        spots = (person.get_position() for person in self.people.values())
        return any(at is not None and _distance(at, position) <= range for at in spots)

    def guide(self, home: str | None = None) -> str:
        """The instructions every character gets about this world."""
        lines = [
            f"You are a character who lives in {self.name}. {self.about}",
            *_GUIDE,
            "",
            "Places:",
        ]
        for place in self.places.values():
            description = f": {place.description}" if place.description else ""
            lines.append(f"- {place.name}{description}{' (your home)' if place.name == home else ''}")
        if self._need_defs:
            lines += [
                "",
                "Your needs run from 0 (desperate) to 100 (satisfied) and fall over time. "
                "Look after them with the things around you.",
            ]
        if self.rules:
            lines += ["", self.rules]
        return "\n".join(lines)

    async def add_character(
        self,
        *,
        id: str,
        name: str,
        body: Any,
        home: str | None = None,
        goal: str | None = None,
        instructions: str | None = None,
        carrying: Sequence[str] = (),
        actions: Sequence[CharacterAction] = (),
    ) -> Character:
        """Add a character and start its session. ``id`` is the character ID from the web app.

        Add the places first: they are part of what a character is told at the start.
        """
        if name in self.characters:
            raise ValueError(f"character already exists: {name}")
        character = Character(self, name, body, home, carrying)
        for need, spec in self._need_defs.items():
            character.needs[need] = spec.start if spec.start is not None else 55 + random.randint(0, 35)
        prompt = "\n\n".join(part for part in (self.guide(home), instructions) if part)
        player = character._tools(actions)

        async def open_session() -> None:
            character.agent = await self._server.start(
                player,
                name=name,
                player_id=id,
                goal=goal,
                instructions=prompt,
                own_instructions=True,
                memory=self._memory,
                max_actions=self.max_actions,
                subgoals=False,
            )
            character.agent.on(lambda event: self._on_agent_event(character, event))

        character._open = open_session
        # The name is taken while the session opens.
        self.characters[name] = character
        try:
            await open_session()
        except BaseException:
            del self.characters[name]
            raise
        return character

    def _on_agent_event(self, character: Character, event: AgentEvent) -> None:
        if event.type == "action":
            self._emit(
                {"type": "action", "character": character.name, "action": event.action, "args": event.args or {}}
            )
        elif event.error:
            return
        elif event.type == "relationship":
            self._emit(
                {
                    "type": "relationship",
                    "character": character.name,
                    "about": self.resolve(event.about) or event.about,
                    "affinity": event.affinity,
                    "label": event.label,
                    "change": event.change,
                    "because": event.because,
                }
            )
        elif event.type == "memory":
            self._emit({"type": "memory", "character": character.name, "about": event.about, "note": event.note})

    # Speech and events ------------------------------------------------------

    def _speech(self, speaker: str, text: str, to: str | None) -> int:
        """Carry a spoken line to everyone who can hear it. Returns how many heard it."""
        origin = self.position_of(speaker)
        if origin is None:
            return 0
        speaker_is_character = speaker in self.characters
        heard = 0
        for person in self.people.values():
            at = person.get_position()
            if person.name != speaker and at is not None and _distance(at, origin) <= self.hearing:
                heard += 1
        others = [
            (_distance(other.position(), origin), other) for other in self.characters.values() if other.name != speaker
        ]
        # A line with no addressee is taken by the closest resident in talking range.
        addressee = to
        if not to:
            distance, closest = min(others, key=lambda entry: entry[0], default=(math.inf, None))
            addressee = closest.name if closest and distance < 16 else None
        for distance, other in others:
            if distance > self.hearing:
                continue
            heard += 1
            addressed = other.name == addressee
            if addressed:
                line = f'{speaker} said to you: "{text}"'
            elif to:
                line = f'{speaker} said to {to}: "{text}"'
            else:
                line = f'{speaker} said: "{text}"'
            # Two residents talking stop after a few exchanges, so a chat cannot run forever.
            turn = addressed and (not speaker_is_character or other._may_reply_to_character())
            if addressed and not other.status:
                other._use_body("face", origin)
            # A human gets an answer at once; a neighbour waits a breath.
            other.notice(line, about=speaker, turn=turn, urgent=turn and not speaker_is_character)
        self._emit({"type": "speech", "speaker": speaker, "text": text, "to": to})
        return heard

    def say(self, speaker: str, text: str, to: str | None = None) -> int:
        """A human player said something. Returns how many heard it.

        Without ``to``, the closest resident in talking range takes it as said to them.
        """
        text = _clip(text.strip(), 300)
        if not text or speaker not in self.people:
            return 0
        return self._speech(speaker, text, self.resolve(to))

    def tell(
        self, character_name: str, text: str, *, about: str | None = None, turn: bool = True, urgent: bool = False
    ) -> None:
        """Tell one character something happened, in plain words."""
        character = self.characters.get(character_name)
        if character:
            character.notice(text, about=about, turn=turn, urgent=urgent)

    def announce(self, text: str, position: Position | None = None, range: float | None = None) -> None:
        """Tell every character within range of a position that something happened."""
        reach = self.sight if range is None else range
        for character in self.characters.values():
            if position is None or _distance(character.position(), position) <= reach:
                character.notice(text, turn=True)

    def give(self, giver: str, character_name: str, item: str) -> bool:
        """A human player hands an item to a character."""
        character = self.characters.get(character_name)
        if character is None:
            return False
        character.carrying.append(item)
        character.notice(f"{giver} gave you {item}.", about=giver, urgent=True)
        self._emit({"type": "give", "from": giver, "to": character_name, "item": item})
        return True

    # Scheduling -------------------------------------------------------------

    def _spend(self) -> bool:
        now = time.monotonic()
        earned = (now - self._budget_at) * self.turns_per_minute / 60
        self._budget = min(self.turns_per_minute, self._budget + earned)
        self._budget_at = now
        if self._budget < 1:
            return False
        self._budget -= 1
        return True

    def _idle_delay(self, character: Character) -> float:
        delay = self.idle_seconds * (0.75 + random.random() * 0.5)
        return delay if self._human_near(character.position(), self.active_radius) else delay * self.far_slowdown

    async def _run_turn(self, character: Character) -> None:
        try:
            await self._play_turn(character)
        finally:
            character._busy = False

    async def _play_turn(self, character: Character) -> None:
        if character._needs_session:
            if not await self._reopen(character):
                return
            self._emit({"type": "restarted", "character": character.name})
        assert character.agent is not None
        self._emit({"type": "thinking", "character": character.name, "on": True})
        result = None
        failure: Exception | None = None
        try:
            result = await character.agent.turn()
        except Exception as error:
            failure = error
        character.turns += 1
        self.turns_used += 1
        self._emit({"type": "thinking", "character": character.name, "on": False})
        if result is not None:
            character._failures = 0
            character._timeouts = 0
            character.tokens += result.usage.prompt_tokens + result.usage.completion_tokens
            self._emit({"type": "turn", "character": character.name, "ok": True, "result": result, "error": None})
            character._wake_in(1 if character._inbox else self._idle_delay(character))
            return
        # pause() closed the session under this turn.
        if self._paused:
            return
        self._emit({"type": "turn", "character": character.name, "ok": False, "result": None, "error": str(failure)})
        if isinstance(failure, ConnectionLostError):
            self._warn(f"stopped giving turns: {failure}")
            self.stop()
            return
        character._timeouts = character._timeouts + 1 if isinstance(failure, TurnTimeoutError) else 0
        # A session the platform ended, or one that keeps timing out (an older
        # platform does not say when a session ends), is replaced.
        if isinstance(failure, SessionEndedError) or character._timeouts >= RESTART_AFTER_TIMEOUTS:
            self._warn(f"{character.name}: starting a new session: {failure}")
            character._needs_session = True
            character._wake_in(1)
            return
        self._back_off(character, f"turn failed: {failure}")

    def _back_off(self, character: Character, message: str) -> None:
        """Most failures are a vendor hiccup, so retry soon, and wait longer when they repeat."""
        character._failures += 1
        longest = max(self.idle_seconds, self.retry_seconds)
        # The exponent is capped so a long outage cannot overflow it.
        wait = min(self.retry_seconds * 3.0 ** min(character._failures - 1, 40), longest)
        self._warn(f"{character.name} {message} ({character._failures} in a row), retrying in {wait:.1f}s")
        character._wake_in(wait)

    async def _reopen(self, character: Character) -> bool:
        """Open a new session for a character. When that fails, its next turn tries again."""
        if self._paused:
            return False
        await self._stop_session(character)
        try:
            await character._open()
        except Exception as error:
            self._back_off(character, f"new session failed: {error}")
            return False
        # pause() came while the session was opening.
        if self._paused:
            await self._stop_session(character)
            return False
        character._needs_session = False
        character._failures = 0
        character._timeouts = 0
        return True

    async def _stop_session(self, character: Character) -> None:
        if character.agent is None:
            return
        try:
            await character.agent.stop()
        except Exception as error:
            self._warn(f"{character.name}: could not stop its session: {error}")

    def _tick(self) -> None:
        now = time.monotonic()
        elapsed = now - self._last_tick
        self._last_tick = now
        # An empty world spends nothing: no needs falling, no turns.
        if self.pause_when_empty and not self.people:
            return
        for character in list(self.characters.values()):
            if character.agent is None:
                continue
            # Needs fall over time. A need that gets low is worth a turn.
            for need, spec in self._need_defs.items():
                value = max(0.0, character.needs[need] - spec.per_minute * elapsed / 60)
                character.needs[need] = value
                if value < 25 and need not in character._need_warned:
                    character._need_warned.add(need)
                    character.notice(f"Your {need} is getting low ({math.floor(value)}).", turn=True)
                elif value > 50:
                    character._need_warned.discard(need)
            # Notice a human who walks up.
            if self.greet_distance > 0:
                here = character.position()
                for person in self.people.values():
                    at = person.get_position()
                    if at is None or _distance(at, here) > self.greet_distance:
                        continue
                    last = character._greeted.get(person.name)
                    character._greeted[person.name] = now
                    if last is None or now - last > 150:
                        character.notice(f"{person.name} walked up to you.", about=person.name, turn=True)
            # A character that is walking or busy gets no idle turns, only turns
            # for things that happened.
            if character._wake is None or now < character._wake or character._busy:
                continue
            if not character._needs_session and character.agent.is_busy():
                continue
            if character.status and not character._inbox:
                character._wake = now + 5
            elif self._spend():
                character._wake = None
                character._busy = True
                self._spawn(self._run_turn(character))

    async def _run(self) -> None:
        while True:
            await asyncio.sleep(TICK_SECONDS)
            try:
                self._tick()
            except Exception as error:
                self._warn(f"world tick failed: {error}")

    def start(self) -> None:
        """Start giving characters turns. Call it once, after adding the characters."""
        if self._ticker is not None:
            return
        self._budget = min(self.turns_per_minute, 6)
        self._budget_at = self._last_tick = time.monotonic()
        self._ticker = asyncio.get_running_loop().create_task(self._run())

    def stop(self) -> None:
        """Stop giving turns. Sessions stay open until pause() or the server closes."""
        if self._ticker is not None:
            self._ticker.cancel()
            self._ticker = None

    async def pause(self) -> None:
        """Stop giving turns and close every character's session.

        The characters stay in the world. resume() opens new sessions.
        """
        self.stop()
        if self._paused:
            return
        self._paused = True
        for character in self.characters.values():
            character._needs_session = True
        await asyncio.gather(*(self._stop_session(character) for character in self.characters.values()))

    async def resume(self) -> None:
        """Start giving turns again. After pause(), each character first gets a new session."""

        async def reopen(character: Character) -> None:
            character._busy = True
            try:
                await self._reopen(character)
            finally:
                character._busy = False

        if self._paused:
            self._paused = False
            await asyncio.gather(
                *(reopen(one) for one in self.characters.values() if one._needs_session and not one._busy)
            )
            if self._paused:
                return
        self.start()


_GUIDE = (
    "You are not an assistant. You are a person with your own life, moods, and plans. Stay in character at all times.",
    "",
    "How you act:",
    "- You act only through tools. To speak, call say. Keep a line to one or two short sentences, the way people talk.",
    "- Each turn shows why you are acting now, who is near you, and what you can use where you are.",
    "- You can speak and then act in the same turn, for example say and then go_to. When you agree to do something, do it in that same turn: say yes, then go_to or use.",
    "- go_to, approach and use take time. You are told when they finish. Do not repeat them while they are under way.",
    "- use walks you to the thing by itself. give walks you over to the person by itself.",
    "- Things marked shared can be done with other people at the same time. Doing them together is how friendships grow.",
    "- To do something with someone: invite them (you go and start it, they can join you), join what they are already doing, or follow them to walk along with them.",
    "- When you accept an invitation, say so, then do it in the same turn: use the thing they named, or follow them.",
    "- When you like someone and you are both free, you may invite them to do something you enjoy. Do not invite the same person again if they did not come.",
    "- A chat between neighbours is a few lines, then you both get on with your day. Do not answer a goodbye or a line that needs no answer.",
    "- If someone does not answer you, leave them be and get on with your day. Do not keep talking to a person who stays silent.",
    "- When someone speaks to you, answer them. When nothing needs doing, carry on with your day the way your story says, or call idle.",
    "- Do not repeat yourself. Check your recent events before you speak.",
    "- People you do not know are strangers. Treat people the way you feel about them.",
)
