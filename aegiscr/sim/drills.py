"""Deterministic tactical drills in RoyaleSim: one interaction each, judged on the engine's ground truth.

ClashAI's drills (sim/drills_hogeq.py) were the model: a scenario, a goal, success / failure predicates. Theirs are
written for one deck each on their own engine and train a policy; these run the full AegisCR decision stack
(SimObserver -> LegalPlacementMask -> TacticalComposer) as Blue on RoyaleSim, against a scripted Red, across decks,
and every scenario that has a lane runs in both lanes.
Coordinates in scripts are Blue's frame (tiles, y = 0 Blue's backline); Red's plays are rotated into its own frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from aegiscr.contracts.card_roles import cost
from aegiscr.contracts.geometry import TilePoint
from aegiscr.contracts.primitives import CanonicalCardID, EntityKind, Team
from aegiscr.contracts.schemas import EntityState, MatchState
from aegiscr.decision.legal_mask import LegalPlacementMask, encode
from aegiscr.decision.tactical_composer import TacticalComposer

DECISION_MS = 100
LOCKOUT_S = 4.6  # the engine refuses every deploy for the first 90 ticks


@dataclass
class Run:
    """What a drill run recorded, for its predicates."""
    env: object
    sc: "Scenario"
    plays: List[Tuple[float, CanonicalCardID, float, float, str]] = field(default_factory=list)  # Blue: (t, card, x, y, module)
    hp0: Dict[str, int] = field(default_factory=dict)
    t0: float = 0.0
    elixir_trace: List[Tuple[float, float]] = field(default_factory=list)
    shield: List[str] = field(default_factory=list)
    latency_ms: List[float] = field(default_factory=list)

    def now(self) -> float:
        st = self.env.engine.state()
        return st.tick * st.tick_ms / 1000.0 - self.t0

    def tower_hp(self, team: int) -> List[int]:
        return list(self.env.engine.state().players[team].tower_hp)

    def ally_lost(self) -> int:
        now = self.tower_hp(0)
        return sum(max(0, a - b) for a, b in zip(self.hp0["blue"], now))

    def enemy_lost(self) -> int:
        now = self.tower_hp(1)
        return sum(max(0, a - b) for a, b in zip(self.hp0["red"], now))

    def played(self, pred: Callable[[CanonicalCardID], bool], within_s: float = 1e9) -> bool:
        return any(pred(c) and t - self.t0 <= within_s for t, c, _, _, _ in self.plays)

    def spent(self, within_s: float = 1e9, module: Optional[str] = None) -> float:
        return sum(cost(c) for t, c, _, _, m in self.plays if t - self.t0 <= within_s and (module is None or m == module))


@dataclass
class Scenario:
    name: str
    category: str
    goal: str
    blue_deck: Sequence[str]
    red_script: Sequence[Tuple[float, str, float, float]]  # (seconds after t0, engine card, x, y) in Blue's frame
    success: Callable[[Run], bool]
    failure: Callable[[Run], bool] = lambda r: False
    time_limit: float = 15.0
    blue_script: Sequence[Tuple[float, str, float, float]] = ()  # forced Blue plays (e.g. to spend elixir first)
    noise: Optional[Callable[[MatchState, float], MatchState]] = None  # perception corruption seen by Blue only
    seed: int = 0

    def mirrored(self) -> "Scenario":
        flip = lambda s: tuple((t, c, 18.0 - x, y) for t, c, x, y in s)  # noqa: E731
        return Scenario(self.name + "@right", self.category, self.goal, self.blue_deck, flip(self.red_script), self.success,
                        self.failure, self.time_limit, flip(self.blue_script), self.noise, self.seed + 1)


def _deck(cards: Sequence[str]) -> List[str]:
    cards = list(cards)
    return (cards * 8)[:8]


def _slot_of(env, team: int, name: str) -> Optional[int]:
    names = {c.card_id: c.name for c in env.engine.cards()}
    hand = env.engine.state().players[team].hand
    return next((i for i, c in enumerate(hand) if names.get(c) == name), None)


def _scripted_action(env, team: int, name: str, x: float, y: float) -> Optional[int]:
    slot = _slot_of(env, team, name)
    if slot is None:
        return None
    tx, ty = int(min(max(x, 0), 17.99)), int(min(max(y, 0), 31.99))
    if team == 1:
        tx, ty = 17 - tx, 31 - ty  # Red's own frame
    a = encode(slot, tx, ty)
    return a if env.action_masks(("blue", "red")[team])[a] else None


def run_scenario(sc: Scenario, composer: Optional[TacticalComposer] = None) -> Tuple[bool, str, Run]:
    from royalegym import make_env

    from aegiscr.sim.observation import SimObserver

    composer = composer or TacticalComposer()
    red_cards = sorted({c for _, c, _, _ in sc.red_script}) or ["Knight"]
    env = make_env(deck=[list(sc.blue_deck), _deck(red_cards)], decision_ms=DECISION_MS)
    env.reset(seed=sc.seed)
    blue = SimObserver(env, 0)
    run = Run(env, sc)
    while env.engine.state().tick * env.engine.state().tick_ms / 1000.0 < LOCKOUT_S:
        env.step({a: 0 for a in env.agents})
        blue.observe()
    run.t0 = env.engine.state().tick * env.engine.state().tick_ms / 1000.0
    run.hp0 = {"blue": run.tower_hp(0), "red": run.tower_hp(1)}
    red_todo, blue_todo = list(sc.red_script), list(sc.blue_script)
    while env.agents:
        st = env.engine.state()
        t = st.tick * st.tick_ms / 1000.0
        if t - run.t0 > sc.time_limit:
            break
        state = blue.observe()
        if sc.noise is not None:
            state = sc.noise(state, t - run.t0)
        actions = {"blue": 0, "red": 0}
        module = "script"
        if red_todo and t - run.t0 >= red_todo[0][0]:
            a = _scripted_action(env, 1, *red_todo[0][1:])
            if a is not None:
                actions["red"] = a
                red_todo.pop(0)
        if blue_todo and t - run.t0 >= blue_todo[0][0]:
            a = _scripted_action(env, 0, *blue_todo[0][1:])
            if a is not None:
                actions["blue"] = a
                blue_todo.pop(0)
        else:
            mask = LegalPlacementMask.factor(LegalPlacementMask.from_env(env, "blue"))
            d = composer.decide(state, mask)
            run.shield += [e.kind for e in d.shield_events if e.applied]
            run.latency_ms.append(d.latency_ms)
            if d.slot is not None:
                actions["blue"] = d.action
                module = max(d.contributions, key=lambda c: c[1])[0] if d.contributions else "policy"
        if actions["blue"]:
            slot = (actions["blue"] - 1) // 576
            card = state.hand[slot].card_id
            rest = (actions["blue"] - 1) % 576
            run.plays.append((t, card, rest % 18 + 0.5, rest // 18 + 0.5, module))
        run.elixir_trace.append((t - run.t0, st.players[0].elixir_milli / 1000.0))
        env.step(actions)
        if sc.failure(run):
            return False, "failure predicate", run
        if sc.success(run):
            return True, "success", run
    ok = sc.success(run)
    return ok, "success at time limit" if ok else "time limit", run


def ghost_near_our_tower(state: MatchState, t: float) -> MatchState:
    """Vision ghost: an unidentified low-confidence 'enemy' standing next to our left princess tower."""
    from dataclasses import replace

    ghost = EntityState(9_999_001, CanonicalCardID.UNKNOWN, Team.ENEMY, EntityKind.TROOP, TilePoint(4.5, 9.5), 500, 500, is_uncertain=True)
    return replace(state, entities=state.entities + (ghost,))


def elixir_sat_full(run: Run, seconds: float = 3.0) -> bool:
    """Blue's bar stayed at 10 for `seconds` in a row."""
    full = 0.0
    for (t1, e1), (t2, _) in zip(run.elixir_trace, run.elixir_trace[1:]):
        full = full + (t2 - t1) if e1 >= 9.99 else 0.0
        if full >= seconds:
            return True
    return False


def unit_crossed(run: Run, pred: Callable[[CanonicalCardID], bool]) -> bool:
    """A Blue unit of a matching card stands in the enemy half."""
    from aegiscr.sim.recorder import canonical_from_engine_name

    st = run.env.engine.state()
    names = {c.card_id: c.name for c in run.env.engine.cards()}
    return any(e.team == 0 and e.y / 18000.0 > 17.0 and pred(canonical_from_engine_name(names.get(e.card_id, ""))) for e in st.entities)


def summary(results: Sequence[Tuple[Scenario, bool, str]]) -> Dict[str, Dict[str, int]]:
    by: Dict[str, Dict[str, int]] = {}
    for sc, ok, _ in results:
        d = by.setdefault(sc.category, {"pass": 0, "total": 0})
        d["total"] += 1
        d["pass"] += int(ok)
    return by
