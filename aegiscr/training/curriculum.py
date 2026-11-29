"""Curriculum: Phase 6 drills as short PPO episodes, mixed with full matches against the league.

ClashAI trained one drill per deck as a separate stage; here a share `p_drill` of episodes is a drill (Blue gets the
drill's deck, Red replays the drill's script after the deploy lockout, the episode is truncated at the drill's time
limit) and the rest are full matches, so drills sharpen interactions without the policy forgetting whole games.
Drills are sampled by difficulty like the league (weight (1 - p)^2 + floor, p the smoothed share of drill episodes
in which Blue lost less tower HP than it took), so the ones already solved still come back now and then.
Usage with ppo_trainer.collect: pass curriculum.make_env and curriculum.opponent(league_opponent).
"""

from __future__ import annotations

from typing import Callable, Optional, Sequence

import numpy as np

from aegiscr.sim.drills import LOCKOUT_S, Scenario, _deck, _scripted_action


class Curriculum:
    def __init__(self, scenarios: Sequence[Scenario], full_match_deck: Callable[[], list], p_drill: float = 0.3,
                 decision_ms: int = 250, seed: int = 0, floor: float = 0.05) -> None:
        self.scenarios = list(scenarios)
        self.full = full_match_deck  # () -> [blue_deck, red_deck] for a full match
        self.p_drill, self.decision_ms, self.floor = p_drill, decision_ms, floor
        self.rng = np.random.default_rng(seed)
        self.wins = np.ones(len(self.scenarios))
        self.games = np.full(len(self.scenarios), 2.0)

    def weights(self) -> np.ndarray:
        w = (1.0 - self.wins / self.games) ** 2 + self.floor
        return w / w.sum()

    def pick(self) -> int:
        """A drill index, harder drills more often."""
        return int(self.rng.choice(len(self.scenarios), p=self.weights()))

    def env_for(self, i: int):
        from royalegym import make_env

        sc = self.scenarios[i]
        red = sorted({c for _, c, _, _ in sc.red_script}) or ["Knight"]
        env = make_env(deck=[list(sc.blue_deck), _deck(red)], decision_ms=self.decision_ms)
        env._aegis_drill, env._aegis_limit_s, env._aegis_todo = i, LOCKOUT_S + sc.time_limit, list(sc.red_script)
        return env

    def make_env(self):
        from royalegym import make_env

        if self.scenarios and self.rng.random() < self.p_drill:
            return self.env_for(self.pick())
        return make_env(deck=self.full(), decision_ms=self.decision_ms)

    def record(self, env) -> None:
        """Call when an episode ends; a drill counts as solved if Blue lost no more tower HP than Red."""
        i = getattr(env, "_aegis_drill", None)
        if i is None:
            return
        st = env.engine.state()
        hp0 = getattr(env, "_aegis_hp0", None) or [list(p.tower_hp) for p in st.players]
        lost = [sum(hp0[t]) - sum(st.players[t].tower_hp) for t in (0, 1)]
        self.wins[i] += float(lost[0] <= lost[1])
        self.games[i] += 1.0

    def opponent(self, league_opponent: Callable) -> Callable:
        """Red: the drill script on drill episodes, the league opponent on full matches."""
        def act(env, state, flat):
            todo: Optional[list] = getattr(env, "_aegis_todo", None)
            if todo is None:
                return league_opponent(env, state, flat)
            st = env.engine.state()
            t = st.tick * st.tick_ms / 1000.0
            if not hasattr(env, "_aegis_hp0") and t >= LOCKOUT_S:
                env._aegis_hp0 = [list(p.tower_hp) for p in st.players]
            if todo and t - LOCKOUT_S >= todo[0][0]:
                a = _scripted_action(env, 1, *todo[0][1:])
                if a is not None:
                    todo.pop(0)
                    return a
            return 0
        return act
