"""Phase 7: shaping invariance, GAE with terminal / truncation, training guard, PFSP league, BC and PPO smoke."""

from __future__ import annotations

import numpy as np
import pytest

from aegiscr.contracts.primitives import Team, TowerSlot
from aegiscr.contracts.schemas import MatchState, TowerState
from aegiscr.training.league_manager import League
from aegiscr.training.reward_shaping import ShapingConfig, crowns, gae, potential, shaped
from aegiscr.training.training_guard import TrainingGuard


def towers(ally_hp, enemy_hp):
    return tuple(TowerState(s, Team.ALLY, h, 3000, is_destroyed=h <= 0) for s, h in zip(TowerSlot, ally_hp)) + \
        tuple(TowerState(s, Team.ENEMY, h, 3000, is_destroyed=h <= 0) for s, h in zip(TowerSlot, enemy_hp))


def test_shaping_telescopes_so_the_optimal_policy_is_unchanged() -> None:
    rng = np.random.default_rng(0)
    gamma = 0.99
    for _ in range(50):
        n = int(rng.integers(5, 40))
        r, phi = rng.normal(size=n), rng.normal(size=n + 1)
        term = np.zeros(n, bool)
        term[-1] = True
        disc = gamma ** np.arange(n)
        # shaped return = raw return - Phi(s_0): a constant per start state, whatever the actions were
        assert abs(float((disc * shaped(r, phi, term, gamma)).sum()) - (float((disc * r).sum()) - phi[0])) < 1e-9


def test_potential_is_zero_sum_between_seats_and_crowns_are_bounded() -> None:
    a = MatchState(towers=towers((3000, 1200, 0), (2500, 3000, 3000)))
    b = MatchState(towers=tuple(TowerState(t.slot, Team.ENEMY if t.team == Team.ALLY else Team.ALLY, t.hp, t.max_hp, is_destroyed=t.is_destroyed) for t in a.towers))
    assert abs(potential(a) + potential(b)) < 1e-12 and potential(a) < 0
    assert crowns(a, Team.ENEMY) == 1 and crowns(a, Team.ALLY) == 0
    kingless = MatchState(towers=towers((3000, 3000, 3000), (0, 0, 3000)))
    assert crowns(kingless, Team.ALLY) == 3


def test_gae_bootstraps_truncation_but_not_termination() -> None:
    r = np.array([0.0, 0.0, 1.0, 0.0, 0.0])
    v = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.9])
    term = np.array([False, False, True, False, False])
    trunc = np.array([False, False, False, False, True])
    adv, ret = gae(r, v, term, trunc, gamma=1.0, lam=1.0)
    assert abs(adv[2] - (1.0 - 0.3)) < 1e-12  # terminal: no bootstrap, no leak from step 3
    assert abs(adv[4] - (0.0 + 0.9 - 0.5)) < 1e-12  # truncated: bootstraps V(s_T)
    assert abs(adv[3] - ((0.0 + 0.5 - 0.4) + adv[4])) < 1e-12
    assert np.allclose(ret, adv + v[:-1])
    # truncated mid-rollout: bootstrap from that match's own next state, not the next match's first value v[2]
    adv2, _ = gae(np.zeros(2), np.array([0.2, 0.7, 0.4]), np.zeros(2, bool), np.array([True, False]), 1.0, 1.0, {0: 0.6})
    assert abs(adv2[0] - (0.6 - 0.2)) < 1e-12


def test_training_guard_needs_persistence_and_names_the_rollback() -> None:
    g = TrainingGuard(anchor_plays_per_min=20.0)
    ok = dict(entropy={"act": 0.5, "slot": 1.0, "tile": 3.0}, tile_counts=np.ones(50), card_counts=np.ones(8), kl=0.05)
    assert not g.check(1, 20.0, **ok).stop
    spam = dict(ok, tile_counts=np.r_[np.ones(10), 100.0])
    assert not g.check(2, 35.0, **spam).stop and not g.check(3, 35.0, **spam).stop
    v = g.check(4, 35.0, **spam)
    assert v.stop and v.rollback_to == 1 and any("plays/min" in r for r in v.reasons) and any("tile" in r for r in v.reasons)


def test_pfsp_league_keeps_the_anchor_and_prefers_hard_opponents() -> None:
    lg = League(max_snapshots=2)
    lg.set_anchor("bc", None)
    with pytest.raises(ValueError):
        lg.set_anchor("other", None)
    for k in range(4):
        lg.add(f"s{k}", None)
    assert [e.name for e in lg.entries] == ["bc", "s2", "s3"]
    for _ in range(30):
        lg.record("s2", 1.0)  # we crush s2
        lg.record("s3", 0.0)  # s3 crushes us
    w = dict(zip([e.name for e in lg.entries], lg.weights()))
    assert w["s3"] > w["bc"] > w["s2"] > 0


@pytest.fixture(scope="module")
def tiny_demos(tmp_path_factory):
    pytest.importorskip("royalegym")
    pytest.importorskip("royaleimitate")
    from aegiscr.training.il_dataset import DEFAULT_DATA_DIR, build, load
    import os

    if not os.path.isdir(DEFAULT_DATA_DIR):
        pytest.skip("IL_Replay is not in the local Hugging Face cache")
    out = tmp_path_factory.mktemp("il")
    build(str(out), matches=2, shard_matches=1)
    return load(str(out))


def test_bc_smoke_learns_and_reports_baselines(tiny_demos, tmp_path) -> None:
    pytest.importorskip("torch")
    from aegiscr.training.bc_trainer import BCConfig, train

    _, history = train(tiny_demos, str(tmp_path), BCConfig(epochs=1, max_steps=3, batch_size=64, val_fraction=0.5))
    h = history[-1]
    assert 0.0 <= h["card_top1"] <= 1.0 and "baseline_card_top1" in h and (tmp_path / "bc_policy.pt").exists()


def test_ppo_smoke_one_update_end_to_end(tiny_demos) -> None:
    torch = pytest.importorskip("torch")
    from royalegym import make_env

    from aegiscr.decision.policy_net import EntityAttentionPolicy
    from aegiscr.training.ppo_trainer import PPOConfig, collect, composer_opponent, update

    deck = ["HogRider", "Musketeer", "Cannon", "IceGolemite", "IceSpirits", "Skeletons", "Fireball", "Log"]
    cfg = PPOConfig(rollout_steps=24, minibatch=12, epochs=1, critic_burn_in=0, max_match_s=20.0)
    torch.manual_seed(0)
    model, anchor = EntityAttentionPolicy(), EntityAttentionPolicy()
    anchor.load_state_dict(model.state_dict())
    before = [p.detach().clone() for p in model.parameters()]
    rng = np.random.default_rng(0)
    ro = collect(lambda: make_env(deck=[deck, deck], decision_ms=250), model, composer_opponent(), cfg, rng)
    stats = update(model, anchor.eval(), torch.optim.Adam(model.parameters(), lr=1e-3), ro, cfg, 0, demos=tiny_demos, rng=rng)
    assert len(ro.actions) == 24 and all(np.isfinite(v) for k, v in stats.items() if k != "win_rate")
    assert any(not torch.equal(a, b) for a, b in zip(before, model.parameters()))


def test_wilson_interval_and_paired_evaluation_swaps_seats() -> None:
    pytest.importorskip("royalegym")
    from royalegym import make_env

    from aegiscr.training.evaluation import paired, random_agent, wilson

    lo, hi = wilson(50, 100)
    assert lo < 0.5 < hi and abs((lo + hi) / 2 - 0.5) < 1e-9 and hi - lo < 0.2
    assert wilson(0, 0) == (0.0, 1.0)
    deck = ["HogRider", "Musketeer", "Cannon", "IceGolemite", "IceSpirits", "Skeletons", "Fireball", "Log"]
    wait = lambda env, state, flat: 0  # noqa: E731
    r = paired(lambda seat: make_env(deck=[deck, deck], decision_ms=250), random_agent(np.random.default_rng(0)), wait, [7], 12.0)
    assert r["games"] == 2 and 0.0 <= r["score"] <= 1.0 and r["plays_per_min"] > 0 and 0.0 <= r["low_elixir_share"] <= 1.0


def test_curriculum_drill_episode_replays_red_script_and_truncates() -> None:
    pytest.importorskip("royalegym")
    from aegiscr.sim.drills import LOCKOUT_S, Scenario
    from aegiscr.training.curriculum import Curriculum

    deck = ["Knight"] * 8
    sc = Scenario("rush", "defence", "hold", deck, [(0.5, "HogRider", 3.5, 20.0)], success=lambda r: True, time_limit=6.0)
    cur = Curriculum([sc], lambda: [deck, deck], p_drill=1.0)
    env = cur.make_env()
    env.reset(seed=1)
    assert env._aegis_limit_s == LOCKOUT_S + 6.0
    opp, played = cur.opponent(lambda *a: 0), 0
    while env.agents and env.engine.state().tick * env.engine.state().tick_ms / 1000.0 < env._aegis_limit_s:
        a = opp(env, None, None)
        played += int(a > 0)
        env.step({"blue": 0, "red": a})
    cur.record(env)
    assert played == 1 and cur.games[0] == 3.0


def test_match_loo_advantage_is_centred_per_group_and_clipped() -> None:
    from aegiscr.training.batched_rollout import loo_rollout

    env = object()
    rec = lambda score, group, n: {"score": score, "group": group, "actions": [0] * n, "inputs": [{}] * n,  # noqa: E731
                                   "logp": [0.0] * n, "cards": [], "plays": 0, "env": env}
    ro = loo_rollout([rec(1.0, 0, 2), rec(0.0, 0, 3), rec(0.5, 1, 1), rec(0.5, 1, 1)], adv_clip=1.5)
    assert ro.adv.tolist() == [1.5, 1.5, -1.5, -1.5, -1.5, 0.0, 0.0]  # +2 / -2 clipped; a tied group gives 0
    assert ro.results == [1.0, 0.0, 0.5, 0.5]


def test_batched_rollout_plays_matches_with_a_shared_policy_opponent() -> None:
    torch = pytest.importorskip("torch")
    from royalegym import make_env

    from aegiscr.decision.policy_net import EntityAttentionPolicy
    from aegiscr.training.batched_rollout import BatchedPolicy, MatchSpec, run_matches

    torch.manual_seed(0)
    deck = ["HogRider", "Musketeer", "Cannon", "IceGolemite", "IceSpirits", "Skeletons", "Fireball", "Log"]
    opp = BatchedPolicy(EntityAttentionPolicy().eval())
    specs = [MatchSpec(lambda: make_env(deck=[deck, deck], decision_ms=250), k, opp, "self", 0) for k in range(3)]
    recs = run_matches(specs, EntityAttentionPolicy(), np.random.default_rng(0), max_match_s=12.0, in_flight=2)
    assert len(recs) == 3 and all(len(r["actions"]) == len(r["logp"]) > 0 and r["score"] in (0.0, 0.5, 1.0) for r in recs)
