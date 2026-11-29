"""Phase 5: legal mask, policy equivariance, vocabulary growth, ONNX parity, decoder and strategic context."""

from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from aegiscr.contracts.geometry import TilePoint  # noqa: E402
from aegiscr.contracts.primitives import CanonicalCardID as C, EntityKind, MatchPhase, Team, TowerSlot  # noqa: E402
from aegiscr.contracts.schemas import BeliefState, EntityState, MatchState, TowerState  # noqa: E402
from aegiscr.decision.decoder import ActionDecoder, torch_log_prob  # noqa: E402
from aegiscr.decision.features import INPUT_NAMES, build_policy_input  # noqa: E402
from aegiscr.decision.legal_mask import N_ACTIONS, WAIT, LegalPlacementMask, decode, encode  # noqa: E402
from aegiscr.decision.policy_net import EntityAttentionPolicy, to_tensors  # noqa: E402
from aegiscr.decision.reranker import IdentityReranker, top_k  # noqa: E402
from aegiscr.decision.strategic_context import MODES, StrategicModeContext  # noqa: E402

DECKS = [["Knight", "Fireball", "Cannon", "Musketeer", "HogRider", "Log", "Skeletons", "IceSpirits"],
         ["Giant", "Witch", "Zap", "Tombstone", "Arrows", "MiniPekka", "Valkyrie", "Wizard"]]
HAND_KEYS = ("hand_cards", "hand_forms", "hand_feats")


@pytest.fixture(scope="module")
def sim_batch():
    """A mid-match RoyaleGym state seen by Red, with its exact legal mask."""
    pytest.importorskip("royalegym")
    from royalegym import make_env

    from aegiscr.sim.observation import observers

    env = make_env(deck=DECKS, decision_ms=100)
    env.reset(seed=11)
    obs, rng = observers(env), np.random.default_rng(0)
    for _ in range(260):
        acts = {}
        for a in env.agents:
            legal = np.flatnonzero(env.action_masks(a))
            legal = legal[legal != 0]
            acts[a] = int(rng.choice(legal)) if len(legal) and rng.random() < 0.02 else 0
        env.step(acts)
        states = [o.observe() for o in obs]
    state = states[1]
    flat = LegalPlacementMask.from_env(env, "red")
    fm = LegalPlacementMask.factor(flat)
    x = build_policy_input(state, StrategicModeContext().evaluate(state)).batched()
    x["slot_mask"], x["tile_mask"] = fm.slot[None], fm.tile[None]
    return env, state, flat, x


def test_action_layout_roundtrip_and_ledger() -> None:
    assert decode(encode(3, 17, 31)) == (3, 17, 31) and encode(0, 0, 0) == 1 and N_ACTIONS == 2305
    flat = np.ones(N_ACTIONS, bool)
    out = LegalPlacementMask.apply_ledger(flat, [3, 4, 5, 2], available_elixir=7.0, reserved_elixir=3.0)  # 4 left
    fm = LegalPlacementMask.factor(out)
    assert out[WAIT] and fm.slot.tolist() == [True, True, False, True] and fm.act


def test_mask_matches_engine_check_deploy(sim_batch) -> None:
    from royalegym.action import mask_disagreements

    env, _, flat, _ = sim_batch
    assert flat[1:].any()
    for team in (0, 1):
        assert mask_disagreements(env.engine, env.action_parser, env.engine.state(), team) == []


def test_observer_frames_and_towers(sim_batch) -> None:
    env, red, _, _ = sim_batch
    kings = {t.team: t for t in red.towers if t.slot == TowerSlot.KING}
    st = env.engine.state()
    assert kings[Team.ALLY].hp == st.players[1].tower_hp[0] and kings[Team.ENEMY].hp == st.players[0].tower_hp[0]
    assert len(red.hand) == 4 and all(e.kind != EntityKind.TOWER for e in red.entities)
    for e in red.entities:  # Red's own units live mostly in its own half after the 180-degree rotation
        assert 0.0 <= e.position.x <= 18.0 and 0.0 <= e.position.y <= 32.0


def _perm(batch: dict, perm: list) -> dict:
    out = dict(batch)
    for k in HAND_KEYS + ("slot_mask", "tile_mask"):
        out[k] = batch[k][:, perm]
    return out


def test_hand_permutation_equivariance(sim_batch) -> None:
    _, _, _, x = sim_batch
    torch.manual_seed(0)
    model = EntityAttentionPolicy().eval()
    for perm in ([1, 0, 2, 3], [3, 2, 1, 0], [2, 3, 0, 1]):
        with torch.no_grad():
            a, b = model(**to_tensors(x)), model(**to_tensors(_perm(x, perm)))
        assert (b["slot_logits"] - a["slot_logits"][:, perm]).abs().max() < 1e-5
        assert (b["tile_logits"] - a["tile_logits"][:, perm]).abs().max() < 1e-5
        for k in ("act_logits", "value", "value_logits", "aux"):
            assert (b[k] - a[k]).abs().max() < 1e-5


def test_masked_logits_never_pick_illegal_and_logprob_parity(sim_batch) -> None:
    _, _, flat, x = sim_batch
    torch.manual_seed(1)
    model = EntityAttentionPolicy().eval()
    with torch.no_grad():
        out = model(**to_tensors(x))
    np_out = {k: v.numpy() for k, v in out.items()}
    rng = np.random.default_rng(0)
    dec = ActionDecoder(greedy=False)
    for _ in range(50):
        d = dec.decode(np_out, rng)
        assert flat[d.action]
        lp = torch_log_prob(out, torch.tensor([d.action]))
        assert abs(float(lp[0]) - d.log_prob) < 1e-4
    cands = IdentityReranker().rerank(top_k(np_out, k=6), None)
    assert all(flat[c.action] for c in cands) and len(cands) <= 7 and WAIT in {c.action for c in cands}


def test_grown_vocabulary_keeps_existing_outputs(sim_batch) -> None:
    _, _, _, x = sim_batch
    torch.manual_seed(2)
    model = EntityAttentionPolicy().eval()
    with torch.no_grad():
        before = model(**to_tensors(x))
        model.grow_vocab(5)
        after = model(**to_tensors(x))
    assert all(float((after[k] - before[k]).abs().max()) == 0.0 for k in before)


def test_onnx_export_parity(sim_batch, tmp_path) -> None:
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from aegiscr.decision.onnx_policy import OnnxPolicyRunner, export_onnx

    _, _, _, x = sim_batch
    torch.manual_seed(3)
    model = EntityAttentionPolicy().eval()
    path = export_onnx(model, tmp_path / "policy.onnx", to_tensors(x))
    got = OnnxPolicyRunner(path).run(x)
    with torch.no_grad():
        ref = model(**to_tensors(x))
    assert max(float(np.abs(got[k] - ref[k].numpy()).max()) for k in got) < 1e-4


def test_strategic_context_responds_to_threat_late_game_and_low_elixir() -> None:
    ctx = StrategicModeContext()
    towers = tuple(TowerState(s, t, 3000, 3000) for t in (Team.ALLY, Team.ENEMY) for s in TowerSlot)
    belief = BeliefState(known_opponent_deck=(C.UNKNOWN,) * 8, opponent_elixir_min=4, opponent_elixir_mode=5, opponent_elixir_max=6)
    push = tuple(EntityState(i, card, Team.ENEMY, EntityKind.TROOP, TilePoint(3.5, 8.0), 100, 100) for i, card in enumerate((C.GOLEM, C.NIGHT_WITCH, C.BABY_DRAGON)))
    assert ctx.evaluate(MatchState(ally_elixir=7, towers=towers, entities=push, belief=belief)).mode == "defend"
    late = ctx.evaluate(MatchState(ally_elixir=7, towers=towers, belief=belief, phase=MatchPhase.TIEBREAKER, time_remaining_s=10))
    assert late.mode == "spell_cycle"
    calm = ctx.evaluate(MatchState(ally_elixir=2, towers=towers, belief=belief))
    assert calm.mode == "elixir_bank" and abs(float(calm.probs.sum()) - 1.0) < 1e-6 and len(calm.probs) == len(MODES)


def test_policy_input_shapes_are_fixed() -> None:
    empty = build_policy_input(MatchState(), StrategicModeContext().evaluate(MatchState()))
    many = MatchState(entities=tuple(EntityState(i, C.SKELETONS, Team.ENEMY, EntityKind.TROOP, TilePoint(9, i % 32), 1, 1) for i in range(100)))
    full = build_policy_input(many, StrategicModeContext().evaluate(many))
    for k in INPUT_NAMES:
        assert getattr(empty, k).shape == getattr(full, k).shape and getattr(empty, k).dtype == getattr(full, k).dtype


def test_observer_sees_instant_spells() -> None:
    """Zap resolves inside its deploy tick and never reaches st.spells; the other seat must still see the play."""
    pytest.importorskip("royalegym")
    from royalegym import make_env

    from aegiscr.sim.observation import observers

    env = make_env(deck=DECKS, decision_ms=100)
    env.reset(seed=5)
    blue, _ = observers(env)
    for _ in range(60):  # past the 4.5 s opening lockout
        env.step({a: 0 for a in env.agents})
        blue.observe()
    st = env.engine.state()
    names = {c.card_id: c.name for c in env.engine.cards()}
    slot = [names[c] for c in st.players[1].hand].index("Zap") if "Zap" in [names[c] for c in st.players[1].hand] else None
    if slot is None:
        pytest.skip("Zap not in Red's opening hand for this seed")
    env.step({"blue": 0, "red": encode(slot, 9, 20)})
    seen = blue.observe()
    assert any(e.card_id == C.ZAP and e.team == Team.ENEMY for e in seen.entities)
    assert C.ZAP in seen.belief.known_opponent_deck
