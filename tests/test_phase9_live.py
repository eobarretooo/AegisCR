"""Phase 9: the live legal mask agrees with the engine, taps only go to MuMu, the agent only plays legal tiles."""

import numpy as np
import pytest


def _sim(deck, seed=0, steps=60):
    from royalegym import make_env

    from aegiscr.sim.observation import observers

    env = make_env(deck=[deck, deck], decision_ms=250)
    env.reset(seed=seed)
    seats = observers(env)
    for _ in range(steps):
        seats[0].observe()
        seats[1].observe()
        env.step({"blue": 0, "red": 0})
    return env, seats[0].observe()


def test_live_mask_matches_engine_and_fails_closed() -> None:
    pytest.importorskip("royalegym")
    from dataclasses import replace

    from aegiscr.contracts.primitives import ScreenState
    from aegiscr.decision.legal_mask import from_state

    deck = ["HogRider", "Musketeer", "Cannon", "IceGolemite", "IceSpirits", "Skeletons", "Fireball", "Log"]
    env, state = _sim(deck)
    live, eng = from_state(state), np.asarray(env.action_masks("blue"), bool)
    assert (live & ~eng).sum() == 0  # never offers a tile the engine refuses on this board
    assert (eng & ~live).sum() <= 4  # and misses at most a bridge tile or two
    assert not from_state(replace(state, hud_valid=False))[1:].any()
    assert not from_state(replace(state, screen_state=ScreenState.UNKNOWN))[1:].any()
    assert not from_state(replace(state, ally_elixir=0.0))[1:].any()


def test_tapper_refuses_any_device_but_mumu_and_maps_inside_the_screen() -> None:
    from aegiscr.live.adb_input import Tapper, card_centre, tile_pixel

    with pytest.raises(ValueError):
        Tapper(serial="R58M123ABC")  # a physical phone serial
    for slot in range(4):
        x, y = card_centre(slot, 720, 1280)
        assert 0 < x < 720 and 1056 < y < 1280  # in the hand strip
    xs = [card_centre(s, 720, 1280)[0] for s in range(4)]
    assert xs == sorted(xs)
    bx, by = tile_pixel(3, 14, 720, 1280)
    tx, ty = tile_pixel(3, 0, 720, 1280)
    assert 0 < bx < 360 and ty > by  # left half; our backline below the bridge


def test_live_agent_only_plays_legal_tiles() -> None:
    pytest.importorskip("royalegym")
    from aegiscr.decision.legal_mask import TILES_PER_SLOT, from_state
    from aegiscr.live.agent import LiveAgent

    class AlwaysPlay:  # a policy that wants to play everywhere: the mask and shield must keep it legal
        def run(self, x):
            return {"act_logits": np.array([[-5.0, 5.0]]), "slot_logits": np.zeros((1, 4)),
                    "tile_logits": np.zeros((1, 4, TILES_PER_SLOT))}

    deck = ["HogRider", "Musketeer", "Cannon", "IceGolemite", "IceSpirits", "Skeletons", "Fireball", "Log"]
    env, state = _sim(deck)
    agent, mask = LiveAgent(AlwaysPlay(), seed=0), from_state(state)
    for _ in range(50):
        d = agent.decide(state, 0.1)
        assert d.action == 0 or mask[d.action]


def test_navigator_taps_battle_in_lobby_and_ok_after_a_match() -> None:
    from aegiscr.live import navigator as nv

    lobby = np.zeros((1280, 720, 3), np.uint8)
    x1, y1, x2, y2 = nv.LOBBY_BOX
    ref = np.frombuffer(nv.LOBBY_REF, np.uint8).reshape(6, 16, 3)
    import cv2

    lobby[y1:y2, x1:x2] = cv2.resize(ref, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)
    other = np.full((1280, 720, 3), 90, np.uint8)
    n = nv.Navigator()
    assert n.step(lobby, in_match=False, now=0.0) == nv.BATTLE_XY
    assert n.step(lobby, in_match=False, now=1.0) is None  # cooldown: one tap per lobby visit
    assert n.step(other, in_match=True, now=2.0) is None
    n.match_over(now=10.0)
    assert n.step(other, in_match=False, now=11.0) is None  # end animation still playing
    taps = [n.step(other, in_match=False, now=10.0 + t) for t in range(2, 40)]
    assert taps.count(nv.OK_XY) == nv.OK_MAX  # bounded: never taps OK forever on an unknown screen


def test_ledger_confirms_a_play_when_its_card_leaves_the_hand() -> None:
    from aegiscr.contracts.geometry import TilePoint
    from aegiscr.contracts.primitives import ActionStatus, CanonicalCardID as C, CardSlot
    from aegiscr.contracts.schemas import ActionCommand
    from aegiscr.state.pending_ledger import PendingActionLedger

    led = PendingActionLedger(clock=lambda: 0.0)
    cmd = ActionCommand("a1", CardSlot.SLOT_0, C.FIREBALL, TilePoint(9.5, 25.5), 4, 0.0)
    led.reserve_and_send(cmd, available_elixir=8.0, sent_time_s=10.0)
    hand_before = [C.FIREBALL, C.HOG_RIDER, C.CANNON, C.THE_LOG]
    hand_after = [C.SKELETONS, C.HOG_RIDER, C.CANNON, C.THE_LOG]
    assert led.check_hand(hand_before, True, current_time_s=10.5) == []  # still in hand: not taken yet
    assert led.check_hand(hand_after, False, current_time_s=10.6) == []  # unreadable hand confirms nothing
    assert led.check_hand(hand_after, True, current_time_s=10.7)[0].command.command_id == "a1"
    assert led.all_actions[0].status == ActionStatus.CONFIRMED and led.reserved_elixir == 0


def test_tapper_reports_a_tap_it_could_not_deliver() -> None:
    from aegiscr.live.adb_input import MUMU_SERIAL, Tapper

    t = Tapper(MUMU_SERIAL, adb=r"Z:\no\such\adb.exe")
    assert t.play((100, 1150), (200, 700)) is False and t.tap((360, 975)) is False


def test_parallel_dataset_workers_never_share_a_shard_file_and_streaming_needs_two_shards(tmp_path) -> None:
    pytest.importorskip("royalegym")
    pytest.importorskip("royaleimitate")
    from aegiscr.training.bc_trainer import train_streaming
    from aegiscr.training.il_dataset import DEFAULT_DATA_DIR, build

    import os

    if not os.path.isdir(DEFAULT_DATA_DIR):
        pytest.skip("IL_Replay not cached locally")
    for w in (0, 1):
        build(str(tmp_path), 1, decision_ms=250, start=3000, workers=2, worker=w, shard_matches=1)
    names = sorted(p.name for p in tmp_path.glob("shard-*.npz"))
    assert names == ["shard-00000-w0.npz", "shard-00000-w1.npz"]
    one = tmp_path / "one"
    one.mkdir()
    (tmp_path / names[0]).rename(one / names[0])
    with pytest.raises(ValueError):
        train_streaming(str(one), str(tmp_path / "out"))


def test_a_unit_where_we_just_played_that_card_is_ours() -> None:
    from aegiscr.contracts.geometry import TilePoint
    from aegiscr.contracts.primitives import CanonicalCardID as C, CardSlot, EntityKind, Team
    from aegiscr.contracts.schemas import ActionCommand
    from aegiscr.state.pending_ledger import PendingActionLedger
    from aegiscr.vision.detector import DetectedEntity
    from aegiscr.vision.pipeline import own_plays_are_ours

    led = PendingActionLedger(clock=lambda: 0.0)
    led.reserve_and_send(ActionCommand("g", CardSlot.SLOT_0, C.ICE_GOLEM, TilePoint(2.5, 14.5), 2, 0.0), 8.0, sent_time_s=100.0)
    det = lambda card, x, y: DetectedEntity((0, 0, 1, 1), TilePoint(x, y), card, "x", Team.ENEMY, EntityKind.TROOP, 0.9)  # noqa: E731
    out = own_plays_are_ours([det(C.ICE_GOLEM, 3.4, 14.8), det(C.ICE_GOLEM, 14.0, 14.0), det(C.KNIGHT, 3.0, 14.0)],
                             led.all_actions, 101.0)
    assert [d.team for d in out] == [Team.ALLY, Team.ENEMY, Team.ENEMY]  # only our card, near our play
    assert own_plays_are_ours(out[:1], led.all_actions, 106.0)[0].team == Team.ALLY  # already ally stays
    assert own_plays_are_ours([det(C.ICE_GOLEM, 3.4, 14.8)], led.all_actions, 106.0)[0].team == Team.ENEMY  # too late
