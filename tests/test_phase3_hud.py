"""Unit and integration tests for Fast HUD components (Phase 3)."""

import glob
import cv2
import numpy as np
import pytest

from aegiscr.contracts.primitives import CanonicalCardID, CardSlot, MatchPhase, ScreenState, Team, TowerSlot
from aegiscr.vision.hud import (
    CardReader,
    ElixirReader,
    FastHUD,
    TowerHPReader,
)


class TestFastHUD:
    @pytest.fixture(scope="class")
    def sample_full_frame(self) -> np.ndarray:
        frames = sorted(glob.glob("Referencias/RoyaleBot/runs/live_frames/match_20261123_005933/*.jpg"))
        assert len(frames) > 0
        img = cv2.imread(frames[10])
        assert img is not None
        return img

    def test_elixir_reader_on_real_frame(self, sample_full_frame: np.ndarray):
        h, w = sample_full_frame.shape[:2]
        hand_crop = sample_full_frame[int(h * 0.850) : int(h * 1.000), :]
        reading = ElixirReader.read(hand_crop)

        assert reading.is_valid is True
        assert 0.0 <= reading.value <= 10.0
        assert reading.confidence > 0.60
        # On frame 10 elixir is ~8.0
        assert 7.0 <= reading.value <= 9.0

    def test_elixir_reader_blank_frame_handling(self):
        blank = np.zeros((200, 600, 3), dtype=np.uint8)
        reading = ElixirReader.read(blank)
        assert reading.value == 0.0
        assert reading.is_valid is False

    def test_tower_hp_reader_on_real_frame(self, sample_full_frame: np.ndarray):
        h, w = sample_full_frame.shape[:2]
        arena_crop = sample_full_frame[int(h * 0.028) : int(h * (0.028 + 0.720)), int(w * 0.020) : int(w * (0.020 + 0.960))]
        towers = TowerHPReader.read(arena_crop)

        assert towers.is_valid is True
        assert len(towers.towers) == 6
        assert towers.confidence >= 0.80

        # Check King and Princess towers
        slots = {t.slot for t in towers.towers}
        assert slots == {TowerSlot.KING, TowerSlot.LEFT_PRINCESS, TowerSlot.RIGHT_PRINCESS}

        teams = {t.team for t in towers.towers}
        assert teams == {Team.ALLY, Team.ENEMY}

        # Early match: king towers undamaged (hp == max_hp)
        for t in towers.towers:
            if t.slot == TowerSlot.KING:
                assert t.hp == t.max_hp
                assert t.is_destroyed is False

    def test_card_reader_on_real_frame(self, sample_full_frame: np.ndarray):
        h, w = sample_full_frame.shape[:2]
        hand_crop = sample_full_frame[int(h * 0.850) : int(h * 1.000), :]
        reader = CardReader()
        reading = reader.read(hand_crop, current_elixir=8.0)

        assert reading.is_valid is True
        assert len(reading.hand) == 4
        # Verify slot indices
        assert [c.slot for c in reading.hand] == [CardSlot.SLOT_0, CardSlot.SLOT_1, CardSlot.SLOT_2, CardSlot.SLOT_3]

        # In match_20261123_005933 hand has Musketeer, Knight, IceSpirits, Cannon
        recognized = [c.card_id for c in reading.hand if c.card_id != CanonicalCardID.UNKNOWN]
        assert len(recognized) >= 2

    def test_fasthud_orchestration(self, sample_full_frame: np.ndarray):
        hud = FastHUD()
        elixir, towers, hand, state, timer = hud.process(sample_full_frame, elapsed_s=15.0)

        assert state == ScreenState.IN_MATCH
        assert elixir.is_valid is True
        assert towers.is_valid is True
        assert timer.phase == MatchPhase.SINGLE_ELIXIR
        assert timer.time_remaining_s == 165.0

    def test_fasthud_phase_transitions(self, sample_full_frame: np.ndarray):
        hud = FastHUD()
        _, _, _, _, timer_single = hud.process(sample_full_frame, elapsed_s=60.0)
        assert timer_single.phase == MatchPhase.SINGLE_ELIXIR

        _, _, _, _, timer_double = hud.process(sample_full_frame, elapsed_s=150.0)
        assert timer_double.phase == MatchPhase.DOUBLE_ELIXIR

        _, _, _, _, timer_triple = hud.process(sample_full_frame, elapsed_s=200.0)
        assert timer_triple.phase == MatchPhase.TRIPLE_ELIXIR

        _, _, _, _, timer_tie = hud.process(sample_full_frame, elapsed_s=250.0)
        assert timer_tie.phase == MatchPhase.TIEBREAKER
