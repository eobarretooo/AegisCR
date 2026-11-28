"""DEF-P3-HIGH-01: every detector class routes to exactly one category; catalog costs are the single source."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from aegiscr.contracts.card_catalog import CARD_CATALOG
from aegiscr.contracts.primitives import CanonicalCardID, EntityKind
from aegiscr.state.belief_tracker import CARD_ELIXIR_COSTS
from aegiscr.vision.yolo_labels import (
    NON_UNIT_LABELS,
    PROJECTILE_LABELS,
    SPAWNED_LABEL_TO_PARENT,
    TOWER_LABELS,
    UNMAPPED_LABELS,
    YOLO_LABEL_TO_CANONICAL,
)

NAMES = Path(__file__).resolve().parents[1] / "Referencias/RoyaleBot/runs/yolo11_v3/yolo11s_cr.names.json"


def test_every_detector_class_has_exactly_one_route() -> None:
    if not NAMES.exists():
        pytest.skip("detector class list not available locally")
    labels = set(json.loads(NAMES.read_text(encoding="utf-8")).values())
    groups = [set(YOLO_LABEL_TO_CANONICAL), set(SPAWNED_LABEL_TO_PARENT), TOWER_LABELS, PROJECTILE_LABELS, NON_UNIT_LABELS, UNMAPPED_LABELS]
    assert set().union(*groups) == labels
    assert sum(len(g) for g in groups) == len(labels)
    assert len(UNMAPPED_LABELS) <= 0.05 * len(labels)


def test_evolutions_and_heroes_map_to_their_base_card() -> None:
    assert YOLO_LABEL_TO_CANONICAL["knight-hero"] == CanonicalCardID.KNIGHT
    assert YOLO_LABEL_TO_CANONICAL["wall-breaker-evolution"] == CanonicalCardID.WALL_BREAKERS
    assert YOLO_LABEL_TO_CANONICAL["ice-wizard-hero"] == CanonicalCardID.ICE_WIZARD
    assert "tesla-evolution-shock" in NON_UNIT_LABELS and "evolution-symbol" in NON_UNIT_LABELS


def test_catalog_kinds_and_costs() -> None:
    assert CARD_CATALOG[CanonicalCardID.GRAVEYARD].kind == EntityKind.SPELL
    assert CARD_CATALOG[CanonicalCardID.RAGE].kind == EntityKind.SPELL
    assert CARD_CATALOG[CanonicalCardID.TOMBSTONE].kind == EntityKind.BUILDING
    assert CARD_ELIXIR_COSTS[CanonicalCardID.HOG_RIDER] == 4
    assert CanonicalCardID.MIRROR not in CARD_ELIXIR_COSTS  # variable cost
    # Legacy string values are preserved for serialized states.
    assert (CanonicalCardID.ICE_GOLEM.value, CanonicalCardID.THE_LOG.value) == ("IceGolemite", "Log")
