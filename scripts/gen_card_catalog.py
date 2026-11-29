"""Generates the card catalog, the CanonicalCardID members and the YOLO label map (DEF-P3-HIGH-01).

Inputs (local, not in Git):
  --cards  ClashAI cards_stats.json (clashroyale.fandom.com level-11 vardefines, CC BY-SA, revid per card)
  --names  yolo11s_cr.names.json (the 267 detector classes)
Outputs: aegiscr/contracts/card_catalog.py, aegiscr/vision/yolo_labels.py and the generated block in
aegiscr/contracts/primitives.py. Re-run after the card source or the detector class list changes.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

REPO = Path(__file__).resolve().parents[1]
BEGIN, END = "    # --- generated cards begin ---\n", "    # --- generated cards end ---\n"


# YOLO label -> catalog key where the label is not the catalog key itself.
LABEL_OVERRIDES = {
    "archer": "archers", "barbarian": "barbarians", "bat": "bats", "elite-barbarian": "elite_barbarians",
    "goblin": "goblins", "guard": "guards", "minion": "minions", "skeleton": "skeletons",
    "spear-goblin": "spear_goblins", "wall-breaker": "wall_breakers", "royal-recruit": "royal_recruits",
    "royal-hog": "royal_hogs", "rascal-boy": "rascals", "rascal-girl": "rascals", "zappy": "zappies",
    "skeleton-dragon": "skeleton_dragons", "skeleton-army": "skeleton_army", "elixir-golem-big": "elixir_golem",
    "phoenix-big": "phoenix",
}
# Units spawned by another card: they resolve to the parent card but are not a play of it.
SPAWNED_LABELS = {
    "golemite": "golem", "lava-pup": "lava_hound", "elixir-golem-mid": "elixir_golem",
    "elixir-golem-small": "elixir_golem", "phoenix-egg": "phoenix", "phoenix-small": "phoenix",
}
TOWER_LABELS = {
    "king-tower", "queen-tower", "cannoneer-tower", "dagger-duchess-tower", "tower-bar", "king-tower-bar",
    "dagger-duchess-tower-bar", "royal-chef",
}
PROJECTILE_LABELS = {"axe", "bomb", "goblin-ball"}
NON_UNIT_LABELS = {
    "bar", "bar-level", "clock", "dirt", "elixir", "emote", "evolution-symbol", "ice-spirit-evolution-symbol",
    "tesla-evolution-shock", "selected", "text", "skeleton-king-bar", "skeleton-king-skill", "pad_belong",
}


def camel(display: str) -> str:
    return "".join(w[:1].upper() + w[1:] for w in re.split(r"[^0-9A-Za-z]+", display) if w)


def base_label(label: str) -> str:
    for suffix in ("-evolution", "-hero"):
        if label.endswith(suffix):
            return label[: -len(suffix)]
    return label


def resolve(label: str, cards: Dict[str, dict]) -> Tuple[str, Optional[str]]:
    """-> (category, catalog key). category: unit | spawned | tower | projectile | non_unit | unmapped."""
    if label in TOWER_LABELS:
        return "tower", None
    if label in NON_UNIT_LABELS or label.startswith("pad_"):
        return "non_unit", None
    if label in PROJECTILE_LABELS:
        return "projectile", None
    if label in SPAWNED_LABELS:
        return "spawned", SPAWNED_LABELS[label]
    base = base_label(label)
    if label == "goblin-hero":
        base = "goblin"
    for cand in (LABEL_OVERRIDES.get(base), base.replace("-", "_"), base.replace("-", "_") + "s"):
        if cand in cards:
            return "unit", cand
    return "unmapped", None


def engine_cards() -> Dict[str, dict]:
    """RoyaleSim's card table keyed by a normalised name; empty when royalegym is not installed."""
    try:
        from royalegym import make_env
    except ImportError:
        return {}
    engine = make_env(deck=["Knight"] * 8).engine
    data = json.loads(engine.embedded_cards)
    placement = {c.name: int(c.placement) for c in engine.cards()}
    areas = data.get("area_effect_objects", {})
    for c in data["cards"]:
        c["_placement"] = placement.get(c["name"])
        c["_area"] = areas.get(((c.get("spell") or {}).get("area_effect_object") or {}).get("name", ""), {})
    norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())  # noqa: E731
    by = {norm(c["display_name"]): c for c in data["cards"] if c.get("display_name")}
    return by | {norm(c["name"]): c for c in data["cards"]}  # internal names win (Archer vs a display alias)


def engine_tags(e: Optional[dict]) -> str:
    """CardInfo tail: targets_buildings, hits_ground, area_radius_tiles, spawns, spell tower damage, engine_tags,
    deploys_anywhere."""
    if e is None:
        return "False, True, 0.0, False, None, False, False"
    proj = e.get("projectile") or {}
    radius = (e.get("area_damage_radius_milli") or proj.get("radius_milli") or 0) / 1000.0
    spawns = bool(e.get("spawner") or e.get("death_spawn") or (e.get("summon_character") and e["kind"] == "spell"))
    tower = None
    if e["kind"] == "spell" and e.get("damage"):
        mult = (e.get("level_scaling") or {}).get("multiplier_percent_by_level") or []
        if len(mult) > 10:  # index 10 = card level 11 (base HP 663 x 256 % = 1697, the level-11 Hog)
            tower = int(e["damage"] * mult[10] / 100 * (e.get("crown_tower_damage_percent") or 100) / 100)
    # troops put down on the enemy side: a tunnel or anywhere-but-water deploy (royalegym Placement 5 / 4), or a spell
    # whose area effect spawns characters there (its action graph lists them)
    area = e.get("_area") or {}
    characters = [x for x in (area.get("action_graph") or {}).get("spawns") or [] if x.startswith("CharacterType:")]  # not buffs / areas (Clone, Vines)
    anywhere = e.get("_placement") in (4, 5) or (e["kind"] == "spell" and bool(area.get("spawn_character") or characters))
    return f"{bool(e.get('target_only_buildings'))!r}, {bool(e.get('attacks_ground', True))!r}, {radius!r}, {spawns!r}, {tower!r}, True, {anywhere!r}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cards", default=str(REPO / "Referencias/ClashAI/hogeq/config/cards_stats.json"))
    ap.add_argument("--names", default=str(REPO / "Referencias/RoyaleBot/runs/yolo11_v3/yolo11s_cr.names.json"))
    args = ap.parse_args()

    raw = json.loads(Path(args.cards).read_text(encoding="utf-8"))
    cards = {k: v for k, v in raw["cards"].items() if not k.endswith(("_evo", "_hero")) and "evolution" not in v}
    names = sorted(json.loads(Path(args.names).read_text(encoding="utf-8")).values())

    prim = REPO / "aegiscr/contracts/primitives.py"
    text = prim.read_text(encoding="utf-8")
    enum_body = text[text.index("class CanonicalCardID") : text.index("    @classmethod", text.index("class CanonicalCardID"))]
    # Existing members keep their string value: serialized states depend on it.
    existing = dict(re.findall(r'^    ([A-Z0-9_]+) = "([^"]+)"$', enum_body, flags=re.M))
    members: List[Tuple[str, str, str]] = []
    for key in sorted(cards):
        name = key.upper()
        members.append((name, existing.get(name, camel(cards[key]["display"])), key))
    missing = set(existing) - {m[0] for m in members} - {"UNKNOWN", "EMPTY"}
    if missing:
        raise SystemExit(f"existing CanonicalCardID members absent from the card source: {sorted(missing)}")
    block = BEGIN + "".join(f'    {n} = "{v}"\n' for n, v, _ in members) + END
    i, j = text.index(BEGIN), text.index(END) + len(END)
    prim.write_text(text[:i] + block + text[j:], encoding="utf-8", newline="\n")

    kind_map = {"troop": "TROOP", "building": "BUILDING", "spell": "SPELL"}
    engine = engine_cards()
    rows = []
    for name, value, key in members:
        c = cards[key]
        norm = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())  # noqa: E731
        e = next((engine[k] for k in (norm(value), norm(c["display"]), norm(key)) if k in engine), None)
        t = engine_tags(e)
        # the engine range wins: fandom quotes the Mortar's 3.5-tile MINIMUM range as its range
        rng = e["range_milli"] / 1000.0 if e is not None and e.get("range_milli") else c.get("range_tiles")
        rows.append(
            f"    CanonicalCardID.{name}: CardInfo({c.get('elixir')!r}, EntityKind.{kind_map[c['kind']]}, "
            f"{c.get('hitpoints')!r}, {c.get('count', 1)!r}, {c['_src']['revid']!r}, "
            f"{c.get('speed_tiles')!r}, {rng!r}, {c.get('dps')!r}, "
            f"{c.get('movement') == 'air'!r}, {'air' in c.get('attacks', [])!r}, {t}),\n"
        )
    (REPO / "aegiscr/contracts/card_catalog.py").write_text(
        '"""Card catalog generated by scripts/gen_card_catalog.py; do not edit by hand.\n\n'
        f"Source: {raw['meta']['source']}, generated {raw['meta']['generated']} (via ClashAI cards_stats.json).\n"
        "Elixir None = variable cost (Mirror). Hitpoints are level-11 values; None for spells without HP.\n"
        '"""\n\nfrom __future__ import annotations\n\nfrom dataclasses import dataclass\nfrom typing import Dict, Optional\n\n'
        "from aegiscr.contracts.primitives import CanonicalCardID, EntityKind\n\n\n"
        "@dataclass(slots=True, frozen=True)\nclass CardInfo:\n    elixir: Optional[int]\n    kind: EntityKind\n"
        "    hitpoints_lvl11: Optional[int]\n    count: int\n    source_revid: int\n"
        "    speed_tiles_s: Optional[float] = None  # tiles per second\n    range_tiles: Optional[float] = None\n"
        "    dps_lvl11: Optional[float] = None\n    flying: bool = False\n    hits_air: bool = False\n"
        "    # Tactical tags from the RoyaleSim card data (decoded client csv_logic, via RoyaleGym, MIT); engine_tags is False\n"
        "    # when the card is not in it and the tags are defaults.\n"
        "    targets_buildings: bool = False\n    hits_ground: bool = True\n    area_radius_tiles: float = 0.0\n"
        "    spawns: bool = False\n    spell_tower_damage_lvl11: Optional[int] = None\n    engine_tags: bool = False\n"
        "    deploys_anywhere: bool = False  # puts troops down on the enemy side (tunnel, barrel, graveyard)\n\n\n"
        "CARD_CATALOG: Dict[CanonicalCardID, CardInfo] = {\n" + "".join(rows) + "}\n",
        encoding="utf-8",
        newline="\n",
    )

    by_key = {key: name for name, _, key in members}
    groups: Dict[str, Dict[str, str]] = {c: {} for c in ("unit", "spawned", "tower", "projectile", "non_unit", "unmapped")}
    for label in names:
        cat, key = resolve(label, cards)
        groups[cat][label] = by_key[key] if key else ""

    def fmt_map(d: Dict[str, str]) -> str:
        return "".join(f'    "{k}": CanonicalCardID.{v},\n' for k, v in sorted(d.items()))

    def fmt_set(d: Dict[str, str]) -> str:
        return "".join(f'    "{k}",\n' for k in sorted(d))

    (REPO / "aegiscr/vision/yolo_labels.py").write_text(
        '"""YOLO11s-CR class routing generated by scripts/gen_card_catalog.py; do not edit by hand.\n\n'
        f"Covers all {len(names)} classes of yolo11s_cr.names.json. Unmapped classes have no card in the catalog\n"
        'and resolve to CanonicalCardID.UNKNOWN on purpose.\n"""\n\n'
        "from __future__ import annotations\n\nfrom typing import Dict, FrozenSet\n\n"
        "from aegiscr.contracts.primitives import CanonicalCardID\n\n"
        "YOLO_LABEL_TO_CANONICAL: Dict[str, CanonicalCardID] = {\n" + fmt_map(groups["unit"]) + "}\n\n"
        "# Units spawned by another card (resolve to the parent card, never a new play).\n"
        "SPAWNED_LABEL_TO_PARENT: Dict[str, CanonicalCardID] = {\n" + fmt_map(groups["spawned"]) + "}\n\n"
        "TOWER_LABELS: FrozenSet[str] = frozenset({\n" + fmt_set(groups["tower"]) + "})\n\n"
        "PROJECTILE_LABELS: FrozenSet[str] = frozenset({\n" + fmt_set(groups["projectile"]) + "})\n\n"
        "NON_UNIT_LABELS: FrozenSet[str] = frozenset({\n" + fmt_set(groups["non_unit"]) + "})\n\n"
        "UNMAPPED_LABELS: FrozenSet[str] = frozenset({\n" + fmt_set(groups["unmapped"]) + "})\n",
        encoding="utf-8",
        newline="\n",
    )
    print({k: len(v) for k, v in groups.items()}, "unmapped:", sorted(groups["unmapped"]))


if __name__ == "__main__":
    main()
