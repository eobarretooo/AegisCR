"""Redaelm47's 2.6 brain (bot.onnx, MIT) driven by AegisCR's perception, on MuMu.

Redaelm47/clash-royale-reinforcement-learning trained a 4.56M-parameter policy with behavioural cloning on ~252k
IL_Replay games, fine-tuned on Hog 2.6 players, then PPO, in the crforge simulator. Its PC kit rebuilds the crforge
observation field by field in pure Python (bridge/pc/state.py: hand and cycle, elixir, enemy plays and elixir,
towers, units) from what its screen reader returns. This adapter feeds that same reader format from AegisCR's
pipeline instead: hand and next card from the HUD, the elixir bar, the clock, the YOLO detections (same KataCR
class names) and the tower HP, so the kit's Game, Encoder, Tracker and Bot run unchanged.

Not used: the kit's crforge digital twin (tile lookahead, unseen-unit fill). Deck: Hog 2.6 only.
The kit lives outside this repository (Referencias/Redaelm47/bridge/pc, with model/bot.onnx from its release).
"""

from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

DEFAULT_KIT = Path(__file__).resolve().parents[2] / "Referencias" / "Redaelm47" / "bridge" / "pc"
TOWER_SLOTS = {  # our (team, slot) -> the kit's TOWERS index: own king, own right, own left, enemy king, right, left
    ("ALLY", "KING"): 0, ("ALLY", "RIGHT_PRINCESS"): 1, ("ALLY", "LEFT_PRINCESS"): 2,
    ("ENEMY", "KING"): 3, ("ENEMY", "RIGHT_PRINCESS"): 4, ("ENEMY", "LEFT_PRINCESS"): 5,
}


@dataclass
class RedaelmDecision:
    slot: Optional[int]
    tx: Optional[int]
    ty: Optional[int]
    card: Optional[str]
    p_wait: float
    win: float
    reason: str


class RedaelmAgent:
    def __init__(self, kit: Path = DEFAULT_KIT, temperature: float = 0.5, seed: int = 0) -> None:
        kit = Path(kit)
        if not (kit / "model" / "bot.onnx").exists():
            raise FileNotFoundError(f"{kit / 'model' / 'bot.onnx'} missing: copy the release's bot.onnx there")
        sys.path.insert(0, str(kit))
        import json

        from bot_pc import Bot  # noqa: E402  the kit's own decision rule (inner temperature, masks)
        import state as kit_state
        import vision as kit_vision

        self.kit_state, self.v = kit_state, kit_vision
        self.bot = Bot(temperature=temperature, seed=seed)
        import onnxruntime as ort

        opts = ort.SessionOptions()  # the kit's session takes every core by default; 2 threads are plenty at 4 decisions/s
        opts.intra_op_num_threads = 2
        self.bot.sess = ort.InferenceSession(str(kit / "model" / "bot.onnx"), sess_options=opts,
                                             providers=["CPUExecutionProvider"])
        self.card_names = json.loads((kit / "model" / "il_card_names.json").read_text())
        self.game = None
        self.tracker = None

    def new_match(self, now: float) -> None:
        self.game = self.kit_state.Game(now)
        self.tracker = self.v.Tracker()

    def _units(self, detections, now):
        v, units, boxes = self.v, [], []
        for d in detections:
            name, side = d.raw_label, 0 if d.team.name == "ALLY" else 1
            x, y = d.arena_position.x, d.arena_position.y
            if name in v.TOWERS:
                boxes.append((side, x, y))
                continue
            if name in v.BARS or name in v.SKIP:
                continue
            row = v.to_row(name, side, d.confidence, self.bot.enc.ids, self.card_names)
            if row is None:
                continue
            units.append({"name": name, "row": row, "side": side, "x": round(x, 2), "y": round(y, 2),
                          "conf": round(d.confidence, 2), "kind": 3 if name in v.PROJECTILES else (4 if name in v.SPELLS else 1),
                          "air": name in v.AIR, "building": name in v.BUILDINGS, "box": [round(c) for c in d.bbox_pixel]})
        kept = []
        for u in self.tracker.update(units, now):  # the kit's tracker: ids, smoothing and class / side vote
            row = v.to_row(u["name"], u["side"], max(u["conf"], 0.8 if u["seen"] >= 3 else u["conf"]),
                           self.bot.enc.ids, self.card_names)
            if row is not None:
                u.update(row=row)
                kept.append(u)
        return kept, boxes

    def _read(self, state, detections, now) -> dict:
        """The kit's Reader.read() dict, from AegisCR's MatchState and YOLO detections."""
        deck = {d[0] for d in self.kit_state.DECK}
        name = lambda c: c.value if c.value in deck else None  # noqa: E731  canonical ids are the kit's names
        hand = [(name(h.card_id), 1.0 if name(h.card_id) else 0.0) for h in state.hand[:4]]
        nxt = (name(state.upcoming_card.card_id), 1.0) if state.upcoming_card and name(state.upcoming_card.card_id) else (None, 0.0)
        units, boxes = self._units(detections, now)
        bars = []
        for t in state.towers:  # tower HP from AegisCR's HUD reader, as the kit's bar fill
            k = TOWER_SLOTS.get((t.team.name, t.slot.name))
            if k is None or t.is_destroyed or t.hp <= 0:
                continue
            _, side, x, y, _ = self.kit_state.TOWERS[k]
            boxes.append((side, x, y))
            bars.append((side, "king-tower-bar" if t.slot.name == "KING" else "tower-bar", x, y, float(t.hp_ratio)))
        return {"hand": hand, "next": nxt, "elixir": int(state.ally_elixir) if state.hud_valid else None,
                "empty": [h.card_id.name == "EMPTY" for h in state.hand[:4]],
                "timer": int(round(state.time_remaining_s)) if state.hud_valid else None,
                "panel": True, "units": units, "tower_boxes": boxes, "tower_bars": bars, "clocks": []}

    def decide(self, state, detections, now: float) -> RedaelmDecision:
        if self.game is None:
            self.new_match(now)
        self.game.update(self._read(state, detections, now), now)
        mask = self.game.mask(self.bot.enc.actions, now)
        obs = self.game.observation(self.bot.enc, now)
        _, play, info = self.bot.decide(obs, mask)
        if not play:
            return RedaelmDecision(None, None, None, None, info["wait"], info["win"], "waits")
        slot, col, row = play
        cards, _ = self.game.hand.view(now)
        return RedaelmDecision(slot, col, row, cards[slot], info["wait"], info["win"], "redaelm47 bot")

    def on_play(self, d: RedaelmDecision, now: float) -> None:
        self.game.on_play(d.slot, d.card, (d.tx, d.ty), now)
