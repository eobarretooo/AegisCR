"""IL_Replay human matches replayed in RoyaleSim and stored as AegisCR policy rows (behavioural-cloning data).

RoyaleBot clones through royaleimitate's shards, whose rows are RoyaleGym's own observation tensor; this builder keeps
royaleimitate's match plan (decks, a deal order that explains every play, the plays) but records what AegisCR's policy
actually reads: each seat's canonical MatchState (SimObserver) turned into a PolicyInput, the exact legal mask, and the
human action in the shared 2305-action layout, for BOTH seats.
Wait rows are subsampled (kept with probability ``wait_keep``, weight 1 / wait_keep) so the estimator stays unbiased
while the data stays small; every play row is kept. IL_Replay declares no licence: rows stay local, never in Git.
"""

from __future__ import annotations

import glob
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional

import numpy as np

from aegiscr.decision.features import INPUT_NAMES, build_policy_input
from aegiscr.decision.legal_mask import N_SLOTS, TILES_PER_SLOT, LegalPlacementMask, encode
from aegiscr.decision.strategic_context import StrategicModeContext

DEFAULT_DATA_DIR = os.path.expanduser(
    "~/.cache/huggingface/hub/datasets--VanguardX101--IL_Replay/snapshots/059d43a02138a34b1b3009cc2acc7630fb99a638")
UNITS_PER_TILE = 1000  # IL_Replay native world units


@dataclass
class BuildStats:
    matches: int = 0
    rows: int = 0
    plays: int = 0
    skipped: Dict[str, int] = None


def payloads(data_dir: str = DEFAULT_DATA_DIR) -> Iterator[dict]:
    import pyarrow.parquet as pq

    parts = sorted(glob.glob(str(Path(data_dir) / "replays" / "*.parquet")))
    if not parts:
        raise FileNotFoundError(f"no replays/*.parquet under {data_dir}")
    for part in parts:
        for batch in pq.ParquetFile(part).iter_batches(columns=["payload_json"], batch_size=256):
            for text in batch.column(0).to_pylist():
                yield json.loads(text)


def _replay(plan, payload: dict, seed: int, decision_ms: int, wait_keep: float, rng: np.random.Generator) -> tuple:
    """(rows, None) for a full match, (rows so far, reason) when the simulator refuses a play: the match is cut there
    instead of thrown away (royaleimitate skips it whole), because everything before the refusal is a valid demo."""
    from royalegym import make_env
    from royalegym.protocol import MatchSetup, ShuffleMode

    from aegiscr.decision.proposals import nearest_legal
    from aegiscr.sim.observation import observers

    env = make_env(deck=[list(d) for d in plan.decks], decision_ms=decision_ms)
    names = {c.name: c.card_id for c in env.engine.cards()}
    env.reset(seed=seed, options={"setup": MatchSetup(decks=[[names[n] for n in d] for d in plan.decks], shuffle=int(ShuffleMode.NONE))})
    seats, ctx = observers(env), StrategicModeContext()
    queues = [list(plan.plays[0]), list(plan.plays[1])]
    won = {0: payload["battle"]["result"] == "victory", 1: payload["battle"]["result"] == "defeat"}
    rows: List[dict] = []
    while env.agents:
        st = env.engine.state()
        actions = {}
        for seat, agent in enumerate(("blue", "red")):
            state = seats[seat].observe()
            flat = LegalPlacementMask.from_env(env, agent)
            action = 0
            if queues[seat] and queues[seat][0].tick <= st.tick:
                play = queues[seat].pop(0)
                hand = [c for c in st.players[seat].hand]
                if names[play.card] not in hand:
                    return rows, "card not in hand"
                slot = hand.index(names[play.card])
                tx, ty = min(play.x // UNITS_PER_TILE, 17), min(play.y // UNITS_PER_TILE, 31)
                if seat == 1:
                    tx, ty = 17 - tx, 31 - ty  # Red's own frame
                action = encode(slot, tx, ty)
                if not flat[action]:
                    # a tap just past the territory edge: the game moves it to the nearest legal tile, so does the label
                    near = nearest_legal(flat[1 + slot * TILES_PER_SLOT: 1 + (slot + 1) * TILES_PER_SLOT], tx + 0.5, ty + 0.5, max_dist=2.0)
                    if near is None:
                        return rows, "play refused by the engine"
                    action = encode(slot, *near)
            actions[agent] = action
            if action == 0 and rng.random() >= wait_keep:
                continue
            x = build_policy_input(state, ctx.evaluate(state))
            row = {k: getattr(x, k) for k in INPUT_NAMES}
            row.update(tile_mask=np.packbits(flat[1:]), action=action, weight=1.0 if action else 1.0 / wait_keep,
                       seat=seat, won=won[seat], elixir=state.ally_elixir - state.reserved_elixir,
                       cost=float(state.hand[(action - 1) // TILES_PER_SLOT].elixir_cost) if action else 0.0,
                       deck=",".join(sorted(plan.decks[seat])))
            rows.append(row)
        env.step(actions)
    return rows, None


def build(out_dir: str, matches: int, data_dir: str = DEFAULT_DATA_DIR, decision_ms: int = 500, wait_keep: float = 0.25,
          seed: int = 0, shard_matches: int = 50, start: int = 0, workers: int = 1, worker: int = 0) -> BuildStats:
    """Writes shards of ``shard_matches`` matches as compressed npz plus a manifest.json. With workers > 1, this run
    takes only replays whose index % workers == worker, so parallel runs never replay the same match; shards already
    on disk are kept and their matches skipped, so an interrupted run resumes."""
    from royalegym import make_env
    from royaleimitate.replays import match_plan

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    catalogue = frozenset(c.name for c in make_env(deck=["Knight"] * 8).engine.cards())
    rng = np.random.default_rng(seed)
    stats, pending, shard = BuildStats(skipped={}), [], 0
    suffix = f"-w{worker}" if workers > 1 else ""  # parallel workers sharing a folder never write the same file
    done = set()
    for p in sorted(out.glob("shard-*.npz")):  # resume: keep finished shards; any worker's matches are skipped,
        with np.load(p) as z:                   # only this worker's count towards its total and shard numbering
            g = np.unique(z["group"])
        done.update(int(x) for x in g)
        if p.stem.endswith(suffix) if suffix else "-w" not in p.stem:
            stats.matches += len(g)
            shard += 1
    for index, payload in enumerate(payloads(data_dir)):
        if index < start or index % workers != worker or index in done:
            continue
        if stats.matches >= matches:
            break
        plan = match_plan(payload, catalogue)
        if isinstance(plan, str):
            stats.skipped[plan] = stats.skipped.get(plan, 0) + 1
            continue
        rows, cut = _replay(plan, payload, seed + index, decision_ms, wait_keep, rng)
        if cut is not None:
            stats.skipped["cut: " + cut] = stats.skipped.get("cut: " + cut, 0) + 1
        if not rows:
            continue
        for r in rows:
            r["group"] = index
        pending += rows
        stats.matches += 1
        stats.rows += len(rows)
        stats.plays += sum(1 for r in rows if r["action"])
        if stats.matches % shard_matches == 0:
            _write(out / f"shard-{shard:05d}{suffix}.npz", pending)
            pending, shard = [], shard + 1
            print(f"{out.name}: {stats.matches}/{matches} matches, {stats.rows} rows this run", flush=True)
    if pending:
        _write(out / f"shard-{shard:05d}{suffix}.npz", pending)
    (out / f"manifest{suffix}.json").write_text(json.dumps({
        "source": "VanguardX101/IL_Replay (no licence declared; local use only)", "data_dir": data_dir,
        "decision_ms": decision_ms, "wait_keep": wait_keep, "seed": seed, "start": start,
        "matches": stats.matches, "rows": stats.rows, "plays": stats.plays, "skipped": stats.skipped,
    }, indent=1), encoding="utf-8")
    return stats


def _write(path: Path, rows: List[dict]) -> None:
    arrays = {}
    for k in INPUT_NAMES + ("tile_mask", "action", "weight", "seat", "won", "elixir", "cost", "group"):
        a = np.stack([np.asarray(r[k]) for r in rows])
        arrays[k] = a.astype(np.float16) if a.dtype == np.float32 or a.dtype == np.float64 else a
    arrays["deck"] = np.array([r["deck"] for r in rows])
    np.savez_compressed(path, **arrays)


def load(dir_: str, limit: Optional[int] = None) -> Dict[str, np.ndarray]:
    """Every shard under dir_ (subfolders too, so several build runs load as one dataset), compacted for RAM:
    the deck becomes an int32 code into data["deck_names"] (stored per row as ~3 KB of text it was 60 % of the
    memory) and card / form indices become int16. Measured on 2,000 matches: 4.75 GB before."""
    parts = shard_files(dir_)[:limit]
    return load_files(parts)


def shard_files(dir_: str) -> list:
    parts = sorted(Path(dir_).glob("**/shard-*.npz"))
    if not parts:
        raise FileNotFoundError(f"no shards in {dir_}")
    return parts


def deck_index(parts) -> Dict[str, int]:
    """One deck -> code table over every shard (reads only the deck column)."""
    names: Dict[str, int] = {}
    for p in parts:
        with np.load(p) as z:
            for s in z["deck"]:
                names.setdefault(str(s), len(names))
    return names


def load_files(parts, deck_names: Optional[Dict[str, int]] = None) -> Dict[str, np.ndarray]:
    """These shards as one dataset; pass a shared deck_names table so codes agree across separately loaded blocks."""
    cols: Dict[str, list] = {}
    deck_names = {} if deck_names is None else deck_names
    for p in parts:
        with np.load(p) as z:
            for k in z.files:
                a = z[k]
                if k == "deck":
                    a = np.array([deck_names.setdefault(str(s), len(deck_names)) for s in a], np.int32)
                elif k in ("entity_cards", "hand_cards", "hand_forms", "memory_cards"):
                    if a.size and a.max() >= np.iinfo(np.int16).max:
                        raise ValueError(f"{k} index too large for int16")
                    a = a.astype(np.int16)
                cols.setdefault(k, []).append(a)
    data = {k: np.concatenate(v) for k, v in cols.items()}
    data["deck_names"] = np.array(list(deck_names))
    return data


def tile_mask(data: Dict[str, np.ndarray], idx: np.ndarray) -> np.ndarray:
    """(n, 4, 576) bool legal tiles of the rows idx."""
    return np.unpackbits(data["tile_mask"][idx], axis=1, count=N_SLOTS * TILES_PER_SLOT).reshape(len(idx), N_SLOTS, TILES_PER_SLOT).astype(bool)
