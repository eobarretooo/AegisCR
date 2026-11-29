"""Stage 1: behavioural cloning of IL_Replay human decisions into EntityAttentionPolicy.

What RoyaleBot taught (runs/, memory): a joint 2305-way head drowns plays under the wait row, and reweighting the wait
row (0.25) made the clone spam. Here the loss has the decoder's own factorisation: act-vs-wait over every row
(wait rows already carry their subsampling weight), and slot + tile cross-entropy only over play rows, both on the
masked logits the policy emits, so the wait class can never swallow card / tile learning.
Rows are weighted 1 / sqrt(rows of that deck) so a popular deck does not own the policy, and mirrored left-right with
p = 0.5. Validation holds out whole matches.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional

import numpy as np

from aegiscr.decision.features import INPUT_NAMES, PATCH_X, PATCH_Y
from aegiscr.decision.legal_mask import N_SLOTS, TILES_PER_SLOT, TILES_X, TILES_Y
from aegiscr.state.assembler import ENTITY_FEATURES, GLOBAL_FEATURES
from aegiscr.training.il_dataset import tile_mask

_SWAP_GLOBAL = [(GLOBAL_FEATURES.index("ally_left_hp"), GLOBAL_FEATURES.index("ally_right_hp")),
                (GLOBAL_FEATURES.index("enemy_left_hp"), GLOBAL_FEATURES.index("enemy_right_hp"))]
_EX, _EVX = ENTITY_FEATURES.index("x"), ENTITY_FEATURES.index("vx")
_CELL_MIRROR = (np.arange(TILES_Y)[:, None] * TILES_X + (TILES_X - 1 - np.arange(TILES_X))[None, :]).reshape(-1)
_PATCH_MIRROR = (np.arange(PATCH_Y)[:, None] * PATCH_X + (PATCH_X - 1 - np.arange(PATCH_X))[None, :]).reshape(-1)


@dataclass
class BCConfig:
    epochs: int = 4
    batch_size: int = 256
    lr: float = 3e-4
    weight_decay: float = 0.01
    mirror_p: float = 0.5
    val_fraction: float = 0.1
    seed: int = 0
    threads: int = 4
    max_steps: Optional[int] = None  # cap for smoke runs
    device: str = "cpu"  # "cuda" on Colab


def mirror(batch: Dict[str, np.ndarray], tmask: np.ndarray, action: np.ndarray, which: np.ndarray) -> None:
    """Left-right mirror of the rows `which`, in place: positions, velocities, patches, tower / lane features, tiles."""
    if not which.any():
        return
    ent = batch["entities"][which]
    real = batch["entity_mask"][which]
    ent[..., _EX] = np.where(real, 1.0 - ent[..., _EX], 0.0)
    ent[..., _EVX] = -ent[..., _EVX]
    batch["entities"][which] = ent
    batch["patches"][which] = batch["patches"][which][:, _PATCH_MIRROR]
    g = batch["global_vec"][which]
    for a, b in _SWAP_GLOBAL:
        g[:, [a, b]] = g[:, [b, a]]
    g[:, [-2, -1]] = g[:, [-1, -2]]  # opponent lane preference left / right (last two profile features)
    batch["global_vec"][which] = g
    tmask[which] = tmask[which][..., _CELL_MIRROR]
    play = which & (action > 0)
    idx = action[play] - 1
    slot, cell = idx // TILES_PER_SLOT, idx % TILES_PER_SLOT
    action[play] = 1 + slot * TILES_PER_SLOT + _CELL_MIRROR[cell]


def deck_weights(decks: np.ndarray) -> np.ndarray:
    _, inv, counts = np.unique(decks, return_inverse=True, return_counts=True)
    w = 1.0 / np.sqrt(counts[inv])
    return (w / w.mean()).astype(np.float32)


def split(groups: np.ndarray, fraction: float, seed: int) -> tuple:
    g = np.unique(groups)
    rng = np.random.default_rng(seed)
    val = set(rng.choice(g, size=max(1, int(len(g) * fraction)), replace=False).tolist())
    is_val = np.isin(groups, list(val))
    return np.flatnonzero(~is_val), np.flatnonzero(is_val)


def make_batch(data, idx, rng: Optional[np.random.Generator] = None, mirror_p: float = 0.0):
    batch = {k: data[k][idx].astype(np.float32) if data[k].dtype == np.float16 else data[k][idx].copy() for k in INPUT_NAMES}
    tm = tile_mask(data, idx)
    action = data["action"][idx].astype(np.int64).copy()
    if rng is not None and mirror_p > 0:
        mirror(batch, tm, action, rng.random(len(idx)) < mirror_p)
    batch["tile_mask"], batch["slot_mask"] = tm, tm.any(-1)
    return batch, action


def losses(out, action, weight):
    """Factored BC loss (act over all rows, slot + tile over play rows) and its parts."""
    import torch
    import torch.nn.functional as F

    play = action > 0
    lp_act = F.log_softmax(out["act_logits"], -1)
    act_nll = -(lp_act[:, 1] * play + lp_act[:, 0] * (~play))
    loss_act = (act_nll * weight).sum() / weight.sum()
    if play.any():
        idx = action[play] - 1
        slot, cell = idx // TILES_PER_SLOT, idx % TILES_PER_SLOT
        w = weight[play]
        slot_nll = -F.log_softmax(out["slot_logits"][play], -1).gather(1, slot[:, None]).squeeze(1)
        tiles = out["tile_logits"][play].gather(1, slot[:, None, None].expand(-1, 1, TILES_PER_SLOT)).squeeze(1)
        tile_nll = -F.log_softmax(tiles, -1).gather(1, cell[:, None]).squeeze(1)
        loss_card = (slot_nll * w).sum() / w.sum()
        loss_tile = (tile_nll * w).sum() / w.sum()
    else:
        loss_card = loss_tile = torch.zeros((), device=out["act_logits"].device)
    return loss_act + loss_card + loss_tile, {"act": loss_act.item(), "card": loss_card.item(), "tile": loss_tile.item()}


def frequency_baseline(data, train_idx):
    """Most-played card frequency and most-played tile per card, from the training rows."""
    play = train_idx[data["action"][train_idx] > 0]
    a = data["action"][play] - 1
    slot, cell = a // TILES_PER_SLOT, a % TILES_PER_SLOT
    card = data["hand_cards"][play, slot]
    card_freq = np.bincount(card, minlength=int(data["hand_cards"].max()) + 1).astype(np.float64)
    tile_of = {int(c): np.bincount(cell[card == c], minlength=TILES_PER_SLOT) for c in np.unique(card)}
    return card_freq, tile_of


def evaluate(model, data, idx, baseline=None, batch_size: int = 512, device: str = "cpu") -> Dict[str, float]:
    """card_top1 / tile exact / tile_1t (Chebyshev <= 1 on the true card) on play rows; act accuracy on all rows."""
    import torch

    from aegiscr.decision.policy_net import to_tensors

    model.eval()
    gate_p, gate_y = [], []
    hits = {"card": 0.0, "tile": 0.0, "tile_1t": 0.0, "act": 0.0, "n_play": 0, "n": 0,
            "base_card": 0.0, "base_tile_1t": 0.0}
    with torch.no_grad():
        for s in range(0, len(idx), batch_size):
            b_idx = idx[s:s + batch_size]
            batch, action = make_batch(data, b_idx)
            out = {k: v.float().cpu() for k, v in model(**{k: v.to(device) for k, v in to_tensors(batch).items()}).items()}
            play = action > 0
            p_play = torch.softmax(out["act_logits"], -1)[:, 1].numpy()
            hits["act"] += float(((p_play >= 0.5) == play).sum())
            gate_p.append(p_play)
            gate_y.append(play)
            hits["n"] += len(b_idx)
            if not play.any():
                continue
            a = action[play] - 1
            slot, cell = a // TILES_PER_SLOT, a % TILES_PER_SLOT
            cards = batch["hand_cards"][play]
            pred_slot = out["slot_logits"][play].argmax(-1).numpy()
            hits["card"] += float((cards[np.arange(len(slot)), pred_slot] == cards[np.arange(len(slot)), slot]).sum())
            tiles = out["tile_logits"][play].numpy()[np.arange(len(slot)), slot]
            pred_cell = tiles.argmax(-1)
            dx = np.abs(pred_cell % TILES_X - cell % TILES_X)
            dy = np.abs(pred_cell // TILES_X - cell // TILES_X)
            hits["tile"] += float((pred_cell == cell).sum())
            hits["tile_1t"] += float((np.maximum(dx, dy) <= 1).sum())
            hits["n_play"] += int(play.sum())
            if baseline is not None:
                card_freq, tile_of = baseline
                legal_slot = batch["slot_mask"][play]
                score = np.where(legal_slot, card_freq[np.minimum(cards, len(card_freq) - 1)], -1.0)
                b_slot = score.argmax(-1)
                hits["base_card"] += float((cards[np.arange(len(slot)), b_slot] == cards[np.arange(len(slot)), slot]).sum())
                for i in range(len(slot)):
                    freq = tile_of.get(int(cards[i, slot[i]]))
                    legal = batch["tile_mask"][play][i, slot[i]]
                    bc = int(np.argmax(np.where(legal, freq, -1))) if freq is not None else int(np.argmax(legal))
                    hits["base_tile_1t"] += float(max(abs(bc % TILES_X - cell[i] % TILES_X), abs(bc // TILES_X - cell[i] // TILES_X)) <= 1)
    n, np_ = max(hits["n"], 1), max(hits["n_play"], 1)
    return {"act_acc": hits["act"] / n, "card_top1": hits["card"] / np_, "tile_exact": hits["tile"] / np_,
            "tile_1t": hits["tile_1t"] / np_, "baseline_card_top1": hits["base_card"] / np_,
            "baseline_tile_1t": hits["base_tile_1t"] / np_, "play_rows": hits["n_play"], "rows": hits["n"],
            "act_auc": auc(np.concatenate(gate_p), np.concatenate(gate_y)) if gate_p else float("nan")}


def auc(p: np.ndarray, y: np.ndarray) -> float:
    """Gate ROC AUC (rank form): act_acc is useless here, humans play on ~4 % of decisions so 'always wait' scores 0.87."""
    y = y.astype(bool)
    if y.all() or not y.any():
        return float("nan")
    ranks = np.empty(len(p))
    ranks[np.argsort(p, kind="mergesort")] = np.arange(1, len(p) + 1)
    return float((ranks[y].sum() - y.sum() * (y.sum() + 1) / 2) / (y.sum() * (~y).sum()))


def train_streaming(data_dir: str, out_dir: str, cfg: BCConfig = BCConfig(), block_shards: int = 20, model=None, log=print):
    """BC over more data than fits in RAM: shards are split by file into validation (cfg.val_fraction of them, so by
    match: a shard holds whole matches) and training; each epoch streams the training shards in shuffled blocks of
    `block_shards`. Same loss, weights, mirroring and metrics as train(); the frequency baseline is fitted on the first
    training block only (a baseline, so an estimate is enough)."""
    import torch

    from aegiscr.decision.policy_net import EntityAttentionPolicy, to_tensors
    from aegiscr.training.il_dataset import deck_index, load_files, shard_files

    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    parts = shard_files(data_dir)
    names = deck_index(parts)
    perm = rng.permutation(len(parts))
    if len(parts) < 2:
        raise ValueError(f"streaming needs at least 2 shards (one for validation), found {len(parts)} in {data_dir}")
    n_val = min(max(1, int(len(parts) * cfg.val_fraction)), len(parts) - 1)
    val_parts, train_parts = [parts[i] for i in perm[:n_val]], [parts[i] for i in perm[n_val:]]
    counts = np.zeros(len(names))
    rows = 0
    for p in train_parts:
        with np.load(p) as z:
            codes = np.array([names[str(s)] for s in z["deck"]])
        np.add.at(counts, codes, 1)
        rows += len(codes)
    deck_w = 1.0 / np.sqrt(np.maximum(counts, 1))  # deck_weights() over the whole training set
    deck_w /= (deck_w[np.flatnonzero(counts)] * counts[counts > 0]).sum() / rows
    val = load_files(val_parts, names)
    val_idx = np.arange(len(val["action"]))
    model = (model or EntityAttentionPolicy()).to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    total = math.ceil(rows / cfg.batch_size) * cfg.epochs
    total = total if cfg.max_steps is None else min(cfg.max_steps, total)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=max(total, 1), pct_start=0.05)
    baseline, history, step, t0 = None, [], 0, time.perf_counter()
    log(f"{len(train_parts)} training shards ({rows} rows), {len(val_parts)} validation shards ({len(val_idx)} rows)")
    for epoch in range(cfg.epochs):
        model.train()
        order = rng.permutation(len(train_parts))
        for b in range(0, len(order), block_shards):
            data = load_files([train_parts[i] for i in order[b:b + block_shards]], names)
            if baseline is None:
                baseline = frequency_baseline(data, np.arange(len(data["action"])))
            w_all = data["weight"].astype(np.float32) * deck_w[data["deck"]].astype(np.float32)
            idx = rng.permutation(len(data["action"]))
            for s in range(0, len(idx), cfg.batch_size):
                if step >= total:
                    break
                b_idx = idx[s:s + cfg.batch_size]
                batch, action = make_batch(data, b_idx, rng, cfg.mirror_p)
                outp = model(**{k: v.to(cfg.device) for k, v in to_tensors(batch).items()})
                loss, parts_ = losses(outp, torch.as_tensor(action, device=cfg.device), torch.as_tensor(w_all[b_idx], device=cfg.device))
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                sched.step()
                step += 1
                if step % 50 == 0:
                    log(f"epoch {epoch} step {step}/{total} loss {float(loss):.3f} {parts_} {time.perf_counter() - t0:.0f}s")
            del data
        metrics = evaluate(model, val, val_idx, baseline, device=cfg.device)
        history.append({"epoch": epoch, "step": step, **metrics})
        log(f"epoch {epoch} val {json.dumps(metrics)}")
        torch.save(model.state_dict(), out / "bc_policy.pt")
        if step >= total:
            break
    (out / "bc_report.json").write_text(json.dumps({"config": asdict(cfg), "train_rows": rows, "val_rows": len(val_idx),
                                                    "streaming": True, "history": history}, indent=1), encoding="utf-8")
    return model, history


def train(data, out_dir: str, cfg: BCConfig = BCConfig(), model=None, log=print):
    import torch

    from aegiscr.decision.policy_net import EntityAttentionPolicy, to_tensors

    torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)
    train_idx, val_idx = split(data["group"], cfg.val_fraction, cfg.seed)
    w_all = data["weight"].astype(np.float32) * deck_weights(data["deck"])
    model = (model or EntityAttentionPolicy()).to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(train_idx) / cfg.batch_size)
    total = steps_per_epoch * cfg.epochs if cfg.max_steps is None else min(cfg.max_steps, steps_per_epoch * cfg.epochs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=max(total, 1), pct_start=0.05)
    baseline = frequency_baseline(data, train_idx)
    history, step, t0 = [], 0, time.perf_counter()
    for epoch in range(cfg.epochs):
        model.train()
        order = rng.permutation(train_idx)
        for s in range(0, len(order), cfg.batch_size):
            if step >= total:
                break
            b_idx = order[s:s + cfg.batch_size]
            batch, action = make_batch(data, b_idx, rng, cfg.mirror_p)
            outp = model(**{k: v.to(cfg.device) for k, v in to_tensors(batch).items()})
            loss, parts = losses(outp, torch.as_tensor(action, device=cfg.device), torch.as_tensor(w_all[b_idx], device=cfg.device))
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step += 1
            if step % 50 == 0:
                log(f"epoch {epoch} step {step}/{total} loss {float(loss):.3f} {parts} {time.perf_counter() - t0:.0f}s")
        metrics = evaluate(model, data, val_idx, baseline, device=cfg.device)
        history.append({"epoch": epoch, "step": step, **metrics})
        log(f"epoch {epoch} val {json.dumps(metrics)}")
        torch.save(model.state_dict(), out / "bc_policy.pt")
        if step >= total:
            break
    (out / "bc_report.json").write_text(json.dumps({"config": asdict(cfg), "train_rows": len(train_idx), "val_rows": len(val_idx),
                                                    "history": history}, indent=1), encoding="utf-8")
    return model, history
