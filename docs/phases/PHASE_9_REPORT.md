# AegisCR Phase 9 Report: Autonomous play in the live game

**Milestone:** Phase 9: the trained policy plays real Clash Royale matches on MuMu, alone, match after match
**Date:** 2026-11-29
**Evidence class:** LIVE (MuMu 720x1280, 1v1 against real players, authorised by the owner) unless marked SIMULATION.
**Brain:** BC v1 (Phase 7). PPO and BC v2 are still training; the live agent swaps to whichever beats BC v1.

## 1. What the references do, and what was done better

| Reference | How it plays live | AegisCR |
|---|---|---|
| Hasty-CR (`scripts/gamestate/live_play.py`) | memory reading for state; kept-open adb shell; measured tap lands 1.1-1.3 s after the decision and runs the board ahead by that much (47 % vs 32 % win) | pixels only; the same kept-open shell; the policy's simulator already has the deploy delay, so only the extra live delay (frame age + tap) is rolled forward with the Phase 4 kinematics |
| ClashRoyaleBuildABot (`emulator.py`, `screen_detector.py`, `bot.py`) | in-process PyAV decode; IN_GAME needs the clock read and the elixir bar; lobby / results buttons by 16x6 thumbnails; taps Battle / OK | the same decode (measured ~1 s -> near real time), the same IN_MATCH rule with a 1.5 s latch, the same thumbnail method with our own reference (its reference differed by 29.8 on this lobby, ours by 0) |
| RoyaleBot (`adb_io.py`) | two plain taps, never a swipe | same |
| KataCR | YOLO + ByteTrack, OpenCV window | YOLO + our tracker, coasting tuned on a live recording; a local web panel with the inspector's three panes |

## 2. What was built

- **Live legal mask** (`decision/legal_mask.from_state`): per-card territory read once from the engine itself, pockets behind a fallen enemy princess (measured from the engine: rows 17-20 of the lane), elixir after reserved plays, fail-closed on an unreadable HUD or an unknown card. On 2,199 simulator states over 3 decks it never offered a tile the engine refuses except 32 Tombstone tiles blocked by units (<= 0.2 tile per card the other way).
- **LiveAgent** (`live/agent.py`): samples the policy as in training (slot / tile at T 0.5, gate at T 1; an argmax with a 0.5 gate threshold would almost never play), rolls moving units ahead by the live delay, Phase 6 shield vetoes and resamples, never idles at a full bar.
- **Tapper** (`live/adb_input.py`): one kept-open `adb shell`, MuMu endpoint only (any other serial is refused).
- **Navigator** (`live/navigator.py`): taps Battle in the lobby and OK once a match end is settled (at most 6 times).
- **Ledger confirmation by hand**: a sent play is confirmed when its card leaves a readable hand (spells put no unit on the board).
- **`scripts/play_live.py`**: dry run by default, `--tap`, `--auto`, `--matches N`, STOP file, single-instance lock, line-buffered log, per-match results and confirmations, results screen saved locally.
- **Web panel** (`live/panel.py`, http://127.0.0.1:8765): the inspector's raw / annotated YOLO / tactical-map panes, decisions with reasons, opponent belief, telemetry; frames are pulled one at a time so the view never queues.
- **`scripts/record_live.py`** (passive recorder) and **`scripts/brain_ablation.py`** (SIMULATION brain comparison).

## 3. Results

### 3.1 Live session (3 matches, 1v1 against real players, BC v1, `--tap --auto --matches 3`)

| Match | Result read | Plays confirmed |
|---|---|---|
| 1 | loss 0-2 | 38 / 38 |
| 2 | loss 0-2 | 35 / 35 |
| 3 | loss 0-3 (results screen: 1-3) | 39 / 40 |

- Navigation: Battle and OK tapped by the agent between all matches, no human input.
- Plays confirmed: **112 / 113 (99 %)**. Tap -> confirmation median **0.18 s** (card leaving the hand). In the session before the hand confirmation, tap -> unit on the board median was 0.50-0.63 s.
- Results: win / loss right in all 3 (checked against the saved results screens). Our crown count is low when we took a tower but lost (match 3: 0 logged, 1 on screen).
- Strength: BC v1 lost all three. Expected for an imitation of average play from 2,000 matches; the pipeline (see, decide, tap, navigate) is what this phase delivers.

### 3.2 Latency and perception (LIVE)

| Measure | Before | After |
|---|---|---|
| Capture lag vs a synchronous screencap (median) | +1,046 ms (FFmpeg BMP pipe) | below the screencap's own ~0.6 s window (PyAV in-process) |
| Frames analysed per second in a match | ~12 | ~25-30 |
| Track gaps > 0.1 s in 25 s of a match (coasting 0.35 -> 0.8 s) | 22 (max 0.77 s) | 2 (max 0.30 s) |
| Frame-to-frame change in units the agent sees | 0.11 | 0.06 |
| Lobby read as a match | yes | no (clock required) |
| Decision time (P50) | | ~7 ms |

### 3.3 Brain ablation (SIMULATION, 48 paired games each vs BC v1 on held-out census decks)

| Candidate | Score | Wilson 95 % |
|---|---|---|
| Phase 6 composer alone | 0.375 | [0.252, 0.516] |
| BC + defence override on a real threat | 0.479 | [0.345, 0.617] |
| Composer scoring BC's plays (hybrid) | 0.365 | [0.243, 0.506] |

No rule layer improves on BC, so the live agent runs BC alone. (Commit 839884c's message quotes 0.354 [0.24, 0.49] for the hybrid; the figures above are the run's output.)

## 4. Findings

- **The decoder never plays greedily**: P(play) averages 4 %, so sampling is mandatory live.
- **The FFmpeg pipe hid a growing delay** upstream of the frame-age clock; only a comparison with a synchronous screencap showed it.
- **The tower memory carried the previous match's fallen king** into the next match (read as MATCH_OVER all match): dropped when both kings stand again.
- **A banner at match start hides the HUD**: a match end now needs 6 s without it, and is cancelled if the HUD returns.
- **The results screen reads both kings as rubble**: crowns come from the frame the match ended on.
- **The lobby's Battle button is a real 1v1**, not the training camp; playing real players was authorised by the owner. Ban risk stays with the account (Supercell's terms forbid bots).
- **External brains**: Redaelm47's `bot.onnx` (MIT, BC on all IL_Replay + PPO, 2.6 deck) needs the crforge Java engine to build its input; it cannot run on this stack as is. Its numbers support specialising BC on the 2.6 deck after the general BC.

## 5. Next

- Swap the brain when PPO or BC v2 beats BC v1 in the paired screen (Phase 8 promotion gate).
- Read crowns from the results screen (now saved) to fix our count in a lost match with a tower taken.
- Fine-tune BC on 2.6 games of IL_Replay (the owner's deck).
