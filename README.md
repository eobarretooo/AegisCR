<div align="center">

# 🛡️ AegisCR

**Pixel-only perception for an autonomous Clash Royale agent — passive screen capture, no access to game memory.**

![Python](https://img.shields.io/badge/python-3.11+-3776AB?logo=python&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-DirectML-005CED?logo=onnx&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-4.9+-5C3EE8?logo=opencv&logoColor=white)
![Windows](https://img.shields.io/badge/Windows-MuMu_Player_12-0078D6?logo=windows&logoColor=white)
![License](https://img.shields.io/badge/license-MIT-green)

[Documentation](docs/README.md) · [Remediation report](docs/remediation/PHASE_3_REMEDIATION_REPORT.md) · [Live validation](docs/validation/LIVE_VISION_VALIDATION_REPORT.md) · [Contributing](CONTRIBUTING.md)

<img src="docs/assets/inspector_live.gif" alt="AegisCR diagnostic inspector running on a live MuMu match: raw frame, annotated vision and 18x32 tactical map with HUD state, about 13 seconds" width="900"/>

<sub>Diagnostic inspector on a live match (MuMu, 720×1280, ~13 s at real speed, passive capture): raw frame · annotated detections · 18×32 tactical map with the HUD state. The AI does not play the live game yet (Phase 9).</sub>

</div>

---

> [!IMPORTANT]
> **For study and research only.** AegisCR is an educational project on computer vision, state estimation and decision-making in a real-time game. It is not a product, is not meant for ranked play or for gaining an advantage over other players, and has no commercial use. Clash Royale is a trademark of Supercell; this project is not affiliated with or endorsed by Supercell. Use it at your own risk and within the game's terms.

AegisCR turns the video of a Clash Royale match into a typed **`MatchState`**: units in tile coordinates with HP and velocity, crown-tower HP, the hand of cards, elixir, the match clock and elixir phase, a belief about the opponent's elixir and deck, and the lifecycle of the actions the agent sends. Everything comes from the screen — passive H.264 capture from the emulator over ADB, YOLO11s on ONNX Runtime / DirectML and OpenCV HUD readers. It is the perception layer the decision-making phases are built on, and it only moves forward on measured evidence.

## 🎯 Project goal

Build an AI that can:

1. See a match in real time.
2. Understand the complete state of the board.
3. Know its own cards, cycle and resources.
4. Interpret the opponent's actions.
5. Plan attacks, counter-attacks and defences.
6. Learn from wins and losses.
7. Train through simulation and matches against other AIs.
8. Improve continuously without losing skills it already has.
9. Play real matches autonomously.
10. Evaluate its own performance and evolve.

Items 1–4 are the **perception and state** work of Phases 1–4. Phase 5 built the **decision architecture** for item 5 (legal mask, strategic modes, an untrained entity-attention policy and its ONNX runner). Phase 6 added the tactical layer (defence, offence, counter-attack, safety shield). Phase 7 trains the policy: behavioural cloning on human replays (done), then PPO with a league and self-play on RoyaleSim (running). Phase 9 plays the live game on its own: it reads the screen, decides with the trained policy, taps through ADB on MuMu and navigates from match to match. Items 8 and 10 (continual learning, self-evaluation) are next. Techniques are drawn from the audited reference projects (see [References](#-references)).

## ✨ What works today

- **Passive live capture** — H.264 stream from MuMu (`127.0.0.1:16384`) through the emulator's own ADB, ~34 FPS; no input is ever sent.
- **Canonical arena** — every frame (576×1280, 720×1280, 1080×1920) is warped into one 576×896 arena; tile error ≈ 0.19 tile on crown-tower landmarks.
- **267-class detection** — YOLO11s (ONNX / DirectML) routed to 124 cards whose cost, kind and HP come from a generated, sourced catalog.
- **Towers** — HP from the bar's fill/track boundary, destroyed king from the crown, configurable tower level.
- **Hand** — duplicate-free card recognition, greyed/unplayable cards, empty slots, next card, selected and sliding cards, temporal stabilisation.
- **HUD** — validated elixir, `M:SS` clock by digit OCR, x2 phase from the badge, fail-closed `ScreenState`.
- **Tracking** — optimal (Kuhn-Munkres) association, card/team hysteresis, time-based lifecycle, physical speed caps, short occlusion coasting.
- **Game state** — opponent elixir charged once per unit, action ledger that only confirms newly appeared allied units, unit HP from HP bars.
- **Tooling** — three-pane diagnostic inspector (live or recorded), GT evaluation, synthetic MOT benchmark and a latency / RAM / VRAM benchmark.

## 📊 Measured results

Phase 3 remediation, before → after. Source of each number is stated; details and limits in [`docs/remediation`](docs/remediation/PHASE_3_REMEDIATION_REPORT.md).

| Subsystem | Before | After | Source |
|---|---|---|---|
| Grid projection (tower landmarks) | 3.9–12 tiles | **RMSE 0.19 tile** at 576×1280 / 720×1280 / 1080×1920 | recorded + live frames |
| Tower / bar boxes leaking as units | 70 % of entities | **0** on 721 frames | recorded + live |
| Tower HP (bar fill) | 7.1 pts mean error | **0.9 pt** over 56 towers | hand-read GT |
| Hand cards (known deck) | 53 % · 40 % duplicate hands | **99 %** (107/108) · **0** | hand-read GT |
| Match clock | 7.25 s MAE | **exact** on 58/58 (55/56 leave-one-match-out) | hand-read GT |
| Non-battle screens read as `IN_MATCH` | 18/18 | **0/18** | recorded |
| Unmapped detections (`UNKNOWN`) | 26.6 % | **0.65 %** | recorded |
| Tracking IDF1 / MOTA (12 FPS) | 0.79 / 0.74 | **0.94 / 0.97** | synthetic, held-out seeds |
| Pipeline latency (RX 580, DirectML) | 66.3 ms mean / 77.1 ms P95 | **38.6 ms / 46.6 ms**, 25.9 FPS | recorded, 3 380-frame soak |
| Memory over a 3 380-frame soak | — | RAM 564.8 → 566.7 MiB, VRAM 197 MiB | recorded |

> Not claimed: detection mAP / box-level F1, live team accuracy and IDF1 on real video — they need box- and trajectory-level annotations that do not exist yet. Most HUD thresholds were tuned on the same hand-read frames they are scored on; the independent live test set is the next step.

Phase 4 — match-state comprehension, measured on recorded RoyaleSim matches (SIMULATION; details in [`docs/phases/PHASE_4_REPORT.md`](docs/phases/PHASE_4_REPORT.md)):

| Gate | Target | Measured |
|---|---|---|
| Opponent elixir MAE, clean / vision noise (200 matches) | ≤ 0.8 / ≤ 1.3 | **0.22 / 0.93** |
| Spawner double counting, clean / vision noise | < 3 % | **0 %** / 4.6 % (not met under noise) |
| Opponent hand after 8 plays (when a full prediction exists) | — | 96 % clean / 72 % noisy |
| Position 1.1 s ahead, mean error | below static baseline (1.23 tiles) | **0.73 tiles** (measured velocity) |
| Double spend under 16 racing threads | 0 % | **0 %** |
| State + adaptation update, P95 | ≤ 3 ms | **0.19 ms** (1.04 ms at 64 entities) |

Phase 5 — decision-layer architecture, untrained policy (SIMULATION; [`docs/phases/PHASE_5_REPORT.md`](docs/phases/PHASE_5_REPORT.md)):

| Gate | Target | Measured |
|---|---|---|
| Legal mask vs `engine.check_deploy` (10 000 states, 48 decks, 23 M plays) | 0 % | **0 disagreements** |
| Hand-order equivariance | < 1e-5 | **6.0e-7** |
| PyTorch ↔ ONNX parity | < 1e-4 | **1.0e-6** |
| ONNX CPU latency, 64 entities, P95 | ≤ 10 ms | **6.04 ms** (4 threads, Ryzen 5 5500X3D) |
| New card rows change known outputs | 0 | **0.0** |

Phase 6 — attack, defence and counter-attack (layer 3), untrained policy (SIMULATION; [`docs/phases/PHASE_6_REPORT.md`](docs/phases/PHASE_6_REPORT.md)):

| Gate | Target | Measured |
|---|---|---|
| Tactical drills on RoyaleSim (3 decks, both lanes) | >= 40 at >= 90 % | **46 / 49 (93.9 %)**; shield off 44 / 49; neural-only 11 / 49 |
| Card names in tactical code | 0 | **0** (static test) |
| Layer-3 decision latency, P95 | <= 2 ms | **0.196 ms** |

Phase 7 — training (SIMULATION and held-out human replays; [`docs/phases/PHASE_7_REPORT.md`](docs/phases/PHASE_7_REPORT.md)):

| Measure | Baseline | Behavioural cloning |
|---|---|---|
| Card chosen by the human, top-1 | 37.1 % (frequency) | **54.7 %** |
| Tile within 1 tile | 19.0 % (frequency) | **36.1 %** |
| Play / wait timing, AUC | 0.50 | **0.77** |
| Paired matches vs the Phase 6 composer (48 games) | 0.50 | **0.677** [0.536, 0.792] |
| Plays made at <= 3 elixir | <= 15 % | **4.3 %** |

PPO (ClashAI's recipe: batched E x G matches, match leave-one-out advantage, KL leash to BC, pro-agreement stops) is running; its results will be added to the report.

Phase 9 — autonomous play in the live game (LIVE, MuMu, 1v1 against real players; [`docs/phases/PHASE_9_REPORT.md`](docs/phases/PHASE_9_REPORT.md)):

| Measure | Result |
|---|---|
| Matches played with no human input (Battle → play → OK → Battle) | **3 / 3** |
| Plays confirmed by the game | **112 / 113 (99 %)** |
| Tap → play confirmed, median | **0.18 s** |
| Capture lag (in-process PyAV decode) | ~1 s → near real time |
| Result (BC v1, imitation only) | 0 wins, 3 losses: the brain is the next lever, not the pipeline |

<div align="center">
<img src="docs/assets/inspector_live_hud.jpg" alt="Live inspector with the hand, clock and tracked units" width="900"/>
<br/><sub>Live at 2:25: enemy Tombstone, Graveyard and Skeletons, allied Cannon, stabilised hand and pipeline telemetry.</sub>
</div>

## 🚀 Quick start

With MuMu Player 12 open and a Clash Royale match on screen:

```powershell
$env:AEGIS_ADB_PATH = "D:\Program Files\Netease\MuMuPlayer\nx_device\12.0\shell\adb.exe"
python -m aegiscr.vision.inspector --live --device-id 127.0.0.1:16384 --max-frames 60 --own-deck THE_LOG,HOG_RIDER,FIREBALL,ICE_SPIRIT,CANNON,SKELETONS,MUSKETEER,ICE_GOLEM --tower-level 13 --out-dir "$env:TEMP\aegiscr_diag"
```

The inspector only reads video; `diagnostic_summary.json` and the `.diag.png` panels land in `--out-dir`.

## 📦 Installation

**Requirements:** Windows 10/11, Python 3.11+, MuMu Player 12, a DirectML-capable GPU (tested on an AMD RX 580 8 GB).

```powershell
git clone https://github.com/eobarretooo/AegisCR.git
cd AegisCR
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e ".[dev,dml]"     # use ".[dev,cpu]" without a DirectML GPU
```

**Local assets (not in Git — model weights and game art):**

| Asset | Expected path | How to get it |
|---|---|---|
| YOLO11s detector + side classifier | `Referencias/RoyaleBot/runs/yolo11_v3/` | `yolo11s_cr.onnx`, `side_cls_32.onnx`, `yolo11s_cr.names.json` |
| Card templates | `Referencias/Hasty-CR/vendor/ClashRoyaleBuildABot/clashroyalebuildabot/images/cards/` or `AEGISCR_CARD_TEMPLATES` | ClashRoyaleBuildABot card images |
| Clock digit templates | `Referencias/aegiscr_eval/clock_digits.npz` or `AEGISCR_CLOCK_TEMPLATES` | `python scripts/build_clock_digit_templates.py` |
| Card catalog (generated code, versioned) | `aegiscr/contracts/card_catalog.py` | `python scripts/gen_card_catalog.py` from ClashAI's `cards_stats.json` |

Without templates the hand reads `UNKNOWN` (with a warning); without digit templates the clock falls back to elapsed time at low confidence. Tests that need local assets are skipped, not failed, on a clean clone.

## ⚙️ Configuration

```python
from aegiscr.contracts.primitives import CanonicalCardID as C
from aegiscr.vision.hud import FastHUD
from aegiscr.vision.pipeline import VisionPipeline

deck = [C.THE_LOG, C.HOG_RIDER, C.FIREBALL, C.ICE_SPIRIT, C.CANNON, C.SKELETONS, C.MUSKETEER, C.ICE_GOLEM]
pipeline = VisionPipeline(own_deck=deck, hud=FastHUD(deck=deck, tower_level=13), max_frame_age_ms=250)
```

| Setting | Effect |
|---|---|
| `own_deck` | Locks the hand reader to your 8 cards and labels every other card on the board as the opponent's. |
| `tower_level` | Tower max HP (levels 11 and 13 verified on screen). |
| `max_frame_age_ms` | Live use: frames older than this are rejected fail-closed. |
| `AEGIS_ADB_PATH` | MuMu's ADB — never BlueStacks' `HD-Adb.exe`. |

## 📖 Usage

```python
state = pipeline.update(raw_frame)          # RawFrame from the capture source
state.screen_state, state.hud_valid         # IN_MATCH / MATCH_OVER / UNKNOWN
state.time_remaining_s, state.phase         # clock read on screen, x2 from the badge
state.ally_elixir, state.reserved_elixir    # visible elixir and elixir committed to sent actions
state.hand, state.upcoming_card             # cards, cost and availability
state.towers                                # HP of the six crown towers
state.entities                              # tracked units: tile position, velocity, HP, uncertainty
state.belief                                # opponent elixir and deck estimate
```

```powershell
pip install -e ".[live]"                                                         # PyAV capture, RoyaleGym mask, ONNX runtime
python scripts/play_live.py --model runs/bc_policy.onnx                          # live dry run: decides, never taps
python scripts/play_live.py --model runs/bc_policy.onnx --tap --auto --matches 5  # plays on MuMu; panel at http://127.0.0.1:8765
python -m aegiscr.vision.inspector --recorded-dir <folder of frames> --max-frames 40 --out-dir "$env:TEMP\aegiscr_rec"
python scripts/evaluate_gt.py --role calibration          # accuracy against hand-read GT
python scripts/synthetic_mot_benchmark.py --fps 12         # tracking on known-GT synthetic scenes
python scripts/benchmark_pipeline.py --frames-dir <folder> --loops 3
python -m pytest tests                                     # unit, GT and integration tests
python -m pytest tests/audit_phase3_adversarial.py         # adversarial suite (run on its own)
```

## 🗂️ Project structure

```text
aegiscr/
├── capture/      # MuMu H.264 capture over ADB, recorded replay, triple buffer
├── contracts/    # schemas (MatchState…), arena geometry, card catalog
├── state/        # BeliefTracker, PendingActionLedger, kinematics, tactical analysis, StateAssembler
├── adaptation/   # OpponentProfiler (archetype, lane preference, responses)
├── decision/     # legal mask, strategic modes, policy, tactical modules, safety shield, composer
├── vision/       # detector, HUD (towers, hand, elixir, clock), tracker, pipeline, inspector
├── evaluation/   # GT loader and accuracy / MOT metrics
├── training/     # IL dataset, BC, batched PPO rollouts, league, curriculum, guard, paired evaluation
├── live/         # live agent, MuMu tapper, lobby / results navigator, web panel
└── sim/          # RoyaleSim adapter, per-seat observer and match recorder (ground truth)
datasets/aegiscr_val_v1/   # hand-read ground truth (annotations only)
scripts/          # catalog / template generation, evaluation, benchmarks, train_bc / train_ppo
notebooks/        # Colab notebooks for BC and PPO (GPU)
tests/            # unit, GT, integration and adversarial tests
docs/             # architecture, audits, remediation, validation (index: docs/README.md)
```

## 🔒 Boundaries

- **External perception only**: no memory reading, injection, hooks or Frida.
- **Passive validation**: no taps, swipes or game commands during perception tests.
- **Live play** (Phase 9) taps only through MuMu's own ADB endpoint, never another device; it stops on a `STOP` file. Bots break Supercell's terms of service: the account that runs it takes the risk.
- Model weights, game art and private recordings stay out of Git.

## 🗺️ Roadmap

- [x] Phases 1–2 — contracts, capture, state and simulation
- [x] Phase 3 — computer vision, independent audit, P0–P3 remediation
- [ ] Independent live test set and box/trajectory annotations (`datasets/aegiscr_val_v1`)
- [x] Phase 4 — match-state comprehension: opponent elixir and cycle, kinematics, tactical analysis, opponent profile
- [x] Phase 5 — decision-layer architecture: legal mask, strategic modes, entity-attention policy, ONNX runner (untrained)
- [x] Phase 6 — tactical layer: role-driven defence / offence / counter-attack, safety shield, 49-scenario drill battery
- [x] Phase 7 — training: behavioural cloning on IL_Replay (done), PPO with league, curriculum and stops (running)
- [ ] Phase 8 — continual learning without forgetting
- [x] Phase 9 — autonomous play in the live game: live mask, agent, MuMu taps, match-to-match navigation, web panel
- [ ] Phase 10 — self-evaluation

## 🤝 Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md): setup, local assets, test commands, the evidence rules for perception changes and commit conventions.

## 🙏 References

Projects studied during the design and audits. Ideas were re-implemented; no code was copied.

| Project | License | What we took from it |
|---|---|---|
| [KataCR](https://github.com/wty-yy/KataCR) | MIT | Arena crop / canonical resize, unconfirmed vs confirmed track pools, state building |
| [Clash Royale Build-a-Bot](https://github.com/Pbatch/ClashRoyaleBuildABot) | MIT | Non-unit label filtering, screen-state anchors, card art templates (used locally, not redistributed) |
| [Hasty-CR](https://github.com/hastylmao/Hasty-CR) | MIT | Post-match screens for screen-state testing, reference audits |
| [RoyaleGym](https://github.com/RoyaleGym/RoyaleGym) | MIT | RoyaleSim engine used as ground truth for the state layer (Phase 4) |
| [CR Forge](https://github.com/voonhous/crforge) | Apache-2.0 | Simulator design and data notes |
| [ClashAI](https://github.com/vegetableleaf/ClashAI) | no license file | Concepts only (opponent elixir accounting, extrapolation, threat value); card data from its `cards_stats.json` |
| [cr-memory-reader](https://github.com/vegetableleaf/cr-memory-reader) | no license file | Read-only memory reading method (holder chain, entity layout), planned as a training ground-truth source; its offsets target other client builds and must be re-measured |
| RoyaleBot | — | The author's earlier, unpublished project: original YOLO11s weights and recorded matches |

Card data: clashroyale.fandom.com (CC BY-SA) via ClashAI. The runtime uses only ONNX Runtime + OpenCV, with no Ultralytics (AGPL-3.0) dependency at run time. Clash Royale is a trademark of Supercell; this project is not affiliated with or endorsed by Supercell.

## 📄 License

[MIT](LICENSE) © 2026 eobarretooo. The license covers this repository's code and documentation only — not game assets, third-party models or the reference projects.
