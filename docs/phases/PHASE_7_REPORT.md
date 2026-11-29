# AegisCR Phase 7 Report: Training (behavioural cloning, then PPO)

**Milestone:** Phase 7 — imitation of human decisions, then reinforcement learning on RoyaleSim
**Date:** 2026-11-29
**Evidence class:** SIMULATION and held-out human replays. Nothing here was measured in the live game; the agent does not play the live game yet (Phase 9).
**Status:** BC trained and evaluated. PPO is built and **running** on Colab; its results are not in this report yet.

## 1. What the references do, and what was done better

| Reference | How it trains | Weakness | AegisCR |
|---|---|---|---|
| RoyaleBot (`royalelearn`, `royaleimitate`, league g1/g2 on Colab) | BC on IL_Replay, PPO league, demo-BC flag | g2 drifted to 3.7 elixir per play (pros 7.0) and Fireball fell to 0.4 % of plays with a healthy-looking loss; shaping gamma 0.997 vs GAE 0.995 (shaping no longer telescopes); one-seat win rate, no interval | BC loss factored (gate over all rows, card + tile over plays); demo-BC kept; behavioural stops; paired evaluation with Wilson interval |
| ClashAI (`pipeline/rl_royale.py`, `rl_royale.yaml`, `e1_eval.py`) | BC from pro replays, PPO with E x G batched matches, match leave-one-out advantage, KL leash to the init, pro-agreement and plays/min stops, paired screens | written around its own decks and engines | **the same recipe**, on AegisCR's state, mask and policy: see section 2 |
| Hasty-CR | rule brain, no learning | — | its tactics live on in the Phase 6 composer, which is now a league opponent |

## 2. What was built

- **`training/il_dataset.py`**: replays IL_Replay matches through RoyaleSim and records AegisCR's own features (not the engine observation, so the rows survive engine differences). A tap that the engine refuses is moved to the nearest legal tile within 2 tiles; a match is cut at the first refusal it cannot fix instead of being thrown away. Wait rows are kept at 25 % with weight 4, so the gate stays calibrated to the human play rate.
- **`training/bc_trainer.py`**: factored BC, deck re-weighting (1/sqrt(count)), left/right mirroring, split by match, frequency baselines, gate AUC.
- **`training/batched_rollout.py`**: ClashAI's rollouts. E entries x G matches all in flight, one batched forward per round. The engine steps at ~1,400 decisions/s on one core; the batch-of-1 forward was the bottleneck. Match leave-one-out advantage on the terminal outcome, |A| <= 2. Slot and tile sample at T = 0.5; the gate stays at T = 1 so BC's calibrated play rate is kept.
- **`training/ppo_trainer.py`**: PPO-clip, adaptive KL leash to BC (beta 0.3 in [0.03, 3], target 0.1), factored entropy and KL, demo-BC loss (RoyaleBot), GAE path kept for the single-env collector.
- **`training/league_manager.py`**: PFSP over an immutable BC anchor, learner snapshots (every 10 updates, keep 8), the Phase 6 composer and a random bot, on human census decks.
- **`training/curriculum.py`**: 25 % of entries are Phase 6 drills, sampled by difficulty, scored as leave-one-out groups.
- **`training/training_guard.py`** + hard stops in `scripts/train_ppo.py`: plays/min outside [0.6, 1.6] x update 0, a head's entropy below half of update 0, KL > 0.5, tile collapse (2 updates in a row); same-update stop when held-out pro agreement drops 3 pp in card or tile or 0.05 in gate AUC. The run then restores the last weights that passed every check.
- **`training/evaluation.py`**: paired evaluation (every seed or deck pair from both sides), Wilson 95 %, plays/min and the share of plays made at <= 3 elixir.
- **`scripts/train_bc.py`**, **`scripts/train_ppo.py`**, **`notebooks/train_bc_colab.ipynb`**, **`notebooks/train_ppo_colab.ipynb`**: datasets are built on the PC (CPU simulation), training runs on a Colab GPU, outputs land in Google Drive, PPO resumes with `--resume`.

## 3. Data

`runs/il_aegis_v1` (local only: IL_Replay has no licence, so the rows are not in Git): 2,000 matches, **889,577 decisions, 118,596 plays**, 80 MB. Skipped: 257 matches with a card RoyaleSim lacks, 8 without an 8-card deck. Cut short: 201 at an unfixable refusal, 6 at a card not in hand.

## 4. Results

### 4.1 Behavioural cloning (Colab T4, 6 epochs, batch 512; validation = 91,216 rows of held-out matches)

| Metric | BC | Frequency baseline |
|---|---|---|
| Card top-1 on human plays | **54.7 %** | 37.1 % |
| Tile within 1 tile (on the true card) | **36.1 %** | 19.0 % |
| Exact tile | 17.6 % | — |
| Gate AUC (play vs wait) | **0.77** | 0.50 |
| Mean P(play) per 250 ms decision | 4.3 % | humans 3.9 % |

The epoch-5 gain was below 0.5 pp: more data, not more epochs, is the next lever (2,000 of ~60,000 cached matches used).
`act_acc` stays at 0.866 in every epoch because 'always wait' scores that much; it is reported but not used. Gate AUC replaced it.

### 4.2 BC in matches (paired screen: 24 held-out census deck pairs, the learner on both decks of each pair, 48 games per row)

| Matchup | Score | Wilson 95 % | Plays/min | Plays at <= 3 elixir |
|---|---|---|---|---|
| BC vs BC (sanity check) | 0.573 | [0.433, 0.702] | 8.4 | 2.8 % |
| **BC vs Phase 6 composer** | **0.677** | **[0.536, 0.792]** | 6.4 | 4.3 % |

The sanity row's interval contains 0.5, as it must. Imitation alone beats the hand-written tactical layer of Phase 6, with the whole interval above 0.5. Elixir discipline is well inside the 15 % limit: RoyaleBot's failure mode is not present.
These two rows come from a PPO run that stopped at update 1 (section 5) and restored the BC weights before its final screen, so they measure BC itself.

### 4.3 PPO

Running (`MyDrive/aegiscr/ppo_v1`, ~5–6 min per update of 64 matches on Colab). Pass bar: score vs BC with the whole Wilson interval above 0.5, with pro agreement and the behavioural stops holding. To be added when the screens are in.

## 5. Findings during the phase

- **The card-coverage stop is wrong with census decks.** A card from one entry's deck is ~0.2 % of all plays by construction, so the guard stopped a healthy run at update 1. Removed for multi-deck runs. Card forgetting is caught by the pro-agreement card stop, as in ClashAI.
- **Greedy decoding never plays.** P(play) peaks around 0.5 and averages 4 %, so the Phase 5 decoder (threshold 0.5) would almost always wait. PPO samples, so it is unaffected; live play (Phase 9) must sample or set the threshold to the human rate.
- **A temperature of 0.5 on the gate would kill the play rate.** It is applied to slot and tile only.
- **Uploads to `/content` are lost when the Colab session ends**, and an upload can still be in progress when a cell runs. Both notebooks now look for the zip in Drive first.

## 6. Commits

`2049aa0` (IL dataset, BC trainer, Colab notebook, and also the RL modules) · `5660d94` tests · `7d01862` notebook zip path · `aba8544` evaluation + curriculum · `74908af` PPO CLI + notebook · `55c18d8` ClashAI recipe · `f715d9a` card-coverage stop.
Tests: 151 passed.
