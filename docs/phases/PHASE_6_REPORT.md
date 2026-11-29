# AegisCR Phase 6 Report: Attack, Defence and Counter-Attack (layer 3)

**Milestone:** Phase 6 — tactical modules, safety shield, composer
**Date:** 2026-11-29
**Evidence class:** SIMULATION (RoyaleSim drills against a scripted opponent). The policy is still untrained, so layer 3 makes the decisions in these drills.

## 1. What the references do, and what was done better

| Reference | How it handles tactics | Weakness | AegisCR |
|---|---|---|---|
| Build-a-Bot (`actions/generic/defense_action.py`) | per-card rule classes; defence = tiles (8, 9)/(9, 9), lane by enemy count | same two tiles for every card and threat | answer and tile come from the threat's layer / swarm / building-targeting and the card's attributes |
| Hasty-CR (`scripts/brain/policy.py`, `push.py`) | rule brain with push plans, punish windows, cycle, anti-idle | written for Hog 2.6: card names and costs in code | the same ideas (plans, windows, cycling) as role predicates for any deck |
| ClashAI (`sim/doctrine.py`, `drills_hogeq.py`) | centre pull computed from tower geometry; scenario drills | name-based, two decks, a training prior on its own engine | the same geometry for any building; drills run the full stack on RoyaleSim over 3 decks, both lanes |
| RoyaleBot (`play_via_crbab.py`) | card groups as name lists | five broken names | roles derived from catalog attributes; a static test forbids card names in tactical code |

## 2. What was built

- **Catalog tags** from RoyaleSim's card data (decoded client data, via RoyaleGym, MIT): building-only targeting, ground / air hits, area radius, spawning and level-11 crown-tower damage of damaging spells (111 of 122 cards; the other 11 keep defaults, flagged `engine_tags=False`). The engine range replaces fandom's where both exist (fandom listed the Mortar's 3.5-tile minimum range as its range).
- **`aegiscr/contracts/card_roles.py`**: win condition, air / anti-air, swarm, splash, tank, ranged, spell damage. The Phase 4 `TacticalAnalyzer` now uses it instead of a name list. Win conditions are building-only targeters, siege buildings outranging the towers and cards that put troops down on the enemy side (tunnel / barrel placement or a spell whose area effect spawns characters, all read from the engine data): 20 of the old list's 22 cards, plus Goblinstein; Sparky and the Three Musketeers are none of these and are documented.
- **`DefenseModule`, `OffenseModule`, `CounterAttackModule`, `SafetyShield`, `TacticalComposer`**: see the commit message and module docstrings. Every bonus has a reason; every shield event has an `override_reason`; the composer logs the contributions of the chosen action.
- **`aegiscr/sim/drills.py`** + **`scripts/phase6_drills.py`**: 49 scenarios.

## 3. Go / No-Go gates

| Gate | Target | Measured | Result |
|---|---|---|---|
| Deterministic tactical scenarios | >= 40 at >= 90 % | **49 scenarios, 46 passed (93.9 %)** | PASS |
| Card names in tactical code | 0 | 0 (`test_tactical_code_names_no_card` over the 6 tactical modules, `card_roles` and `tactical_analyzer`) | PASS |
| Layer-3 latency | <= 2 ms P95 | **P50 0.135 / P95 0.196 / P99 0.263 ms** over 5611 drill decisions; synthetic 64-entity board under 2 ms in the unit test | PASS |
| Shield on / off ablation | working | 46 vs 44 of 49 (safety category 3/3 vs 1/3) | PASS |

By category (hybrid, shield on): defence 28/28, anti-overcommit 2/2, spell waste 2/2, offence 6/8, counter-attack 5/6, safety 3/3.
Neural-only baseline (modules off, no trained policy): 11/49.

**Failed scenarios (3):**
- `punish_back_golem_beatdown_deck` and `quiet_board_commit_beatdown_deck`: the Giant never reaches the hand in time. Cycling is limited to cards costing 3 or less, and this deck's only one is a Tombstone.
- `counterpush_convert@right`: the Hog goes out on the first decision step, before Red's Knight has appeared, so there is nothing left to convert with.

## 4. Findings during the phase

- A first run of the battery exposed real defects, which were fixed in the code rather than in the scenarios:
  - the win condition never came into hand, so the tactical layer now cycles cheap cards toward it;
  - 4-elixir "cycles" left the defence short, so cycling is capped at 3 elixir;
  - heavy tanks were sent at the bridge on the opening tick, so they now start from the back with an elixir reserve;
  - the counter-attack fired on cycle units walking up, so it now needs a defence of that lane in the last 8 s;
  - it also remembered the previous match's clock, so it now resets when the clock goes back.

  That last fix lowered the pass rate (46 → 43). Two conversions had been passing only because of the bug.
- Predicates changed only where they were unfair, and the change is named in the scenario:
  - Zap is a valid answer to Minions;
  - the pull drill gets a building in hand;
  - overcommit counts only the defence module's spending;
  - a beatdown deck commits its tank from the back.

## 5. Limits

- The opponent is a script; there is no adaptive opponent yet.
- The policy is untrained, so these results measure layer 3. Training starts in Phase 7, with the composer in the loop.
- The top-K simulation reranker (rollouts with a determinised hidden hand) is not implemented. It needs the training loop's fork / rollout machinery.
- The overtime finisher and anti-overkill are covered by unit tests, not by a drill: RoyaleSim offers no way to start a drill with a damaged tower.

## 6. How to reproduce

```powershell
python scripts/phase6_drills.py --json drills.json        # hybrid, shield on
python scripts/phase6_drills.py --shield off
python scripts/phase6_drills.py --neural-only
python -m pytest tests/test_phase6_tactical.py
```
