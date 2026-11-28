# GitHub Baseline Publication Report — AegisCR

- **Date (UTC):** `2026-11-27`
- **Repository:** `eobarretooo/AegisCR` (`PRIVATE`)
- **Published Branch:** `main`
- **Engineering Readiness Status Preserved:** **Phase 3 `REJECTED` for Phase 4 start** (`28` consolidated master defects open: `11 Critical`, `9 High`, `5 Medium`, `3 Low`)
- **Source & Audit Modification Count:** **`0`** (`71/71` pre-existing project files verified `100%` SHA-256 bit-identical)

---

## 1. Published Branch & Local Git Configuration

| Parameter | Value | Notes |
| :--- | :--- | :--- |
| Local Branch | `main` | Initialized via `git init -b main` and attached to `origin/main` |
| Upstream Tracking | `origin/main` | Fast-forward linear history atop remote `Initial commit` |
| `core.autocrlf` | `false` | Explicitly set locally immediately after `git init` to prevent CRLF conversion and preserve `100%` `LF` byte/SHA-256 fidelity across all `71` pre-existing files |
| Destructive Commands Used | `None` | Zero `git push --force`, zero `git reset --hard`, zero file deletions |

---

## 2. Remote Repository, Authentication & Owner Typo Resolution

| Field | Value | Verification |
| :--- | :--- | :--- |
| Authenticated GitHub Account | `eobarretooo` | Verified via `gh auth status` (`https` protocol, `keyring` credential helper, `repo` scope active; raw token never echoed) |
| Prompted URL (Typo) | `https://github.com/eobarrettooo/AegisCR` | **HTTP `404 Not Found`** for both GitHub user `eobarrettooo` (double `t`) and repository |
| Canonical Target Remote | `https://github.com/eobarretooo/AegisCR.git` | **Verified active (`HTTP 200`)** under authenticated owner `eobarretooo` (single `t`) |
| Repository Visibility | `PRIVATE` (`isPrivate: true`) | Verified via `gh repo view eobarretooo/AegisCR --json nameWithOwner,visibility,isPrivate,defaultBranchRef` |
| Pre-Existing Remote Root Commit | `14d16d275553dceeb414bee642fd0858c37e4360` | `Initial commit` (`2026-11-27T13:46:46Z`) containing `README.md` (`9 B`, blob `35aa89f53ff6faa5fabb0a27d826b55fb5f3c3a9`, content `# AegisCR`) — integrated non-destructively into local working tree with zero local file collisions |

---

## 3. Commit History & Full SHA-1 Hashes

All commits were authored and pushed sequentially in strict logical separation on top of remote ancestor `14d16d275553dceeb414bee642fd0858c37e4360`:

| Order | Commit SHA-1 | Conventional Commit Subject | Files Changed | Insertions | Scope Summary |
| :---: | :--- | :--- | :---: | :---: | :--- |
| Root | `14d16d275553dceeb414bee642fd0858c37e4360` | `Initial commit` *(pre-existing on remote)* | `1` | `1` | Preserved remote root commit (`README.md`) |
| 1 | `cee6abfa521484c595ee328b63d1f1b476877afb` | `feat(core): preserve initial AegisCR implementation` | `25` | `3,122` | `.gitignore`, `pyproject.toml`, and all `23` Python files under `aegiscr/` (`17` modules + `6` `__init__.py`), noting Phase 3 `REJECTED` status |
| 2 | `b256d582f686ec265f05330e71999a15f609d617` | `test(core): preserve baseline test suite` | `11` | `1,203` | `tests/conftest.py` and `10` `tests/test_phase*.py` modules (`53` baseline tests) |
| 3 | `655dac9de47d9acc80bb2c42d3a0dda409be0270` | `docs(architecture): preserve baseline planning and phase reports` | `28` | `6,468` | All `28` pre-audit planning, reference analysis, architecture, and Phases 1–3 baseline reports (explicitly noting pre-audit Phase 3 claims are superseded) |
| 4 | `03eeef61c7ac35177439b56b99087b99e2ba040e` | `docs(audit): publish Phase 3 independent validation` | `7` | `1,843` | All `7` independent Phase 3 technical audit reports establishing formal `REJECTED` readiness decision |
| 5 | `0814be5e2b926b491b1ac8b2b4af4d03afbcd5b6` | `test(vision): add Phase 3 adversarial audit suite` | `1` | `619` | `tests/audit_phase3_adversarial.py` (`20` reproducible adversarial proof tests for Audits D & E) |
| 6 | *(Self-publication commit; HEAD of `origin/main`)* | `docs(git): document baseline publication` | `1` | *(this file)* | Publishes `GITHUB_PUBLICATION_REPORT.md` directly atop `0814be5e2b926b491b1ac8b2b4af4d03afbcd5b6` (note: Git SHA-1 hashes cover blob content, so Commit 6's own SHA-1 is recorded by `git log -1 origin/main`) |

---

## 4. Complete File Manifest per Commit (`74` Total Tracked Files)

### Root Commit (`14d16d275553dceeb414bee642fd0858c37e4360` — `1` file)
- `README.md` (`9 B`)

### Commit 1 — `feat(core): preserve initial AegisCR implementation` (`cee6abfa521484c595ee328b63d1f1b476877afb` — `25` files)
- `.gitignore` (`570 B`)
- `pyproject.toml` (`1,029 B`)
- `aegiscr/__init__.py` (`374 B`)
- `aegiscr/config.py` (`4,444 B`)
- `aegiscr/exceptions.py` (`1,508 B`)
- `aegiscr/logging.py` (`2,087 B`)
- `aegiscr/capture/__init__.py` (`339 B`)
- `aegiscr/capture/source.py` (`5,765 B`)
- `aegiscr/capture/triple_buffer.py` (`5,725 B`)
- `aegiscr/contracts/__init__.py` (`1,447 B`)
- `aegiscr/contracts/geometry.py` (`2,889 B`)
- `aegiscr/contracts/interfaces.py` (`2,221 B`)
- `aegiscr/contracts/primitives.py` (`3,512 B`)
- `aegiscr/contracts/schemas.py` (`4,709 B`)
- `aegiscr/sim/__init__.py` (`258 B`)
- `aegiscr/sim/royalesim_adapter.py` (`8,761 B`)
- `aegiscr/state/__init__.py` (`375 B`)
- `aegiscr/state/belief_tracker.py` (`6,563 B`)
- `aegiscr/state/match_state.py` (`6,230 B`)
- `aegiscr/state/pending_ledger.py` (`6,681 B`)
- `aegiscr/vision/__init__.py` (`605 B`)
- `aegiscr/vision/detector.py` (`15,511 B`)
- `aegiscr/vision/hud.py` (`15,153 B`)
- `aegiscr/vision/pipeline.py` (`4,275 B`)
- `aegiscr/vision/tracker.py` (`10,444 B`)

### Commit 2 — `test(core): preserve baseline test suite` (`b256d582f686ec265f05330e71999a15f609d617` — `11` files)
*(Note: `tests/` uses PEP 420 implicit namespace discovery via `pyproject.toml`; no `tests/__init__.py` existed in baseline.)*
- `tests/conftest.py` (`306 B`)
- `tests/test_phase1_foundation.py` (`5,129 B`)
- `tests/test_phase2_belief_tracker.py` (`4,475 B`)
- `tests/test_phase2_capture_buffer.py` (`4,070 B`)
- `tests/test_phase2_edge_cases.py` (`4,837 B`)
- `tests/test_phase2_pending_ledger.py` (`4,570 B`)
- `tests/test_phase2_royalesim.py` (`4,448 B`)
- `tests/test_phase3_detector.py` (`3,471 B`)
- `tests/test_phase3_hud.py` (`4,080 B`)
- `tests/test_phase3_pipeline.py` (`5,516 B`)
- `tests/test_phase3_tracker.py` (`4,600 B`)

### Commit 3 — `docs(architecture): preserve baseline planning and phase reports` (`655dac9de47d9acc80bb2c42d3a0dda409be0270` — `28` files)
- `ARCHITECTURE_CHANGES.md` (`3,432 B`)
- `ARCHITECTURE_PROPOSAL.md` (`60,144 B`)
- `ARCHITECTURE_VALIDATION_AUDIT.md` (`23,530 B`)
- `CONTINUOUS_LEARNING_PLAN.md` (`51,314 B`)
- `DATASET_STATUS.md` (`3,214 B`)
- `DETECTION_EVALUATION.md` (`3,823 B`)
- `FINAL_ARCHITECTURE_DECISION.md` (`25,361 B`)
- `FINAL_TECHNICAL_REPORT.md` (`30,216 B`)
- `GIT_UPDATE_REPORT.md` (`14,205 B`)
- `IMPLEMENTATION_PROGRESS.md` (`4,921 B`)
- `IMPLEMENTATION_ROADMAP.md` (`48,085 B`)
- `KNOWN_ISSUES.md` (`3,848 B`)
- `PERFORMANCE_FEASIBILITY.md` (`20,168 B`)
- `PHASE_1_REPORT.md` (`5,818 B`)
- `PHASE_2_REPORT.md` (`9,750 B`)
- `PHASE_3_REPORT.md` (`4,718 B`)
- `REFERENCE_COMPARISON.md` (`35,578 B`)
- `REFERENCE_INVENTORY.md` (`16,437 B`)
- `REFERENCE_TECHNICAL_AUDIT.md` (`68,733 B`)
- `RISK_ASSESSMENT.md` (`33,691 B`)
- `TECHNICAL_BLOCKERS.md` (`34,016 B`)
- `TESTING_AND_METRICS.md` (`41,632 B`)
- `TEST_RESULTS.md` (`7,271 B`)
- `TRACKING_EVALUATION.md` (`3,337 B`)
- `TRAINING_STRATEGY.md` (`32,726 B`)
- `VISION_BENCHMARKS.md` (`4,509 B`)
- `VISION_KNOWN_ISSUES.md` (`2,740 B`)
- `VISION_SYSTEM_DESIGN.md` (`45,780 B`)

### Commit 4 — `docs(audit): publish Phase 3 independent validation` (`03eeef61c7ac35177439b56b99087b99e2ba040e` — `7` files)
- `HUD_ACCURACY_AUDIT.md` (`47,077 B`)
- `MATCHSTATE_CONSISTENCY_AUDIT.md` (`30,714 B`)
- `PHASE_3_INDEPENDENT_AUDIT.md` (`60,754 B`)
- `PHASE_4_READINESS_DECISION.md` (`35,685 B`)
- `TRACKING_RELIABILITY_AUDIT.md` (`28,444 B`)
- `VISION_ACCURACY_AUDIT.md` (`58,443 B`)
- `VISION_PERFORMANCE_REVALIDATION.md` (`48,621 B`)

### Commit 5 — `test(vision): add Phase 3 adversarial audit suite` (`0814be5e2b926b491b1ac8b2b4af4d03afbcd5b6` — `1` file)
- `tests/audit_phase3_adversarial.py` (`33,560 B`)

### Commit 6 — `docs(git): document baseline publication` (`1` file)
- `GITHUB_PUBLICATION_REPORT.md`

---

## 5. Excluded Files & Directories (Preserved Locally on Disk, Ignored by Git)

Zero local files or directories were deleted. All external clones, binary weights, datasets, proprietary game assets, virtual environments, and caches remain intact on disk and are excluded via `.gitignore`:

| Excluded Path / Pattern | Local Disk Footprint | Technical & Legal Justification |
| :--- | :--- | :--- |
| `Referencias/` | `82,339` files (`11.72 GB`) across `9` subdirectories + `6` `.zip`/script items (`7` nested `.git` clones: `ClashAI`, `ClashRoyaleBuildABot`, `cr-memory-reader`, `crforge`, `Hasty-CR`, `KataCR`, `RoyaleGym`, plus `RoyaleBot` and `runs`) | Third-party reference repositories with independent licenses/git histories, local virtual environments, model archives, and raw research logs; never part of the clean-room `aegiscr` source tree |
| `*.onnx`, `*.pt`, `*.pth`, `*.ckpt`, `*.safetensors`, `*.bin` | `16` non-venv `.onnx` files (`507.21 MB`) + `210` `.pt`/`.pth` checkpoints (`1.94 GB`) inside `Referencias/` | Large serialized neural network weights unsuitable for standard Git history |
| `live_frames/`, `runs/`, `datasets/`, `*.mp4`, `*.mkv`, `*.avi` | `716` gameplay frame JPEGs (`134.62 MB`) under `Referencias/RoyaleBot/runs/live_frames/` + JSONL match logs | Recorded Clash Royale match captures and empirical evaluation corpora |
| Proprietary Card & Arena Assets (inside `Referencias/`) | `3,685` non-venv image assets (`~561.43 MB` across `RoyaleBot/assets`, `Hasty-CR`, `ClashRoyaleBuildABot`, `KataCR`, `RoyaleGym`, `crforge`, `cr-memory-reader`) | Proprietary Supercell Clash Royale card icons, sprites, UI crops, and arena templates |
| `.venv/`, `venv/`, `ENV/` | `3` virtual environments (`4.20 GB` across `Referencias/*/`) | Local Python interpreter and third-party site-packages installations |
| `.pytest_cache/` & `__pycache__/` | `.pytest_cache/` (`5` files, `8,273 B`) + `7` project `__pycache__/` dirs (`35` `.pyc` files, `482,724 B`) | Ephemeral pytest state and compiled CPython 3.12 bytecode |
| `.env`, `.env.*`, `*.pem`, `*.key`, `*.pfx`, `*credentials*.json` | `0` in project scope (`1` `.env.example` inside excluded `Referencias/`) | Preventative credential and secret material guardrails |

---

## 6. Secret, Credential, Binary & Local Path Audit Results

Pre-publication security scanning covered `100%` of the `71` pre-existing publishable files (`1,138,702 B`) plus `.gitignore` and `GITHUB_PUBLICATION_REPORT.md`:

- **Credentials, Tokens & Keys:** **`0` found** (scanned for GitHub PATs `ghp_`/`github_pat_`/`gho_`/`ghs_`, cloud/API keys `AIza`/`sk-`/`AKIA`/`xox[baprs]-`, PEM/PKCS private keys, Bearer headers, JWTs, passwords, and `.env` files).
- **Email Addresses in Tracked Content:** **`0` found**.
- **Binary / Non-UTF-8 / Oversized Files:** **`0` found** (`100%` valid UTF-8 text with `LF` line endings; largest tracked file is `REFERENCE_TECHNICAL_AUDIT.md` at `68,733 B`, well below `100 KB`).
- **Preserved Local Workstation Path References (`DEF-P3-CRIT-04` & Audit Citations):**
  - Pre-existing files contain `424` occurrences across `17` files referencing the local developer Windows workspace path: `2` lines in `aegiscr/vision/hud.py` (lines `251–252`, formally cataloged as Critical Defect **`DEF-P3-CRIT-04`**) and `422` empirical evidence citations across `16` historical/audit `.md` reports (`0` in `tests/`).
  - Per strict non-modification rules (*do not alter implementation code or audit findings during publication*), all `17` pre-existing files were preserved `100%` bit-identical inside the **`PRIVATE`** repository `eobarretooo/AegisCR`.
  - Newly created publication artifacts (`.gitignore` and `GITHUB_PUBLICATION_REPORT.md`) contain **`0`** local workstation paths and use repo-relative paths exclusively.

---

## 7. Per-Commit Push Verification Log

Every commit was staged individually, verified via `git diff --cached --name-status`, pushed incrementally via `git push origin main`, and confirmed on GitHub via both `git ls-remote origin refs/heads/main` and `gh api repos/eobarretooo/AegisCR/commits/main --jq .sha` before advancing to the next commit:

1. **Commit 1 Push:** `14d16d275553dceeb414bee642fd0858c37e4360` -> `cee6abfa521484c595ee328b63d1f1b476877afb` (`VERIFIED` via `ls-remote` & `gh api`)
2. **Commit 2 Push:** `cee6abfa521484c595ee328b63d1f1b476877afb` -> `b256d582f686ec265f05330e71999a15f609d617` (`VERIFIED` via `ls-remote` & `gh api`)
3. **Commit 3 Push:** `b256d582f686ec265f05330e71999a15f609d617` -> `655dac9de47d9acc80bb2c42d3a0dda409be0270` (`VERIFIED` via `ls-remote` & `gh api`)
4. **Commit 4 Push:** `655dac9de47d9acc80bb2c42d3a0dda409be0270` -> `03eeef61c7ac35177439b56b99087b99e2ba040e` (`VERIFIED` via `ls-remote` & `gh api`)
5. **Commit 5 Push:** `03eeef61c7ac35177439b56b99087b99e2ba040e` -> `0814be5e2b926b491b1ac8b2b4af4d03afbcd5b6` (`VERIFIED` via `ls-remote` & `gh api`)
6. **Commit 6 Push (Self-Publication):** `0814be5e2b926b491b1ac8b2b4af4d03afbcd5b6` -> `HEAD` publishing `GITHUB_PUBLICATION_REPORT.md` (`VERIFIED` post-push via `ls-remote` & `gh api`)

---

## 8. Local Status, SHA-256 Bit-Identity & Test Verification

- **SHA-256 Manifest Verification:** `71 / 71` pre-existing files (`pyproject.toml`, `23` `aegiscr/**/*.py`, `12` `tests/*.py`, and `35` root `*.md` reports) matched pre-flight cryptographic SHA-256 hashes with **`0` mismatches**.
- **Baseline Test Suite (`pytest -q`):** **`53 passed` in `4.04s`** (`0` regressions).
- **Phase 3 Adversarial Audit Suite (`pytest tests/audit_phase3_adversarial.py -q`):** **`20 passed` in `3.05s`** (`10/10` Audit D tracker proofs + `10/10` Audit E `MatchState` consistency proofs).
- **Local Working Tree:** Clean (`git status --short` empty following Commit 6; `Referencias/`, `.pytest_cache/`, and `__pycache__/` verified ignored via `git status --ignored --short`).

---

## 9. Remote GitHub API Content Verification

Live verification against `gh api "repos/eobarretooo/AegisCR/git/trees/main?recursive=1"` and `gh repo view`:

- **Repository Metadata:** `nameWithOwner = "eobarretooo/AegisCR"`, `visibility = "PRIVATE"`, `defaultBranchRef.name = "main"`, `truncated = false`.
- **Tree Composition (Post-Commit 5 / Pre-Commit 6):** `73` tracked blobs (`1,139,281 B` total) across `7` subdirectories (`aegiscr`, `aegiscr/capture`, `aegiscr/contracts`, `aegiscr/sim`, `aegiscr/state`, `aegiscr/vision`, `tests`); **`74` tracked blobs** upon Commit 6 publication of `GITHUB_PUBLICATION_REPORT.md`.
- **Audit Deliverable Presence:** All `7` Phase 3 independent audit `.md` files (`PHASE_3_INDEPENDENT_AUDIT.md`, `VISION_ACCURACY_AUDIT.md`, `HUD_ACCURACY_AUDIT.md`, `TRACKING_RELIABILITY_AUDIT.md`, `MATCHSTATE_CONSISTENCY_AUDIT.md`, `VISION_PERFORMANCE_REVALIDATION.md`, `PHASE_4_READINESS_DECISION.md`) and `tests/audit_phase3_adversarial.py` verified live on remote `main` with exact byte sizes.
- **Exclusion Proof on Remote:** **`0`** files from `Referencias/`, **`0`** `.onnx`/`.pt`/`.pth` model weights, **`0`** `.jpg`/`.png` game frames or proprietary card assets, and **`0`** `.env`/secret files exist in the remote tree or commit history.

---

## 10. Pending Engineering Items Before Phase 4 (`Phase 3 REJECTED`)

Publication preserves the audited baseline as-is without fixing implementation bugs. **Phase 4 (`Policy / Decision / Action Execution`) MUST NOT start** until a dedicated Phase 3 remediation cycle resolves the blocking findings documented in `PHASE_3_INDEPENDENT_AUDIT.md` and `PHASE_4_READINESS_DECISION.md`:

1. **Resolve the `28` Consolidated Master Defects (`11 Critical`, `9 High`, `5 Medium`, `3 Low`):**
   - **P0 — Packaging, Config, Buffer & Stream Ingestion:** Fix `pyproject.toml` dependencies, replace hardcoded asset/model paths (`DEF-P3-CRIT-04`), fix `AtomicTripleBuffer` duplicate-read / spin-lock defect, and implement real `ScrcpyStreamBridge` capture ingestion (currently a 31-line stub).
   - **P1 — Detector, Coordinate Geometry & Tower Side Assignment:** Fix `BoardWarp` double-crop coordinate distortion (`-7.00` to `-0.83` tile error), expand `CanonicalCardID` coverage beyond `49/267` YOLO classes, filter projectiles/pads/HUD bars out of arena entities, and replace broken `side_cls_32.onnx` inference on towers (`98.7%` Ally King / `93.5%` Ally Princess inverted to `Team.ENEMY`) with geometric side assignment.
   - **P2 — Fast HUD Readers:** Replace blind linear timer arithmetic (`0` pixels read) with OCR/digit recognition, fix `TowerHPReader` resolution scaling and destroyed-tower detection (`0/4` destroyed Kings detected), fix `CardReader` template/cost/grayscale availability logic, and implement non-battle `ScreenState` detection (`0%` non-battle accuracy).
   - **P3 — Multi-Object Tracker & `MatchState` Consistency:** Fix `ByteTrack` class/side gating, re-identification, and track lifecycle (`Raw IDF1 = 0.285`, `MOTA = -3.062`), fix duplicate-hand emission (`42.0%` of frames), and stop `BeliefTracker` `1.2s` repeat enemy elixir over-draining.
2. **Curate Ground-Truth Benchmark (`datasets/aegiscr_val_v1`):** Annotate `N >= 300` human-verified frames across diverse decks, resolutions, overtime states, and screen states (excluded from Git via `.gitignore`).
3. **Pass Quantitative Go/No-Go Gates (`G-01` through `G-10`):** Re-run independent validation and adversarial suites to prove every gate in `PHASE_4_READINESS_DECISION.md` before authorizing Phase 4.
