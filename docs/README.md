# 📚 AegisCR documentation

Every technical document of the project, grouped by purpose. Start with the remediation report for the current state.

| Folder | What is inside |
|---|---|
| [`remediation/`](remediation/) | **Current state.** P0/P1 remediation plan, per-defect progress log, consolidated report and readiness decision. |
| [`validation/`](validation/) | Live MuMu capture integration and the live / recorded vision validation (incl. Gate 3). |
| [`audits/`](audits/) | The independent Phase 3 audit (28 defects) and its domain audits: vision, HUD, tracking, MatchState, performance, failure analysis. |
| [`phases/`](phases/) | Phase 1–6 reports, benchmarks, dataset status and the original evaluation documents (historical; several claims were refuted by the audit). |
| [`architecture/`](architecture/) | Architecture proposal and decisions, vision system design, roadmap, risks, training and testing strategy. |
| [`references/`](references/) | Audits of reference projects (KataCR, ClashAI, RoyaleBot, CR Build-a-Bot, Hasty-CR, …) and license boundaries. |
| [`repository/`](repository/) | Git / GitHub publication notes. |
| [`assets/`](assets/) | Screenshots used by the main README. |

## Start here
1. [Remediation report](remediation/PHASE_3_REMEDIATION_REPORT.md) — what was fixed, with before/after numbers.
2. [Readiness decision](remediation/PHASE_3_READINESS_DECISION.md) — gate status (Phase 4 is blocked).
3. [Remediation progress](remediation/PHASE_3_REMEDIATION_PROGRESS.md) — root cause, files, evidence and risks for every defect.
4. [Live validation](validation/LIVE_VISION_VALIDATION_REPORT.md) — passive MuMu sessions (§6 is the post-remediation Gate 3).
