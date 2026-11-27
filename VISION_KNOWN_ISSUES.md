# AegisCR Vision Subsystem Known Issues & Mitigations (Phase 3)

**Document ID:** KNOWN-ISSUES-VISION-001  
**Target:** Phase 3 Vision Subsystem (`aegiscr.vision`)  
**Status:** ACTIVE AUDIT

---

## 1. Summary of Identified Visual Edge Cases

| Issue ID | Component | Severity | Description | Mitigation Strategy |
|---|---|---|---|---|
| **VIS-001** | `TowerHPReader` | Low | Undamaged King towers do not render HP bars until first hit; red roof tiles can bleed into HSV mask. | Left-anchor check verifies dark level badge box on left edge before reading fill fraction; falls back to 100% when undamaged. |
| **VIS-002** | `CardReader` | Low | In uncharged state (insufficient elixir), hand card icons are rendered in grayscale by the game client. | Multi-scale template matching runs both RGB and grayscale templates; saturation threshold ($S \ge 42$) marks `is_available=False`. |
| **VIS-003** | `ElixirReader` | Medium | Post-match victory/defeat screens occasionally render small magenta gem icons. | ScreenState classifier checks that at least 2 king towers are present and hand has valid cards before accepting elixir value. |
| **VIS-004** | `YOLO11sDetector` | Low | Stationary Princess Tower roof archers can produce false positive troop detections on empty arena. | Fixed-coordinate Euclidean distance suppression ($R \le 28$ px) around tower anchors $(121, 274)$ and $(476, 274)$. |
| **VIS-005** | `ArenaByteTracker` | Medium | Swarm units crossing bridges under heavy spell particle effects (e.g. Poison, Fireball) suffer temporary confidence drops. | ByteTrack Stage 2 low-confidence matching maintains tracks down to $\tau = 0.25$; tracks kept alive for 10 frames before pruning. |
| **VIS-006** | `YOLO11sDetector` | Low | Perspective projection at extreme arena top (enemy backline $y \ge 30$) exhibits vertical compression. | `BoardWarp` perspective calibration accounts for non-linear vertical screen-to-tile transformation. |

---

## 2. Operational Limits

1. **Resolution Bounds:** Optimized for $576 \times 1280$ (native MuMu 2.22) and $1080 \times 1920$ (1.78 aspect ratio). Resizing to non-standard resolutions (e.g. square 1:1) will degrade card template correlation scores below the 0.28 threshold.
2. **Extreme FPS Drops:** If the capture buffer drops below 5 FPS, the tracker's linear velocity extrapolation error exceeds the 3.5 tile gating threshold, causing potential track re-identification. The `AtomicTripleBuffer` monitors frame age and drops stale frames to prevent this.
3. **Emulator Disconnection:** If scrcpy or the emulator terminates, `RecordedMatchSource` or `ScrcpyStreamBridge` returns `None`, causing `VisionPipeline` to return the previous valid state with an `UNKNOWN` screen state flag.
