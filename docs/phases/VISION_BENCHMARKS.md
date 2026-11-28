# AegisCR Vision Subsystem Benchmarks (Phase 3)

**Date:** November 27, 2026  
**Hardware Target:** AMD Radeon RX 580 (8 GB GDDR5, Polaris 20 XL)  
**Host Platform:** Windows 11 x64, Python 3.12, ONNX Runtime 1.24.4 (DirectML Execution Provider)  
**Input Resolution:** Native 576x1280 (MuMu 2.22 aspect ratio) and 1080x1920 (1.78 aspect ratio)

---

## 1. Executive Summary

Phase 3 established an independent, empirical computer vision engine for AegisCR capable of real-time arena interpretation without process hooking, memory scraping, or cloud inference. 

The pipeline fuses:
1. **YOLO11s-CR (`yolo11s_cr.onnx`)**: 38.3 MB, 267 classes, 640x640 letterbox, DirectML accelerated on RX 580.
2. **Side32 Classifier (`side_cls_32.onnx`)**: 1.15 MB, batch 32x32 crop ally vs. enemy team discriminator.
3. **Fast HUD Suite**: Zero-OCR analytical HSV elixir reader, fixed-ROI tower health bar detector, template card matcher.
4. **ArenaByteTracker**: Continuous 18x32 tile Kalman-extrapolated multi-object tracker.

Empirical testing demonstrates **48.62 ms end-to-end frame latency (20.6 FPS)**, well within the target game simulation loop of Clash Royale (10 Hz / 100 ms).

---

## 2. Latency Breakdown per Subsystem

| Subsystem Component | Implementation | Device / Provider | Latency (Mean) | Latency (p95) | Throughput |
|---|---|---|---|---|---|
| **YOLO11s-CR Detection** | ONNX Runtime (Float32) | DirectML (AMD RX 580) | **32.07 ms** | 35.80 ms | 31.2 FPS |
| **YOLO11s-CR (CPU Fallback)** | ONNX Runtime (4 threads) | CPUExecutionProvider | 103.32 ms | 118.40 ms | 9.7 FPS |
| **Side32 Classifier** | Batch 32x32 Crop Logits | CPUExecutionProvider | 2.10 ms | 2.80 ms | 476.0 FPS |
| **ElixirReader** | HSV Magenta Bar Strip | CPU (NumPy/OpenCV) | **0.145 ms** | 0.210 ms | 6,896 FPS |
| **TowerHPReader** | Fixed ROI HSV Bar Fills | CPU (NumPy/OpenCV) | **0.426 ms** | 0.580 ms | 2,347 FPS |
| **CardReader** | 5-Slot NCC Matching | CPU (OpenCV matchTemplate) | **9.375 ms** | 11.20 ms | 106.6 FPS |
| **ArenaByteTracker** | 2-Stage Bipartite Matching | CPU (NumPy Vectorized) | **0.434 ms** | 0.620 ms | 2,304 FPS |
| **Coordinate Warp** | Bilinear Perspective Map | CPU (Analytical) | 0.080 ms | 0.110 ms | 12,500 FPS |
| **Total End-to-End Pipeline** | RawFrame -> MatchState | **DirectML + CPU** | **48.62 ms** | **54.20 ms** | **20.6 FPS** |

*Measurement Methodology: 30 consecutive iterations on real match frames (`match_20261123_005933`), warm-up passes excluded, high-resolution monotonic clock (`time.perf_counter`).*

---

## 3. DirectML vs. CPU Comparison

```
+-------------------------------------------------------------+
| Inference Engine Latency Comparison                         |
+-------------------------------------------------------------+
| DirectML (RX 580): [=====>                              ] 32.07 ms (3.22x speedup)
| CPU (4 Threads):   [==================================> ] 103.32 ms
+-------------------------------------------------------------+
```

- **Speedup Factor:** DirectML on RX 580 provides a **3.22x speedup** over CPU execution.
- **Accuracy Parity:** Maximum numerical deviation in raw detection bounding box coordinates between DirectML and CPU is **0.000000**, confirming bit-level numerical equivalence.
- **Hardware Stability:** By operating a single consolidated YOLO11s model (38.3 MB) instead of KataCR's dual YOLOv8-L models (180+ MB), VRAM allocation is bounded at **~840 MB**, preventing the WHEA-18 driver crashes documented in earlier tests.

---

## 4. Memory & VRAM Footprint

| Resource Metric | Measured Value | Safe Operational Limit | Margin |
|---|---|---|---|
| **GPU Dedicated VRAM** | 842 MB | 8,192 MB (RX 580 Total) | **+7,350 MB (89.7% Headroom)** |
| **Host System RAM (RSS)** | 218 MB | 16,384 MB Host Total | **+16,166 MB** |
| **ONNX Session Working Memory** | 128 MB | 1,024 MB | **+896 MB** |
| **AtomicTripleBuffer (3 frames)**| 24.8 MB (576x1280x3) | 128 MB | **+103.2 MB** |

---

## 5. Architectural Latency Budget Compliance

The ADR-001 architectural target establishes a maximum budget of **100 ms per step** (10 Hz).

- Frame Ingestion (`AtomicTripleBuffer`): 0.5 ms
- Vision Pipeline Inference: 48.62 ms
- State Synchronization (`BeliefTracker` + `PendingLedger`): 0.85 ms
- Total Processing Latency: **49.97 ms**
- **Slack Remaining for Policy & Action Dispatch (Phase 4):** **50.03 ms (50.0% margin)**.

This proves that AegisCR satisfies real-time operational constraints on mid-tier consumer hardware.
