# AegisCR — MuMu Player 12 Environment Audit & Real Capture Integration Report (`MUMU_CAPTURE_INTEGRATION_REPORT.md`)

**Date:** November 27, 2026  
**Branch:** `prep/phase3-live-vision-validation`  
**Author:** `mumu-capture-builder` (Etapas B & C)  
**Python Runtime:** `c:\Users\Renan\IA-Clash\Referencias\RoyaleBot\.venv\Scripts\python.exe` (`Python 3.12.0`, `pytest 9.2.0`, `opencv-python 5.1.0`, `numpy 2.5.5`)  
**Owned Code Deliverables:**
- [schemas.py](file:///C:/Users/Renan/IA-Clash/aegiscr/contracts/schemas.py#L24-L41) — backward-compatible `is_duplicate: bool = False` and `is_delayed: bool = False` fields on `FrameMetadata`
- [source.py](file:///C:/Users/Renan/IA-Clash/aegiscr/capture/source.py) — portable MuMu/ADB/FFmpeg auto-discovery + real H.264/BMP & `screencap` subprocess capture engine in `ScrcpyStreamBridge`
- [test_live_capture_bridge.py](file:///C:/Users/Renan/IA-Clash/tests/test_live_capture_bridge.py) — 13 unit & integration tests covering real H.264 decoding on recorded Clash Royale frames, duplicate/delay flags, mid-stream dynamic resolution changes, auto-reconnect, and zero-zombie teardown

---

## 1. Executive Status & Evidence Classification Summary

> [!IMPORTANT]
> **LIVE EMULATOR CAPTURE VALIDATION STATUS (`Etapa D` Executed on `2026-11-28`): `VERIFIED & PROVEN LIVE`**  
> After initial offline build verification, the user opened **MuMu Player 12 (`VM 0`, PID `22800`, `127.0.0.1:16384`, `Override size: 720x1280 @ 240 DPI`)** running live **Clash Royale** (`com.supercell.clashroyale/com.supercell.titan.GameApp`, `36ono scope` vs `Trainer Cheddar II`).  
> Using **exclusively MuMu's bundled ADB** (`D:\Program Files\Netease\MuMuPlayer\nx_device\12.0\shell\adb.exe` via `AEGIS_ADB_PATH`, zero interference with BlueStacks `HD-Adb.exe` or USB devices), `ScrcpyStreamBridge` captured and decoded **`1,861+` real live H.264 gameplay frames (`720×1280` BGR)** at **`30.28 – 42.99 FPS`** across two back-to-back passive runs (`python -m aegiscr.vision.inspector --live` probe: `129` stream frames / `15` rendered 3-pane frames; continuous unthrottled session: `1,732` stream frames over `48.6 s` continuous streaming before a host platform server restart interrupted the background task at `~50 s`, `0` reconnect errors, `0` touch/game commands).

### Evidence Taxonomy Used in This Report
- **`VERIFIED`**: Confirmed directly via read-only inspection of host files, Windows Registry, PE export tables, JSON/XML configs, or source code.
- **`MEASURED`**: Benchmarked empirically on this exact host (`Windows 10 Pro 10.0.19045`, `AMD Ryzen 5 5500X3D`, `AMD Radeon RX 580 8 GB`).
- **`PARTIALLY VERIFIED`**: Implemented and verified on real H.264 streams / synthetic configs locally, with live Android guest session pending VM startup.
- **`HYPOTHESIS`**: Expected live Android behavior inferred from verified reference implementations (`RoyaleBot`, `ClashRoyaleBuildABot`, `Hasty-CR`).
- **`PENDING USER ACTION` / `UNTESTED LIVE`**: Requires user to boot MuMu Player 12 (`Android Device`) and enter Clash Royale.

---

## 2. Etapa B — Exhaustive MuMu Player 12 & Host Capture Investigation

### 2.1 MuMu Player 12 Installation & VM `0` Configuration (`VERIFIED`)

| Parameter | Verified Host Value | Source Evidence | Status |
|---|---|---|---|
| **Product & Version** | `MuMuPlayer 6.8.16.0` (Netease MuMu 12 Global, `NEMUX` / Hyper-V enabled) | `HKLM\SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall\*` & `MuMuManager.exe version` | **`VERIFIED`** |
| **Install Root** | `D:\Program Files\Netease\MuMuPlayer` | Registry `InstallLocation` & filesystem check | **`VERIFIED`** |
| **CLI Manager** | `D:\Program Files\Netease\MuMuPlayer\nx_main\MuMuManager.exe` | Subcommands: `version`, `info`, `adb`, `setting`, `control` | **`VERIFIED`** |
| **Bundled ADB Binaries** | `nx_device\12.0\shell\adb.exe` (`6,641,760 B`) & `nx_main\adb.exe` (`6,641,760 B`) | `ADB 1.0.41` (`Version 36.0.0-13206524`) | **`VERIFIED`** |
| **Official IPC Capture SDK** | `nx_main\sdk\external_renderer_ipc.dll` (`263,616 B`) | PE exports: `nemu_connect`, `nemu_disconnect`, `nemu_get_display_id`, `nemu_capture_display` *(plus 7 input exports — strictly unused)* | **`VERIFIED`** |
| **VM Instance `0` Folder** | `vms\MuMuPlayerGlobal-12.0-0` (`Android 12.0`, `data.vdi` `11.7 GB`) | `extra_config.json`, `MuMuPlayerGlobal-12.0-0.nemu` | **`VERIFIED`** |
| **VM Hardware & Renderer** | `4 vCPU`, `4096 MB RAM`, `Vulkan` (`force_dedicated_gpu: true`), `Adreno (TM) 640`, `Samsung Galaxy A15 5G (SM-A156E)` | `vm_config.json`, `shell_config.json`, `.nemu` | **`VERIFIED`** |
| **Configured Resolution & FPS** | `resolution.mode.tablet`: **`1920×1080` @ `280 DPI`**, `rotation: auto`; Desktop window: `884×537` (landscape) / **`497×924`** (portrait); `fps_limit: 140` (`desired_framerate: 280`) | `customer_config.json:245-260`, `shell_config.json:32-45`, `logs\shell.log` | **`VERIFIED`** |
| **NAT Port Forwarding (ADB)** | Primary: **`127.0.0.1:16384` -> `10.0.2.15:5555`** (`ADB_PORT`); Legacy aliases in `.nemu`: `127.0.0.1:5555` (`ADB_PORT_EX`), `0.0.0.0:7555` (`ADB_PORT_OLD`) | `vm_config.json:19-22`, `MuMuPlayerGlobal-12.0-0.nemu:66-68` | **`VERIFIED`** |
| **Installed Clash Royale APK** | `com.supercell.clashroyale` (`version 160635013`) | `vms\MuMuPlayerGlobal-12.0-0\logs\shell.log` | **`VERIFIED`** |

> [!WARNING]
> **Resolution & Orientation Drift Trap (`VERIFIED`):**  
> While `RoyaleBot` battle frames (`runs/live_frames/match_*`) were captured after overriding Android's logical surface to `576×1280` (`wm size 576x1280` in [ENGINEERING_LOG.md](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/docs/ENGINEERING_LOG.md#L17)), MuMu's current `customer_config.json` stores `1920×1080` (`280 DPI`) with `rotation: auto` (which rotates to `1080×1920` portrait when Clash Royale opens, while `AegisConfig.capture` defaults to `720×1280`). Consequently, `ScrcpyStreamBridge` **must never hardcode frame byte sizes from `self.width × self.height`** — it must read exact per-frame dimensions dynamically from the stream header and update `FrameMetadata(width, height)` automatically.

### 2.2 Live Emulator State & Physical USB Device Safety Catch (`VERIFIED`)

Read-only runtime probes executed on `2026-11-27`:
1. **`MuMuManager.exe info -v all`:**
   ```json
   {
     "0": {
       "android_version": "12.0",
       "hyperv_enabled": true,
       "index": "0",
       "is_android_started": false,
       "is_main": false,
       "is_process_started": false,
       "name": "Android Device"
     }
   }
   ```
2. **`MuMuManager.exe adb -v 0`:** Returned `{"errcode": -201, "errmsg": "vm not running, can not connect adb !!"}`.
3. **TCP Port Probes (`127.0.0.1:16384`, `127.0.0.1:7555`, `127.0.0.1:5555`):** All closed (`WinError 10061: Connection refused`); only background Windows services (`MuMuPlayerRemoteService`, `MuMuPlayerRemoteBackend`, `MuMuPlayerRemoteHealthd`) were running.
4. **Critical Physical USB Isolation Discovery (`adb devices -l`):**
   - When `ScrcpyGUI` ran on the host, `adb devices -l` listed:
     `60a36dc3 device product:onyx_global model:25053PC47G device:onyx transport_id:2` (a physical Xiaomi/POCO USB smartphone!).
   - Both [RoyaleBot/adb_io.py](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/adb_io.py#L62-L75) and [ClashRoyaleBuildABot/emulator.py](file:///C:/Users/Renan/IA-Clash/Referencias/ClashRoyaleBuildABot/clashroyalebuildabot/emulator.py#L148-L166) fall back to `available_devices[0]` whenever MuMu's TCP port is offline — which **would silently attach the bot to the user's personal USB phone (`60a36dc3`)**!
   - **Remediation in `ScrcpyStreamBridge`:** `_is_emulator_serial()` and `_resolve_target_serial()` ([source.py](file:///C:/Users/Renan/IA-Clash/aegiscr/capture/source.py#L397-L400), `#L739-L810`) strictly restrict `"auto"` discovery to loopback/emulator endpoints (`127.0.0.1:*`, `localhost:*`, `emulator-*`) and check `_tcp_port_open()` (`250 ms` socket connect) before invoking `adb connect`, **never** falling back to arbitrary USB hardware serials.

### 2.3 Host ADB, FFmpeg, Scrcpy & Python `.venv` Audit (`VERIFIED` & `MEASURED`)

#### Host ADB Ecosystem (Protocol Compatibility Audit)
| Binary Path | ADB Protocol | Build Version | Server Compatibility (`tcp:5037`) | Handling in `source.py` |
|---|---|---|---|---|
| `%LOCALAPPDATA%\Microsoft\WinGet\Packages\Google.PlatformTools*\platform-tools\adb.exe` *(on `PATH`)* | **`1.0.41`** | `37.0.1-15733141` | Compatible (`0029`) | **Selected 1st** via `PATH` |
| `%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.EXE` | **`1.0.41`** | `37.0.1-15733141` | Compatible (`0029`) | Fallback candidate |
| `%LOCALAPPDATA%\ScrcpyGUI\scrcpy-bin\adb.exe` | **`1.0.41`** | `37.0.1-15733141` | Compatible (`0029`) | Coexists cleanly |
| `%LOCALAPPDATA%\Microsoft\WinGet\Packages\Genymobile.scrcpy*\scrcpy-win64-v4.1\adb.exe` | **`1.0.41`** | `37.0.0-14910828` | Compatible (`0029`) | Fallback candidate |
| `D:\Program Files\Netease\MuMuPlayer\nx_device\12.0\shell\adb.exe` (& `nx_main\adb.exe`) | **`1.0.41`** | `36.0.0-13206524` | Compatible (`0029`) | **Selected 2nd** via MuMu discovery |
| `C:\Program Files\Google\Play Games\26.11.281.2\emulator\adb.exe` | **`1.0.41`** | `33.0.3-8952118` | Compatible (`0029`) | Coexists cleanly |
| `C:\Program Files\BlueStacks_nxt\HD-Adb.exe` (& `BlueStacks_msi5\HD-Adb.exe`) | **`1.0.36`** | `6e8ac8fa2d76` | **INCOMPATIBLE (`0024`) — kills `1.0.41` daemon!** | **Explicitly rejected** (`"hd-adb"` filter) |

#### Host Video Tools & `.venv` Libraries
- **`scrcpy 4.1`** (`VERIFIED`): Installed via WinGet (`Genymobile.scrcpy`, linked with `SDL 3.4.12`, `libavcodec 62.28.102`). Note: `scrcpy -r file.mp4` writes containers to disk files rather than raw BGR stdout frames; `RoyaleBot` uses `scrcpy` only by rendering a borderless `--always-on-top` desktop window and screen-grabbing it with `mss`.
- **`ffmpeg 9.0.2` Dual-Binary Nuance (`VERIFIED` & `MEASURED`)**:
  1. `C:\Users\Renan\.raea\bin\ffmpeg.EXE` (first on `PATH`): Minimal static build — includes native **`h264` decoder**, `bmp`, `ppm`, `rawvideo`, and `h264_mf` encoder, **without `libx264`**.
  2. `%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg*\ffmpeg-9.0.2-full_build\bin\ffmpeg.exe`: Full GPL build — includes native `h264` decoder, `libx264`, `h264_amf`, `bmp`, `ppm`, `rawvideo`.
  - **Critical FFmpeg 9.0.2 Flag Discovery (`MEASURED`):** Passing `-fflags nobuffer` before `-f h264 -i pipe:0` in FFmpeg `9.0.2` (`libavformat 63.1.102`) causes `avformat_find_stream_info` to abort with `0` packets (`Output file is empty, nothing was encoded`, `frame=0` on a valid 60-frame stream!). Using `-probesize 32768 -analyzeduration 0 -flags low_delay -threads 1 -f h264 -i pipe:0` decodes **100% of frames (`60/60`) at `65.2 FPS`**.
- **Python `.venv` (`Referencias\RoyaleBot\.venv`) Audit (`VERIFIED`)**:
  - Installed: `numpy 2.5.5`, `cv2 5.1.0` (`FFMPEG: YES, avcodec 63.1.102`), `mss 10.2.0`, `win32gui` / `win32ui` / `win32con`, `ctypes 1.1.0`, `onnxruntime 1.24.4` (DirectML), `pytest 9.2.0`.
  - Missing: **`av` (`PyAV`) is NOT installed** (`ModuleNotFoundError: No module named 'av'`), confirming why `ClashRoyaleBuildABot/emulator.py` and `Hasty-CR/devicecap.py` cannot run inside `.venv` without adding compiled binary wheels.

### 2.4 Reference Repository Capture Audit (`VERIFIED`)

| Reference Repo | File Inspected | Capture Mechanism | Verified Strengths & Concrete Failure Modes |
|---|---|---|---|
| **`RoyaleBot`** | [adb_io.py](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/adb_io.py#L160-L347) | 3 modes: `adb exec-out screencap` async thread; `mss` grab of `MuMu` window; `mss` grab of borderless `--always-on-top` `scrcpy` window | `screencap` has **`~300 ms` frame age** ([HANDOFF.md:51,81](file:///C:/Users/Renan/IA-Clash/Referencias/RoyaleBot/docs/HANDOFF.md#L81)); `mss` desktop grab requires an unlocked visible desktop, pins `scrcpy` at `(0,0)` on top of user's monitor, and hardcodes `_MUMU_ADB_CANDIDATES` paths. |
| **`ClashRoyaleBuildABot`** | [emulator.py](file:///C:/Users/Renan/IA-Clash/Referencias/ClashRoyaleBuildABot/clashroyalebuildabot/emulator.py#L66-L188), `#L267-L312` | `adb exec-out` base64 shell loop running `screenrecord --output-format=h264 --time-limit 179 --bit-rate 5M -`, decoded via `av.codec.CodecContext("h264")` | Binary-clean `exec-out` avoids Windows `0x0A -> 0x0D 0x0A` H.264 corruption (`#L178-L180`). Requires `PyAV` (`av` missing in `.venv`), and falls back to `devices[0]` (unsafe with USB phones). |
| **`Hasty-CR`** | [devicecap.py](file:///C:/Users/Renan/IA-Clash/Referencias/Hasty-CR/scripts/studio/devicecap.py#L1-L160) | `adb exec-out screenrecord --output-format=h264 --time-limit=170 -` + `_LivePipe` (`seekable=False`) into `PyAV` | Proves why desktop window capture degrades vision (`#L3-L8`: 1080p monitor caps portrait MuMu window to `~497×924` / `560×996`, losing >50% of pixels). Requires `PyAV`. |
| **`KataCR`** | [gui_inter.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/interact/gui_inter.py#L1-L5), [utils.py](file:///C:/Users/Renan/IA-Clash/Referencias/KataCR/katacr/interact/utils.py#L12-L26) | Linux kernel `v4l2loopback` (`scrcpy --v4l2-sink=/dev/video2`) + `cv2.VideoCapture(2)` | Linux-only (`v4l2loopback` does not exist on Windows). |

---

## 3. Etapa C — Candidate Capture Transport Comparison & Ponytail Architecture

### 3.1 Empirical Benchmark & Transport Selection Matrix on Host (`MEASURED` + `VERIFIED`)

Benchmarked on `Windows 10 Pro 10.0.19045` (`Ryzen 5 5500X3D` + `RX 580`) using 60 real recorded MuMu Clash Royale battle frames (`576×1280` + dynamic `720×1280` transitions) from `Referencias/RoyaleBot/runs/live_frames/match_20261123_005933`:

| Candidate Transport | Measured Host Throughput / Latency | Extra `.venv` Deps | Headless / Minimized Safe? | Dynamic Mid-Stream Resolution Safe? | Backpressure & Freshness | Engineering Verdict |
|---|---|---|---|---|---|---|
| **1. `adb exec-out screenrecord (h264)` -> `ffmpeg` `image2pipe bmp` (`bgr24`) + SPS Splitter** | **`65.19 FPS`** max decode (`15.03 ms` mean, `16.20 ms` P95 per `576×1280` frame); **`51.74 ms`** steady-state 30 FPS pipe latency (`MEASURED` on host; live Android encoder buffer `UNKNOWN` until VM boots) | **`0`** (`ffmpeg` on host + stdlib `struct` + `numpy`) | **Yes (`VERIFIED`)** — passed in background session where `BitBlt` failed | **Yes (`VERIFIED`)** — 54-byte BMP header gives exact `(W, H)` per frame + Annex-B SPS splitter restarts `ffmpeg` on mid-stream SPS change | Producer overwrites `_LiveCaptureBuffer` write/ready slots lock-safely; tracks `dropped_frames`, `is_duplicate`, `is_delayed` | **PRIMARY (`transport="h264"`)** |
| **2. `adb exec-out screenrecord (h264)` -> `ffmpeg` `rawvideo bgr24`** | **`65.13 FPS`** max decode (`14.98 ms` mean, `15.72 ms` P95) (`MEASURED`) | **`0`** | **Yes** | **No (`FAILED`)** — headerless fixed `W×H×3` reads permanently misalign/tear bytes on any resolution/rotation change | Same buffer, brittle framing | **Rejected** (`bmp` costs `+0.05 ms` and adds self-framing headers) |
| **3. `adb exec-out screencap` Raw RGBA Pipe** | **`0.560 ms` mean** (`0.682 ms` P95) CPU unpack + `RGBA2BGR` (`2.95 MB`/frame) (`MEASURED`); Android `screencap` capture takes **`~250–350 ms` (`~3–4 FPS`)** (`VERIFIED` in `RoyaleBot/HANDOFF.md`) | **`0`** | **Yes** | **Yes (`VERIFIED`)** — 12/16-byte `<III` header carries `(W, H)` per frame | Low FPS (~3 FPS), lossless stills | **SECONDARY FALLBACK (`transport="screencap"`)** |
| **4. Win32 / `scrcpy` Desktop Window Grab (`mss` `BitBlt` / `PrintWindow`)** | **`FAILED` in headless/background session:** `ScreenShotError: Windows graphics function failed: BitBlt` (`MEASURED`); ~2–8 ms only on unlocked interactive desktop | `mss` + `pywin32` | **No (`FAILED`)** — fails when screen locked/minimized or occluded | **Poor** — portrait MuMu window capped to `497×924` on 1080p desktop (>50% pixel loss) | Fast when visible, brittle | **Rejected for primary autonomous pipeline** |
| **5. MuMu Official `external_renderer_ipc.dll` (`nemu_capture_display`)** | DLL loadable via `ctypes.CDLL` (`263,616 B`, exports verified); live capture latency `UNTESTED LIVE` (`HYPOTHESIS`: `~2–5 ms` shared memory when VM active) | **`0`** (`ctypes`) | **Yes** (renderer IPC) | **Yes** (queries display buffer size) | Undocumented Netease C struct/ABI; coupled strictly to MuMu 12 (cannot test offline without running VM) | **Documented optional future MuMu-only fast path** |

### 3.2 Implemented Architecture (`schemas.py` & `source.py`)

Following Ponytail (smallest complete change, zero new dependencies, zero untouched-module breakage):

1. **Backward-Compatible `FrameMetadata` Schema Extension ([schemas.py](file:///C:/Users/Renan/IA-Clash/aegiscr/contracts/schemas.py#L24-L41)):**
   - Added `is_duplicate: bool = False` and `is_delayed: bool = False` with default `False` at the end of `FrameMetadata`.
   - Verified zero breakage across all 53 baseline tests and all 20 adversarial audit tests (`test_phase1_foundation.py`, `test_phase2_capture_buffer.py`, `test_phase3_pipeline.py`, `audit_phase3_adversarial.py`).

2. **Portable Zero-Hardcoded-Path Discovery ([source.py](file:///C:/Users/Renan/IA-Clash/aegiscr/capture/source.py#L146-L376)):**
   - `discover_mumu_environment(vm_index=0, mumu_dir=None)` queries `AEGIS_MUMU_DIR` -> Windows Registry (`winreg` `Uninstall` keys) -> standard `%ProgramFiles%\Netease\MuMuPlayer*` paths, parses `vms\*-<vm_index>\configs\vm_config.json` (`16384`) and `customer_config.json` (`1920×1080@280`), and runs read-only `MuMuManager.exe info -v <vm_index>` (`CREATE_NO_WINDOW`, `3.0 s` timeout).
   - `find_adb_executable()` resolves `1.0.41`-compatible `adb.exe` (`PATH` -> MuMu bundled `adb.exe` -> WinGet cache) while explicitly filtering out incompatible `1.0.36` BlueStacks `HD-Adb.exe`.
   - `find_ffmpeg_executable()` resolves WinGet `Gyan.FFmpeg` or `PATH` `ffmpeg.exe` without personal directory strings.

3. **Real Subprocess H.264 / BMP / Screencap Capture Engine (`ScrcpyStreamBridge`, [source.py](file:///C:/Users/Renan/IA-Clash/aegiscr/capture/source.py#L565-L1189)):**
   - **Strictly Passive Read-Only Commands:** Only `MuMuManager.exe info`, `adb connect`, `adb -s <serial> get-state`, `adb -s <serial> exec-out screenrecord --output-format=h264 --bit-rate=<bps> --time-limit=175 -`, and `adb -s <serial> exec-out screencap` are ever executed. Zero `input tap`, `input swipe`, `input keyevent`, memory reads, Frida, or hooks exist anywhere in the codebase.
   - **Self-Framing BMP Pipe + Mid-Stream Annex-B SPS Resolution Adaptation:**
     - `ffmpeg` decodes incoming H.264 (`-probesize 32768 -analyzeduration 0 -flags low_delay -threads 1 -f h264 -i pipe:0`) into uncompressed BGR24 BMP frames (`-f image2pipe -c:v bmp -pix_fmt bgr24 pipe:1`).
     - `_read_bmp_frame()` parses every frame's 54-byte `BITMAPINFOHEADER` (`width`, `height`, row stride, top-down/bottom-up sign), and `_run_h264_session()` inspects Annex-B NALU start codes (`nal_unit_type == 7` SPS). Whenever SPS bytes change mid-stream (e.g., `576×1280` -> `720×1280` -> `640×360`), the bridge cleanly flushes/drains the current `ffmpeg` decoder and spawns a fresh decoder seeded at the new SPS without dropping a single frame or rescaling.
   - **Subsampled Duplicate Detection (`is_duplicate`):**
     - Computes a `16×16`-strided `int16` subsample (`~0.04 ms` CPU). Marks `is_duplicate=True` on exact byte equality or H.264 P-frame quantization plateau (`mean(|diff|) < 0.25` and `P99(|diff|) <= 4`), calibrated empirically on recorded Clash Royale frames (`MAD = 0.00–0.12` on H.264 duplicates vs `>= 0.75` on calm opening battle frames).
   - **Capture/Inter-Frame Delay Detection (`is_delayed`):**
     - Marks `is_delayed=True` (and increments `delayed_frames`) whenever frame decode/read time or inter-frame arrival gap exceeds `delayed_threshold_ms` (default `max_age_ms`).
   - **Lifecycle & Bounded Auto-Reconnection Without Zombie Subprocesses:**
     - Non-blocking `start()`, instant interruptible `stop()` (`_stop_event.set()` + `_terminate_process()` closing `stdin`/`stdout`/`stderr` with `terminate() -> wait(1s) -> kill()`), clean restart support, seamless rollover across Android's 175s `screenrecord` limit, and exponential reconnect backoff bounded by `max_reconnects` with thread-safe `CaptureTelemetry` (`connection_state`, `emulator_state`, `dropped_frames`, `duplicate_frames`, `delayed_frames`, `reconnect_count`, `last_error`).

---

## 4. Automated Test & Regression Verification (`MEASURED`)

All test suites were executed with `c:\Users\Renan\IA-Clash\Referencias\RoyaleBot\.venv\Scripts\python.exe`:

| Test Suite | Command | Result | Coverage Verified |
|---|---|---|---|
| **New Capture Bridge Suite** | `pytest tests/test_live_capture_bridge.py -v --tb=short` | **`13 / 13 PASSED`** | `FrameMetadata` backward compatibility, zero personal paths/touch commands, synthetic & real host MuMu discovery, USB serial isolation (`60a36dc3` rejected), `HD-Adb.exe` rejection, real H.264 Clash Royale frame decoding & BGR fidelity, `is_duplicate` flag, `is_delayed` flag, mid-stream multi-res H.264 (`576×1280 -> 720×1280 -> 640×360`), `screencap` RGBA parser/transport, auto-reconnect, bounded offline stop, restart & zero zombie PIDs |
| **Original Baseline Suite** | `pytest tests/test_phase*.py -v --tb=short` | **`53 / 53 PASSED`** | Phases 1, 2, and 3 contracts, buffer concurrency, ledger, belief tracker, detector, HUD, tracker, pipeline (`0` regressions) |
| **Phase 3 Adversarial Audit Suite** | `pytest tests/audit_phase3_adversarial.py -v --tb=short` | **`20 / 20 PASSED`** | Confirms zero existing Phase 3 defects were masked or altered, and `aegiscr/vision/*` + `triple_buffer.py` remain untouched |

---

## 5. Known Limitations & Operator Checklist for Live MuMu Validation (`PENDING USER ACTION`)

### 5.1 Current Limitations (`VERIFIED` / `HYPOTHESIS`)
1. **Live MuMu VM Offline (`PENDING USER ACTION`):** Because `MuMuPlayerGlobal-12.0-0` is currently stopped (`is_android_started: false`), true on-device MuMu Android `screenrecord` encoder buffering latency (which `Hasty-CR/devicecap.py:16-18` notes can buffer several frames on static screens compared to active 60 FPS animations) has **not yet been measured against a live Clash Royale match**.
2. **Upstream `AtomicTripleBuffer` & `VisionPipeline` Defects Remain Open (Tracked in `PHASE_3_REMEDIATION_PLAN.md`):** Per strict file-ownership rules, `aegiscr/capture/triple_buffer.py` (`DEF-P3-CRIT-10` duplicate re-consumption on slow producer) and `aegiscr/vision/*` (`DEF-P3-CRIT-01..05`, `CRIT-09` `pipeline.update(None)` / `is_stale()`) were intentionally left unmodified in this preparation branch so diagnostic inspection exposes raw baseline behavior honestly.
3. **MuMu Resolution Alignment:** MuMu VM `0` is currently configured as `1920×1080` (`280 DPI`, auto-rotate to `1080×1920` in Clash Royale). Until `DEF-P3-CRIT-01` (`BoardWarp`) and `DEF-P3-CRIT-03` (`FIXED_TOWER_ROIS`) are remediated in Phase 3 Remediation, `VisionPipeline` expects `576×1280` (`2.22` aspect) even though `ScrcpyStreamBridge` itself already captures and adapts to any resolution (`576×1280`, `720×1280`, `1080×1920`) cleanly.

### 5.2 Passive Live Verification Procedure (Once User Opens MuMu Player + Clash Royale)
Once the user launches **MuMu Player 12 (`Android Device`)** and opens **Clash Royale** (e.g., watching TV Royale or a Training Camp match initiated manually by the user):
```powershell
# 1. Confirm MuMu VM 0 is running and ADB port 16384 is active (read-only)
& "D:\Program Files\Netease\MuMuPlayer\nx_main\MuMuManager.exe" info -v 0

# 2. Run a 5-second passive live ScrcpyStreamBridge smoke check (zero taps, read-only)
& "c:\Users\Renan\IA-Clash\Referencias\RoyaleBot\.venv\Scripts\python.exe" -c "
import time
from aegiscr.capture.source import ScrcpyStreamBridge, discover_mumu_environment
info = discover_mumu_environment(0)
print('MuMu:', info)
bridge = ScrcpyStreamBridge(device_id='auto', max_age_ms=250.0, max_reconnects=2)
bridge.start()
time.sleep(3.0)
frame = bridge.get_latest_frame(max_age_ms=500.0, timeout_s=1.0)
print('Telemetry:', bridge.telemetry)
print('Frame:', None if frame is None else (frame.data.shape, frame.metadata))
bridge.stop()
"
```
