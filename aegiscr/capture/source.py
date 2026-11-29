"""Frame capture sources: Synthetic generator, MuMu/ADB live stream bridge, and recorded match replay."""

from __future__ import annotations

import glob
import json
import logging
import os
import shutil
import socket
import struct
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional, Sequence, Union

import cv2
import numpy as np

from aegiscr.capture.triple_buffer import AtomicTripleBuffer
from aegiscr.exceptions import ConfigurationError
from aegiscr.contracts.interfaces import FrameSource
from aegiscr.contracts.schemas import FrameMetadata, RawFrame

logger = logging.getLogger("aegiscr.capture.source")

_NO_WINDOW_FLAGS: int = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
_DEFAULT_MUMU_PORTS: tuple[int, ...] = (16384, 7555, 5555)


@dataclass(slots=True, frozen=True)
class MuMuEnvironmentInfo:
    """Read-only discovery snapshot of MuMu Player 12 installation and VM state."""

    installed: bool
    install_dir: Optional[str] = None
    version: Optional[str] = None
    manager_exe: Optional[str] = None
    bundled_adb_exe: Optional[str] = None
    ipc_dll_path: Optional[str] = None
    vm_index: int = 0
    vm_name: str = "Android Device"
    is_process_started: bool = False
    is_android_started: bool = False
    adb_host: str = "127.0.0.1"
    adb_port: int = 16384
    configured_width: int = 1920
    configured_height: int = 1080
    configured_dpi: int = 280

    @property
    def adb_serial(self) -> str:
        return f"{self.adb_host}:{self.adb_port}"

    @property
    def emulator_state(self) -> str:
        if not self.installed:
            return "not_installed"
        if self.is_android_started:
            return "running"
        if self.is_process_started:
            return "starting"
        return "stopped"


@dataclass(slots=True, frozen=True)
class CaptureTelemetry:
    """Thread-safe snapshot of live capture bridge health and throughput metrics."""

    connection_state: str
    emulator_state: str
    source_name: str
    transport: str
    resolved_device_id: Optional[str]
    width: int
    height: int
    published_frames: int
    consumed_frames: int
    dropped_frames: int
    duplicate_frames: int
    delayed_frames: int
    reconnect_count: int
    current_fps: float
    last_error: str


class _LiveCaptureBuffer(AtomicTripleBuffer):
    """AtomicTripleBuffer extension populating live capture duplicate and delay metadata flags."""

    def publish_frame(
        self,
        image: np.ndarray,
        source_name: str = "capture",
        *,
        is_duplicate: bool = False,
        is_delayed: bool = False,
        monotonic_ns: Optional[int] = None,
        capture_timestamp_s: Optional[float] = None,
    ) -> int:
        now_s = capture_timestamp_s if capture_timestamp_s is not None else time.time()
        now_ns = monotonic_ns if monotonic_ns is not None else time.monotonic_ns()

        with self._lock:
            self._frame_counter += 1
            frame_id = self._frame_counter

            self._fps_window.append(now_s)
            if len(self._fps_window) > 30:
                self._fps_window.pop(0)

            fps = 0.0
            if len(self._fps_window) > 1:
                dt = self._fps_window[-1] - self._fps_window[0]
                if dt > 0:
                    fps = (len(self._fps_window) - 1) / dt

            h, w = image.shape[:2]
            metadata = FrameMetadata(
                frame_id=frame_id,
                capture_timestamp_s=now_s,
                monotonic_ns=now_ns,
                width=w,
                height=h,
                fps_estimate=fps,
                source_name=source_name,
                is_duplicate=is_duplicate,
                is_delayed=is_delayed,
            )

            if self._has_new_ready:
                self._metrics.dropped_frames += 1

            self._slots[self._write_slot_idx] = RawFrame(data=image, metadata=metadata)
            self._write_slot_idx, self._ready_slot_idx = self._ready_slot_idx, self._write_slot_idx

            self._has_new_ready = True
            self._metrics.published_frames += 1
            self._metrics.current_fps = fps

            self._frame_available.notify_all()
            return frame_id


def _find_mumu_install_dir(explicit_dir: Optional[str] = None) -> tuple[Optional[Path], Optional[str]]:
    """Discovers MuMu Player installation folder without hardcoded personal user paths."""
    for candidate in (explicit_dir, os.environ.get("AEGIS_MUMU_DIR"), os.environ.get("MUMU_INSTALL_DIR")):
        if candidate:
            p = Path(candidate)
            if p.exists():
                return p, None

    if sys.platform == "win32":
        try:
            import winreg

            reg_roots = (
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
                (winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\WOW6432Node\Microsoft\Windows\CurrentVersion\Uninstall"),
                (winreg.HKEY_CURRENT_USER, r"SOFTWARE\Microsoft\Windows\CurrentVersion\Uninstall"),
            )
            for hive, subkey in reg_roots:
                try:
                    with winreg.OpenKey(hive, subkey) as root:
                        count = winreg.QueryInfoKey(root)[0]
                        for idx in range(count):
                            try:
                                name = winreg.EnumKey(root, idx)
                                with winreg.OpenKey(root, name) as item:
                                    disp = _reg_str(item, "DisplayName") or ""
                                    loc = _reg_str(item, "InstallLocation") or ""
                                    uninst = _reg_str(item, "UninstallString") or ""
                                    ver = _reg_str(item, "DisplayVersion")
                                    if "mumu" not in disp.lower() and "mumu" not in loc.lower() and "mumu" not in uninst.lower():
                                        continue
                                    if loc and Path(loc).exists():
                                        return Path(loc), ver
                                    if uninst:
                                        cleaned = uninst.strip().strip('"').split('"')[0]
                                        parent = Path(cleaned).parent
                                        if parent.exists():
                                            return parent, ver
                            except OSError:
                                continue
                except OSError:
                    continue
        except ImportError:
            pass

    pf_dirs: list[Path] = []
    for env_key in ("ProgramFiles", "ProgramW6432", "ProgramFiles(x86)"):
        val = os.environ.get(env_key)
        if val:
            pf_dirs.append(Path(val))
    for drive in ("C:", "D:", "E:"):
        pf_dirs.append(Path(f"{drive}\\Program Files"))

    rel_names = ("Netease\\MuMuPlayer", "Netease\\MuMuPlayerGlobal-12.0", "Netease\\MuMuPlayer-12.0")
    for base in pf_dirs:
        for rel in rel_names:
            cand = base / rel
            if cand.exists():
                return cand, None
    return None, None


def _reg_str(key: object, value_name: str) -> Optional[str]:
    try:
        import winreg

        val, _ = winreg.QueryValueEx(key, value_name)  # type: ignore[arg-type]
        return str(val) if val is not None else None
    except OSError:
        return None


def discover_mumu_environment(vm_index: int = 0, mumu_dir: Optional[str] = None) -> MuMuEnvironmentInfo:
    """Queries MuMu installation configs and MuMuManager read-only state for target VM index."""
    install_path, reg_version = _find_mumu_install_dir(mumu_dir)
    default_port = 16384 + 32 * max(0, int(vm_index))
    if install_path is None:
        return MuMuEnvironmentInfo(installed=False, vm_index=vm_index, adb_port=default_port)

    manager = install_path / "nx_main" / "MuMuManager.exe"
    manager_str = str(manager) if manager.exists() else None

    adb_candidates = (
        install_path / "nx_device" / "12.0" / "shell" / "adb.exe",
        install_path / "nx_main" / "adb.exe",
        install_path / "shell" / "adb.exe",
    )
    bundled_adb = next((str(p) for p in adb_candidates if p.exists()), None)

    ipc_dll = install_path / "nx_main" / "sdk" / "external_renderer_ipc.dll"
    ipc_str = str(ipc_dll) if ipc_dll.exists() else None

    adb_host = "127.0.0.1"
    adb_port = default_port
    cfg_w, cfg_h, cfg_dpi = 1920, 1080, 280
    vm_name = "Android Device"

    vms_dir = install_path / "vms"
    if vms_dir.exists():
        vm_folders = sorted(vms_dir.glob(f"*-{vm_index}"))
        if vm_folders:
            cfg_dir = vm_folders[0] / "configs"
            vm_cfg = cfg_dir / "vm_config.json"
            if vm_cfg.exists():
                try:
                    data = json.loads(vm_cfg.read_text(encoding="utf-8"))
                    port_str = (
                        data.get("vm", {})
                        .get("nat", {})
                        .get("port_forward", {})
                        .get("adb", {})
                        .get("host_port")
                    )
                    if port_str and str(port_str).isdigit():
                        adb_port = int(port_str)
                except (OSError, ValueError, TypeError):
                    pass
            cust_cfg = cfg_dir / "customer_config.json"
            if cust_cfg.exists():
                try:
                    cdata = json.loads(cust_cfg.read_text(encoding="utf-8"))
                    res_str = cdata.get("setting", {}).get("resolution", {}).get("current", "")
                    parts = [int(float(x)) for x in str(res_str).split(":") if x]
                    if len(parts) >= 3:
                        cfg_w, cfg_h, cfg_dpi = parts[0], parts[1], parts[2]
                except (OSError, ValueError, TypeError):
                    pass

    is_proc = False
    is_android = False
    if manager_str:
        try:
            res = subprocess.run(
                [manager_str, "info", "-v", str(vm_index)],
                capture_output=True,
                text=True,
                check=False,
                timeout=3.0,
                creationflags=_NO_WINDOW_FLAGS,
            )
            if res.returncode == 0 and res.stdout.strip():
                parsed = json.loads(res.stdout)
                entry = parsed.get(str(vm_index), parsed) if isinstance(parsed, dict) else {}
                if isinstance(entry, dict):
                    is_proc = bool(entry.get("is_process_started", False))
                    is_android = bool(entry.get("is_android_started", False))
                    vm_name = str(entry.get("name", vm_name))
                    if entry.get("adb_host_ip"):
                        adb_host = str(entry["adb_host_ip"])
                    if entry.get("adb_port") and str(entry["adb_port"]).isdigit():
                        adb_port = int(entry["adb_port"])
        except (OSError, subprocess.TimeoutExpired, ValueError):
            pass

    return MuMuEnvironmentInfo(
        installed=True,
        install_dir=str(install_path),
        version=reg_version,
        manager_exe=manager_str,
        bundled_adb_exe=bundled_adb,
        ipc_dll_path=ipc_str,
        vm_index=vm_index,
        vm_name=vm_name,
        is_process_started=is_proc,
        is_android_started=is_android,
        adb_host=adb_host,
        adb_port=adb_port,
        configured_width=cfg_w,
        configured_height=cfg_h,
        configured_dpi=cfg_dpi,
    )


def find_adb_executable(explicit_path: Optional[str] = None, mumu_dir: Optional[str] = None) -> str:
    """Resolves a protocol-compatible (1.0.41) ADB binary without hardcoded user paths."""
    for cand in (explicit_path, os.environ.get("AEGIS_ADB_PATH")):
        if cand and Path(cand).exists():
            return str(cand)

    path_adb = shutil.which("adb")
    if path_adb and "hd-adb" not in Path(path_adb).name.lower():
        return path_adb

    mumu_info = discover_mumu_environment(mumu_dir=mumu_dir)
    if mumu_info.bundled_adb_exe and Path(mumu_info.bundled_adb_exe).exists():
        return mumu_info.bundled_adb_exe

    winget_patterns = (
        r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\Google.PlatformTools*\platform-tools\adb.exe",
        r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\Genymobile.scrcpy*\*\adb.exe",
        r"%LOCALAPPDATA%\Android\Sdk\platform-tools\adb.exe",
    )
    for pat in winget_patterns:
        hits = sorted(glob.glob(os.path.expandvars(pat)))
        if hits:
            return hits[-1]

    return "adb"


def find_ffmpeg_executable(explicit_path: Optional[str] = None) -> str:
    """Resolves ffmpeg binary via explicit override, WinGet package cache, or PATH."""
    for cand in (explicit_path, os.environ.get("AEGIS_FFMPEG_PATH")):
        if cand and Path(cand).exists():
            return str(cand)

    winget_hits = sorted(
        glob.glob(os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg*\*\bin\ffmpeg.exe"))
    )
    if winget_hits:
        return winget_hits[-1]

    exe = shutil.which("ffmpeg")
    return exe if exe else "ffmpeg"


def find_scrcpy_executable(explicit_path: Optional[str] = None) -> Optional[str]:
    """Resolves scrcpy binary via explicit override, PATH, or WinGet package cache."""
    for cand in (explicit_path, os.environ.get("AEGIS_SCRCPY_PATH")):
        if cand and Path(cand).exists():
            return str(cand)

    exe = shutil.which("scrcpy")
    if exe:
        return exe

    hits = sorted(
        glob.glob(os.path.expandvars(r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\Genymobile.scrcpy*\*\scrcpy.exe"))
    )
    return hits[-1] if hits else None


def _parse_bitrate_bps(bit_rate: Union[str, int]) -> int:
    if isinstance(bit_rate, int):
        return max(100_000, bit_rate)
    s = str(bit_rate).strip().lower()
    if s.endswith("m"):
        return max(100_000, int(float(s[:-1]) * 1_000_000))
    if s.endswith("k"):
        return max(100_000, int(float(s[:-1]) * 1_000))
    return max(100_000, int(s))


def _tcp_port_open(host: str, port: int, timeout_s: float = 0.25) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def _is_emulator_serial(serial: str) -> bool:
    s = serial.strip().lower()
    return s.startswith("127.0.0.1:") or s.startswith("localhost:") or s.startswith("emulator-")


def _read_exact(pipe: object, n: int) -> bytes:
    read_fn = getattr(pipe, "read")
    out = bytearray()
    while len(out) < n:
        chunk = read_fn(n - len(out))
        if not chunk:
            return bytes(out)
        out.extend(chunk)
    return bytes(out)


def _read_bmp_frame(pipe: object) -> Optional[np.ndarray]:
    """Reads one self-describing uncompressed BGR24 BMP frame from an ffmpeg image2pipe."""
    hdr = _read_exact(pipe, 54)
    if len(hdr) < 54 or hdr[:2] != b"BM":
        return None
    file_size, _, data_offset = struct.unpack_from("<III", hdr, 2)
    bw, bh = struct.unpack_from("<ii", hdr, 18)
    top_down = bh < 0
    abs_h = abs(bh)
    if bw <= 0 or abs_h <= 0 or file_size <= data_offset or data_offset < 54:
        return None
    extra = data_offset - 54
    if extra > 0:
        skip = _read_exact(pipe, extra)
        if len(skip) < extra:
            return None
    payload_len = file_size - data_offset
    payload = _read_exact(pipe, payload_len)
    if len(payload) < payload_len:
        return None
    row_stride = payload_len // abs_h
    if row_stride < bw * 3:
        return None
    arr2d = np.frombuffer(payload, dtype=np.uint8).reshape((abs_h, row_stride))
    bgr = arr2d[:, : bw * 3].reshape((abs_h, bw, 3))
    return bgr.copy() if top_down else np.ascontiguousarray(bgr[::-1])


def _parse_screencap_bytes(raw: bytes) -> Optional[np.ndarray]:
    """Parses raw Android `adb exec-out screencap` RGBA buffer or PNG stream into BGR."""
    if len(raw) < 16:
        return None
    if raw[:8] == b"\x89PNG\r\n\x1a\n":
        return cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    w, h, _fmt = struct.unpack_from("<III", raw, 0)
    expected = w * h * 4
    if w <= 0 or h <= 0 or len(raw) < expected + 12:
        return None
    header_len = len(raw) - expected
    if header_len not in (12, 16):
        return None
    rgba = np.frombuffer(raw, dtype=np.uint8, offset=header_len, count=expected).reshape((h, w, 4))
    return cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR)


def _find_start_codes(buf: bytes | bytearray, start: int = 0) -> list[tuple[int, int]]:
    """Returns list of (sc_pos, payload_pos) for Annex-B 3-byte or 4-byte NALU start codes."""
    out: list[tuple[int, int]] = []
    idx = start
    limit = len(buf)
    while idx <= limit - 3:
        pos = buf.find(b"\x00\x00\x01", idx)
        if pos < 0:
            break
        if pos > 0 and buf[pos - 1] == 0:
            out.append((pos - 1, pos + 3))
        else:
            out.append((pos, pos + 3))
        idx = pos + 3
    return out


def _terminate_process(proc: Optional[subprocess.Popen]) -> None:
    if proc is None:
        return
    for stream_attr in ("stdin",):
        st = getattr(proc, stream_attr, None)
        if st is not None:
            try:
                st.close()
            except OSError:
                pass
    if proc.poll() is None:
        try:
            proc.terminate()
            proc.wait(timeout=1.0)
        except (OSError, subprocess.TimeoutExpired):
            try:
                proc.kill()
                proc.wait(timeout=1.0)
            except (OSError, subprocess.TimeoutExpired):
                pass
    for stream_attr in ("stdout", "stderr"):
        st = getattr(proc, stream_attr, None)
        if st is not None:
            try:
                st.close()
            except OSError:
                pass


class SyntheticFrameSource(FrameSource):
    """Generates synthetic video frames on a background thread for testing and headless CI."""

    def __init__(
        self,
        target_fps: float = 30.0,
        width: int = 720,
        height: int = 1280,
        max_age_ms: float = 100.0,
    ) -> None:
        self.target_fps = target_fps
        self.width = width
        self.height = height
        self.buffer = AtomicTripleBuffer(max_age_ms=max_age_ms)
        self._running = False
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._worker_loop, daemon=True, name="SyntheticCaptureWorker")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None

    def is_running(self) -> bool:
        return self._running

    def get_latest_frame(self, max_age_ms: Optional[float] = None, timeout_s: float = 0.1) -> Optional[RawFrame]:
        return self.buffer.get_latest_frame(max_age_ms=max_age_ms, timeout_s=timeout_s)

    def _worker_loop(self) -> None:
        interval_s = 1.0 / self.target_fps
        counter = 0

        while self._running:
            start_t = time.perf_counter()

            # Create synthetic test frame
            img = np.zeros((self.height, self.width, 3), dtype=np.uint8)
            # Add subtle temporal pattern
            val = (counter * 5) % 255
            img[0:100, 0:100] = [val, 255 - val, 128]

            self.buffer.publish_frame(img, source_name="synthetic")
            counter += 1

            elapsed = time.perf_counter() - start_t
            sleep_t = interval_s - elapsed
            if sleep_t > 0:
                time.sleep(sleep_t)


StreamProvider = Union[Sequence[str], Callable[[], subprocess.Popen]]


class ScrcpyStreamBridge(FrameSource):
    """Live passive capture bridge ingesting H.264 or screencap streams from MuMu/ADB via FFmpeg."""

    def __init__(
        self,
        device_id: str = "127.0.0.1:16384",
        target_fps: float = 30.0,
        width: int = 720,
        height: int = 1280,
        max_age_ms: float = 100.0,
        *,
        transport: str = "h264",
        vm_index: int = 0,
        adb_path: Optional[str] = None,
        ffmpeg_path: Optional[str] = None,
        scrcpy_path: Optional[str] = None,
        mumu_dir: Optional[str] = None,
        bit_rate: Union[str, int] = "8M",
        delayed_threshold_ms: Optional[float] = None,
        max_reconnects: Optional[int] = None,
        reconnect_backoff_s: float = 0.5,
        stream_command: Optional[StreamProvider] = None,
    ) -> None:
        if transport not in ("h264", "pyav", "screencap", "bmp_pipe"):
            raise ValueError(f"Unsupported capture transport: {transport}")

        self.device_id = device_id
        self.target_fps = target_fps
        self.width = width
        self.height = height
        self.transport = transport
        if transport == "pyav":
            try:
                import av  # noqa: F401
            except ImportError as exc:  # fail fast: the capture loop would otherwise retry forever with no frames
                raise ConfigurationError('transport "pyav" needs PyAV: pip install -e ".[live]"') from exc
        self.vm_index = vm_index
        self.mumu_dir = mumu_dir
        self.adb_path = find_adb_executable(adb_path, mumu_dir=mumu_dir)
        self.ffmpeg_path = find_ffmpeg_executable(ffmpeg_path)
        self.scrcpy_path = find_scrcpy_executable(scrcpy_path)
        self.bit_rate_bps = _parse_bitrate_bps(bit_rate)
        self.delayed_threshold_ms = (
            float(delayed_threshold_ms) if delayed_threshold_ms is not None else float(max_age_ms)
        )
        self.max_reconnects = max_reconnects
        self.reconnect_backoff_s = max(0.02, float(reconnect_backoff_s))
        self.stream_command = stream_command

        self.buffer: AtomicTripleBuffer = _LiveCaptureBuffer(max_age_ms=max_age_ms)
        self._running = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._state_lock = threading.Lock()

        self._producer_proc: Optional[subprocess.Popen] = None
        self._decoder_proc: Optional[subprocess.Popen] = None

        self._connection_state: str = "stopped"
        self._emulator_state: str = "unknown"
        self._resolved_device_id: Optional[str] = None
        self._duplicate_frames: int = 0
        self._delayed_frames: int = 0
        self._reconnect_count: int = 0
        self._last_error: str = ""
        self._prev_subsample: Optional[np.ndarray] = None
        self._last_frame_ns: int = 0

    @property
    def connection_state(self) -> str:
        with self._state_lock:
            return self._connection_state

    @property
    def emulator_state(self) -> str:
        with self._state_lock:
            return self._emulator_state

    @property
    def resolved_device_id(self) -> Optional[str]:
        with self._state_lock:
            return self._resolved_device_id

    @property
    def dropped_frames(self) -> int:
        return self.buffer.metrics.dropped_frames

    @property
    def duplicate_frames(self) -> int:
        with self._state_lock:
            return self._duplicate_frames

    @property
    def delayed_frames(self) -> int:
        with self._state_lock:
            return self._delayed_frames

    @property
    def reconnect_count(self) -> int:
        with self._state_lock:
            return self._reconnect_count

    @property
    def last_error(self) -> str:
        with self._state_lock:
            return self._last_error

    @property
    def source_name(self) -> str:
        with self._state_lock:
            dev = self._resolved_device_id or self.device_id
        return f"mumu_{self.transport}:{dev}"

    @property
    def telemetry(self) -> CaptureTelemetry:
        buf_m = self.buffer.metrics
        with self._state_lock:
            dev = self._resolved_device_id or self.device_id
            return CaptureTelemetry(
                connection_state=self._connection_state,
                emulator_state=self._emulator_state,
                source_name=f"mumu_{self.transport}:{dev}",
                transport=self.transport,
                resolved_device_id=self._resolved_device_id,
                width=self.width,
                height=self.height,
                published_frames=buf_m.published_frames,
                consumed_frames=buf_m.consumed_frames,
                dropped_frames=buf_m.dropped_frames,
                duplicate_frames=self._duplicate_frames,
                delayed_frames=self._delayed_frames,
                reconnect_count=self._reconnect_count,
                current_fps=buf_m.current_fps,
                last_error=self._last_error,
            )

    def start(self) -> None:
        if self._running:
            return
        self._stop_event.clear()
        with self._state_lock:
            self._running = True
            self._connection_state = "connecting"
            self._last_error = ""
            self._prev_subsample = None
            self._last_frame_ns = 0
        self._thread = threading.Thread(
            target=self._capture_loop,
            daemon=True,
            name=f"ScrcpyStreamBridge-{self.device_id}",
        )
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        self._stop_event.set()
        self._cleanup_processes()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=2.0)
        self._thread = None
        with self._state_lock:
            self._connection_state = "stopped"
            self._prev_subsample = None
            self._last_frame_ns = 0
        self.buffer.clear()

    def is_running(self) -> bool:
        return self._running

    def get_latest_frame(self, max_age_ms: Optional[float] = None, timeout_s: float = 0.1) -> Optional[RawFrame]:
        return self.buffer.get_latest_frame(max_age_ms=max_age_ms, timeout_s=timeout_s)

    def _cleanup_processes(self) -> None:
        with self._state_lock:
            prod, self._producer_proc = self._producer_proc, None
            dec, self._decoder_proc = self._decoder_proc, None
        _terminate_process(prod)
        _terminate_process(dec)

    def _resolve_target_serial(self) -> Optional[str]:
        """Resolves passive ADB target serial while strictly avoiding unrelated USB devices."""
        if self.stream_command is not None:
            with self._state_lock:
                self._emulator_state = "custom_stream"
                self._resolved_device_id = self.device_id
            return self.device_id

        mumu = discover_mumu_environment(vm_index=self.vm_index, mumu_dir=self.mumu_dir)
        with self._state_lock:
            self._emulator_state = mumu.emulator_state

        candidates: list[str] = []
        if self.device_id and self.device_id.lower() != "auto":
            # An explicit target is honoured strictly: never fall back to another device behind the caller's back.
            candidates.append(self.device_id)
        else:
            if mumu.installed:
                candidates.append(mumu.adb_serial)
            for port in _DEFAULT_MUMU_PORTS:
                cand = f"127.0.0.1:{port}"
                if cand not in candidates:
                    candidates.append(cand)

        for serial in candidates:
            if self._stop_event.is_set():
                return None
            if ":" in serial:
                host, port_s = serial.rsplit(":", 1)
                if port_s.isdigit() and not _tcp_port_open(host, int(port_s), timeout_s=0.25):
                    continue
                try:
                    subprocess.run(
                        [self.adb_path, "connect", serial],
                        capture_output=True,
                        check=False,
                        timeout=2.5,
                        creationflags=_NO_WINDOW_FLAGS,
                    )
                except (OSError, subprocess.TimeoutExpired) as exc:
                    with self._state_lock:
                        self._last_error = f"adb connect {serial} failed: {exc}"
                    continue

            try:
                st = subprocess.run(
                    [self.adb_path, "-s", serial, "get-state"],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=2.0,
                    creationflags=_NO_WINDOW_FLAGS,
                )
                if st.returncode == 0 and "device" in st.stdout.strip():
                    with self._state_lock:
                        self._resolved_device_id = serial
                        if _is_emulator_serial(serial):
                            self._emulator_state = "running"
                    return serial
            except (OSError, subprocess.TimeoutExpired) as exc:
                with self._state_lock:
                    self._last_error = f"adb get-state {serial} failed: {exc}"

        with self._state_lock:
            if mumu.installed and not mumu.is_android_started:
                self._last_error = (
                    f"MuMu VM index {self.vm_index} is stopped (port {mumu.adb_serial} closed)"
                )
            elif not self._last_error:
                self._last_error = f"Target ADB device unreachable ({', '.join(candidates)})"
        return None

    def _spawn_producer(self, serial: str) -> subprocess.Popen:
        if self.stream_command is not None:
            if callable(self.stream_command):
                return self.stream_command()
            return subprocess.Popen(
                list(self.stream_command),
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                stdin=subprocess.DEVNULL,
                bufsize=0,
                creationflags=_NO_WINDOW_FLAGS,
            )

        # Strictly passive read-only Android screenrecord H.264 stream (never sends input/touch)
        cmd = [
            self.adb_path,
            "-s",
            serial,
            "exec-out",
            "screenrecord",
            "--output-format=h264",
            f"--bit-rate={self.bit_rate_bps}",
            "--time-limit=175",
            "-",
        ]
        return subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.DEVNULL,
            bufsize=0,
            creationflags=_NO_WINDOW_FLAGS,
        )

    def _spawn_ffmpeg_decoder(self) -> subprocess.Popen:
        cmd = [
            self.ffmpeg_path,
            "-loglevel",
            "error",
            "-probesize",
            "32768",
            "-analyzeduration",
            "0",
            "-flags",
            "low_delay",
            "-threads",
            "1",
            "-f",
            "h264",
            "-i",
            "pipe:0",
            "-f",
            "image2pipe",
            "-c:v",
            "bmp",
            "-pix_fmt",
            "bgr24",
            "pipe:1",
        ]
        return subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            bufsize=0,
            creationflags=_NO_WINDOW_FLAGS,
        )

    def _ingest_decoded_frame(self, frame_bgr: np.ndarray, read_started_ns: int) -> None:
        now_ns = time.monotonic_ns()
        now_s = time.time()
        h, w = frame_bgr.shape[:2]

        read_ms = (now_ns - read_started_ns) / 1_000_000.0
        gap_ms = (now_ns - self._last_frame_ns) / 1_000_000.0 if self._last_frame_ns > 0 else 0.0
        is_delayed = read_ms > self.delayed_threshold_ms or (
            self._last_frame_ns > 0 and gap_ms > self.delayed_threshold_ms
        )

        sub = frame_bgr[::16, ::16].astype(np.int16)
        is_dup = False
        if self._prev_subsample is not None and self._prev_subsample.shape == sub.shape:
            if np.array_equal(sub, self._prev_subsample):
                is_dup = True
            else:
                diff = np.abs(sub - self._prev_subsample)
                if float(np.mean(diff)) < 0.25 and int(np.percentile(diff, 99)) <= 4:
                    is_dup = True

        self._prev_subsample = sub
        self._last_frame_ns = now_ns

        with self._state_lock:
            self.width = w
            self.height = h
            self._connection_state = "streaming"
            if is_dup:
                self._duplicate_frames += 1
            if is_delayed:
                self._delayed_frames += 1
            src_name = f"mumu_{self.transport}:{self._resolved_device_id or self.device_id}"

        assert isinstance(self.buffer, _LiveCaptureBuffer)
        self.buffer.publish_frame(
            frame_bgr,
            source_name=src_name,
            is_duplicate=is_dup,
            is_delayed=is_delayed,
            monotonic_ns=now_ns,
            capture_timestamp_s=now_s,
        )

    def _run_decoder_drain(self, dec_proc: subprocess.Popen) -> int:
        count = 0
        stdout = dec_proc.stdout
        if stdout is None:
            return 0
        while not self._stop_event.is_set():
            t_read_ns = time.monotonic_ns()
            bgr = _read_bmp_frame(stdout)
            if bgr is None:
                break
            self._ingest_decoded_frame(bgr, t_read_ns)
            count += 1
        return count

    def _run_pyav_decoder(self, prod: subprocess.Popen) -> int:
        """Decode the H.264 stream in-process (ClashRoyaleBuildABot emulator.py): every packet is decoded, since H.264
        frames depend on earlier ones, but only the newest frame of each read is converted and published. The FFmpeg
        subprocess path pushed every decoded frame as a 2.7 MB BMP through a pipe; when the reader fell behind, the
        pipe filled and the delay grew upstream, where frame age (measured after the read) cannot see it."""
        import av

        codec = None
        try:  # decode on the GPU (D3D11VA): measured half the CPU time of software decode; falls back by itself
            from av.codec.hwaccel import HWAccel

            codec = av.CodecContext.create("h264", "r", hwaccel=HWAccel(device_type="d3d11va", allow_software_fallback=True))
        except Exception:  # noqa: BLE001  an older PyAV or no D3D11 device: software decode
            codec = av.CodecContext.create("h264", "r")
        codec.flags |= av.codec.context.Flags.low_delay
        count = 0
        while not self._stop_event.is_set():
            t_read_ns = time.monotonic_ns()
            chunk = prod.stdout.read(8192)
            if not chunk:
                break
            last = None
            try:
                for packet in codec.parse(chunk):
                    for frame in codec.decode(packet):
                        last = frame
            except av.error.InvalidDataError:
                continue  # a corrupt packet: the next keyframe resynchronises
            if last is not None:
                self._ingest_decoded_frame(last.to_ndarray(format="bgr24"), t_read_ns)
                count += 1
        return count

    def _run_h264_session(self, serial: str) -> tuple[int, float]:
        t_session_start = time.monotonic()
        prod = self._spawn_producer(serial)
        with self._state_lock:
            self._producer_proc = prod

        if prod.stdout is None:
            _terminate_process(prod)
            return 0, 0.0

        total_frames = 0

        if self.transport == "pyav":
            total_frames = self._run_pyav_decoder(prod)
            _terminate_process(prod)
            return total_frames, time.monotonic() - t_session_start

        if self.transport == "bmp_pipe":
            while not self._stop_event.is_set():
                t_read_ns = time.monotonic_ns()
                bgr = _read_bmp_frame(prod.stdout)
                if bgr is None:
                    break
                self._ingest_decoded_frame(bgr, t_read_ns)
                total_frames += 1
            _terminate_process(prod)
            return total_frames, time.monotonic() - t_session_start

        try:
            dec = self._spawn_ffmpeg_decoder()
        except Exception:
            # e.g. FFmpeg missing: do not leave the adb screenrecord producer running on every retry (PR #1 review).
            _terminate_process(prod)
            with self._state_lock:
                self._producer_proc = None
            raise
        with self._state_lock:
            self._decoder_proc = dec

        session_frames_lock = threading.Lock()

        def start_drain_thread(proc: subprocess.Popen) -> threading.Thread:
            def _drain() -> None:
                nonlocal total_frames
                c = self._run_decoder_drain(proc)
                with session_frames_lock:
                    total_frames += c

            th = threading.Thread(target=_drain, daemon=True, name="FFmpegBmpDrain")
            th.start()
            return th

        drain_thread = start_drain_thread(dec)
        current_sps: Optional[bytes] = None
        carry = bytearray()

        try:
            while not self._stop_event.is_set():
                chunk = prod.stdout.read(16384)
                if not chunk:
                    if carry and dec.stdin is not None:
                        try:
                            dec.stdin.write(carry)
                            dec.stdin.flush()
                        except OSError:
                            pass
                        carry.clear()
                    break

                carry.extend(chunk)
                scs = _find_start_codes(carry)
                split_handled = False

                for i, (sc_pos, pay_pos) in enumerate(scs):
                    if pay_pos >= len(carry):
                        continue
                    nal_type = carry[pay_pos] & 0x1F
                    if nal_type != 7:
                        continue
                    # SPS requires the next start code to bound its exact byte payload
                    if i + 1 >= len(scs):
                        if len(carry) - sc_pos < 256:
                            if sc_pos > 0 and dec.stdin is not None:
                                dec.stdin.write(carry[:sc_pos])
                                dec.stdin.flush()
                                del carry[:sc_pos]
                            split_handled = True
                            break
                        continue
                    next_sc_pos = scs[i + 1][0]
                    sps_bytes = bytes(carry[pay_pos:next_sc_pos])
                    if current_sps is None:
                        current_sps = sps_bytes
                    elif sps_bytes != current_sps:
                        # Dynamic mid-stream H.264 SPS change (e.g. orientation/resolution change)
                        if sc_pos > 0 and dec.stdin is not None:
                            try:
                                dec.stdin.write(carry[:sc_pos])
                                dec.stdin.flush()
                            except OSError:
                                pass
                        if dec.stdin is not None:
                            try:
                                dec.stdin.close()
                            except OSError:
                                pass
                        drain_thread.join(timeout=2.0)
                        _terminate_process(dec)
                        del carry[:sc_pos]
                        current_sps = sps_bytes
                        dec = self._spawn_ffmpeg_decoder()
                        with self._state_lock:
                            self._decoder_proc = dec
                        drain_thread = start_drain_thread(dec)
                        split_handled = True
                        break

                if split_handled and len(carry) < 256 and _find_start_codes(carry) and len(_find_start_codes(carry)) == 1:
                    continue

                # Hold incomplete trailing start codes (0..4 bytes) so NALU headers never split across chunks
                if carry.endswith(b"\x00\x00\x00\x01"):
                    hold = 4
                elif carry.endswith(b"\x00\x00\x01"):
                    hold = 3
                else:
                    hold = 0
                    while hold < 3 and hold < len(carry) and carry[len(carry) - 1 - hold] == 0:
                        hold += 1
                write_end = len(carry) - hold
                if write_end > 0 and dec.stdin is not None:
                    dec.stdin.write(carry[:write_end])
                    dec.stdin.flush()
                    del carry[:write_end]
        except OSError as exc:
            if not self._stop_event.is_set():
                with self._state_lock:
                    self._last_error = f"H.264 stream pipe error: {exc}"
        finally:
            if dec.stdin is not None:
                try:
                    dec.stdin.close()
                except OSError:
                    pass
            drain_thread.join(timeout=2.0)
            self._cleanup_processes()

        with session_frames_lock:
            return total_frames, time.monotonic() - t_session_start

    def _run_screencap_session(self, serial: str) -> tuple[int, float]:
        t_start = time.monotonic()
        interval_s = 1.0 / self.target_fps if self.target_fps > 0 else 0.033
        frames = 0

        while not self._stop_event.is_set():
            t_iter = time.perf_counter()
            t_read_ns = time.monotonic_ns()
            if self.stream_command is not None:
                proc = self._spawn_producer(serial)
                with self._state_lock:
                    self._producer_proc = proc
                raw = proc.stdout.read() if proc.stdout is not None else b""
                _terminate_process(proc)
                with self._state_lock:
                    self._producer_proc = None
            else:
                try:
                    res = subprocess.run(
                        [self.adb_path, "-s", serial, "exec-out", "screencap"],
                        capture_output=True,
                        check=False,
                        timeout=3.0,
                        creationflags=_NO_WINDOW_FLAGS,
                    )
                    raw = res.stdout if res.returncode == 0 else b""
                except (OSError, subprocess.TimeoutExpired) as exc:
                    with self._state_lock:
                        self._last_error = f"adb screencap error: {exc}"
                    break

            bgr = _parse_screencap_bytes(raw)
            if bgr is None:
                with self._state_lock:
                    self._last_error = "screencap returned invalid or empty frame"
                break

            self._ingest_decoded_frame(bgr, t_read_ns)
            frames += 1

            elapsed = time.perf_counter() - t_iter
            wait_t = interval_s - elapsed
            if wait_t > 0:
                self._stop_event.wait(wait_t)

        return frames, time.monotonic() - t_start

    def _capture_loop(self) -> None:
        consecutive_failures = 0

        while not self._stop_event.is_set() and self._running:
            serial = self._resolve_target_serial()
            if serial is None:
                if self._stop_event.is_set():
                    break
                consecutive_failures += 1
                with self._state_lock:
                    self._reconnect_count += 1
                    rc = self._reconnect_count
                    if self.max_reconnects is not None and rc > self.max_reconnects:
                        self._connection_state = "error"
                        self._running = False
                        break
                    self._connection_state = "reconnecting"
                delay = min(self.reconnect_backoff_s * (1.5 ** min(consecutive_failures - 1, 6)), 5.0)
                self._stop_event.wait(delay)
                continue

            try:
                if self.transport == "screencap":
                    frames, dur_s = self._run_screencap_session(serial)
                else:
                    frames, dur_s = self._run_h264_session(serial)
            except Exception as exc:
                frames, dur_s = 0, 0.0
                with self._state_lock:
                    self._last_error = f"Capture session failed: {type(exc).__name__}: {exc}"

            if self._stop_event.is_set() or not self._running:
                break

            # Normal Android screenrecord 175s segment rollover is not an error
            if self.stream_command is None and self.transport == "h264" and frames > 0 and dur_s >= 170.0:
                consecutive_failures = 0
                continue

            if frames > 0:
                consecutive_failures = 1
                with self._state_lock:
                    if not self._last_error:
                        self._last_error = f"Stream ended after {frames} frames ({dur_s:.2f}s)"
            else:
                consecutive_failures += 1
                with self._state_lock:
                    if not self._last_error:
                        self._last_error = "Stream ended with 0 decoded frames"

            with self._state_lock:
                self._reconnect_count += 1
                rc = self._reconnect_count
                if self.max_reconnects is not None and rc > self.max_reconnects:
                    self._connection_state = "error"
                    self._running = False
                    break
                self._connection_state = "reconnecting"

            delay = min(self.reconnect_backoff_s * (1.5 ** min(consecutive_failures - 1, 6)), 5.0)
            self._stop_event.wait(delay)


class RecordedMatchSource(FrameSource):
    """Replays recorded match frames from disk into the AtomicTripleBuffer at target FPS."""

    def __init__(
        self,
        frames_dir: Path | str,
        target_fps: float = 30.0,
        loop: bool = True,
        max_age_ms: float = 200.0,
        preserve_recorded_timestamps: bool = True,
    ) -> None:
        self.frames_dir = Path(frames_dir)
        self.target_fps = target_fps
        self.loop = loop
        self.preserve_recorded_timestamps = preserve_recorded_timestamps
        self.buffer = AtomicTripleBuffer(max_age_ms=max_age_ms)
        self._running = False
        self._thread: Optional[threading.Thread] = None

        patterns = [str(self.frames_dir / "*.jpg"), str(self.frames_dir / "*.png")]
        self.frame_paths = []
        for p in patterns:
            self.frame_paths.extend(sorted(glob.glob(p)))

        if not self.frame_paths:
            logger.warning(f"No frames found in directory: {self.frames_dir}")

    def start(self) -> None:
        if self._running or not self.frame_paths:
            return
        self._running = True
        self._thread = threading.Thread(target=self._replay_loop, daemon=True, name="RecordedMatchReplayWorker")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
        self.buffer.clear()

    def is_running(self) -> bool:
        return self._running

    def get_latest_frame(self, max_age_ms: Optional[float] = None, timeout_s: float = 0.1) -> Optional[RawFrame]:
        return self.buffer.get_latest_frame(max_age_ms=max_age_ms, timeout_s=timeout_s)

    def _recorded_time_s(self, idx: int) -> float:
        """Match time of a recorded frame: its numeric file name (seconds) when preserved, else idx / target_fps."""
        if self.preserve_recorded_timestamps:
            try:
                return float(Path(self.frame_paths[idx]).stem)
            except ValueError:
                pass
        return idx / self.target_fps if self.target_fps > 0 else idx * 0.033

    def _replay_loop(self) -> None:
        interval_s = 1.0 / self.target_fps if self.target_fps > 0 else 0.033
        idx = 0
        loop_offset_s = 0.0

        while self._running and idx < len(self.frame_paths):
            t0 = time.perf_counter()
            fpath = self.frame_paths[idx]
            frame_bgr = cv2.imread(fpath)

            if frame_bgr is not None:
                self.buffer.publish_frame(
                    frame_bgr, source_name="recorded_match", capture_timestamp_s=loop_offset_s + self._recorded_time_s(idx)
                )

            idx += 1
            if self.loop and idx >= len(self.frame_paths):
                loop_offset_s += self._recorded_time_s(len(self.frame_paths) - 1) + interval_s
                idx = 0

            elapsed = time.perf_counter() - t0
            sleep_t = interval_s - elapsed
            if sleep_t > 0:
                time.sleep(sleep_t)
