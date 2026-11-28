"""Unit and integration tests for ScrcpyStreamBridge and MuMu live capture discovery."""

from __future__ import annotations

import glob
import inspect
import json
import struct
import subprocess
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

import aegiscr.capture.source as capture_source
from aegiscr.capture.source import (
    MuMuEnvironmentInfo,
    ScrcpyStreamBridge,
    _is_emulator_serial,
    _parse_screencap_bytes,
    discover_mumu_environment,
    find_adb_executable,
    find_ffmpeg_executable,
    find_scrcpy_executable,
)
from aegiscr.contracts.schemas import FrameMetadata

REPO_ROOT = Path(__file__).resolve().parents[1]
RECORDED_MATCH_DIR = REPO_ROOT / "Referencias" / "RoyaleBot" / "runs" / "live_frames" / "match_20261123_005933"


def _load_real_or_fallback_frames(count: int = 6) -> list[np.ndarray]:
    """Loads real recorded MuMu Clash Royale frames when available, with deterministic fallback."""
    if RECORDED_MATCH_DIR.exists():
        paths = sorted(glob.glob(str(RECORDED_MATCH_DIR / "*.jpg")))[:count]
        imgs = [cv2.imread(p) for p in paths]
        valid = [im for im in imgs if im is not None]
        if len(valid) >= count:
            return valid

    frames: list[np.ndarray] = []
    for idx in range(count):
        img = np.zeros((1280, 576, 3), dtype=np.uint8)
        img[:, :] = [(idx * 37) % 255, (80 + idx * 29) % 255, (160 + idx * 19) % 255]
        cv2.rectangle(img, (40 + idx * 20, 200), (200 + idx * 20, 420), (255, 220, 40), -1)
        frames.append(img)
    return frames


def _encode_h264_annexb(frames_bgr: list[np.ndarray], fps: int = 30) -> bytes:
    """Encodes BGR frames into an Annex-B H.264 stream using the host ffmpeg binary."""
    ffmpeg = find_ffmpeg_executable()
    h, w = frames_bgr[0].shape[:2]
    raw_input = b"".join(f.tobytes() for f in frames_bgr)

    # Prefer libx264 ultrafast zerolatency when available, fallback to h264_mf / mpeg4-compatible h264
    for enc_args in (
        ["-c:v", "libx264", "-preset", "ultrafast", "-tune", "zerolatency", "-bf", "0", "-g", "10"],
        ["-c:v", "h264_mf"],
    ):
        res = subprocess.run(
            [
                ffmpeg,
                "-loglevel",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{w}x{h}",
                "-r",
                str(fps),
                "-i",
                "pipe:0",
                *enc_args,
                "-pix_fmt",
                "yuv420p",
                "-f",
                "h264",
                "pipe:1",
            ],
            input=raw_input,
            capture_output=True,
            check=False,
            timeout=15.0,
        )
        if res.returncode == 0 and len(res.stdout) > 64:
            return res.stdout
    pytest.skip("No H.264 encoder available in host ffmpeg binary")
    return b""


def _spawn_byte_streamer(payload: bytes, chunk_size: int = 8192, chunk_delay_s: float = 0.002) -> subprocess.Popen:
    """Spawns a real child Python subprocess streaming payload bytes to stdout."""
    code = (
        "import sys, time\n"
        "data = sys.stdin.buffer.read()\n"
        f"cs, dt = {chunk_size}, {chunk_delay_s}\n"
        "for i in range(0, len(data), cs):\n"
        "    sys.stdout.buffer.write(data[i:i+cs])\n"
        "    sys.stdout.buffer.flush()\n"
        "    if dt > 0: time.sleep(dt)\n"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        bufsize=0,
    )
    assert proc.stdin is not None
    inbox = proc.stdin

    def _feed() -> None:
        try:
            inbox.write(payload)
        except OSError:
            pass
        finally:
            try:
                inbox.close()
            except OSError:
                pass

    threading.Thread(target=_feed, daemon=True).start()
    return proc


class TestSchemaBackwardCompatibility:
    """Verifies FrameMetadata optional flags preserve 100% backward compatibility."""

    def test_frame_metadata_defaults_and_flags(self) -> None:
        meta_default = FrameMetadata(1, 10.0, 1_000_000, 576, 1280)
        assert meta_default.is_duplicate is False
        assert meta_default.is_delayed is False
        assert meta_default.source_name == "capture"

        meta_flagged = FrameMetadata(
            frame_id=2,
            capture_timestamp_s=10.1,
            monotonic_ns=2_000_000,
            width=720,
            height=1280,
            fps_estimate=30.0,
            source_name="mumu_h264:127.0.0.1:16384",
            is_duplicate=True,
            is_delayed=True,
        )
        assert meta_flagged.is_duplicate is True
        assert meta_flagged.is_delayed is True


class TestMuMuAutoDiscoveryAndSafety:
    """Verifies portable MuMu/ADB/FFmpeg discovery and non-emulator USB isolation."""

    def test_no_hardcoded_user_paths_or_touch_commands_in_source(self) -> None:
        src_text = inspect.getsource(capture_source)
        assert "Users\\Renan" not in src_text
        assert "Users/Renan" not in src_text
        assert "input tap" not in src_text
        assert "input swipe" not in src_text
        assert "input keyevent" not in src_text

    def test_discover_mumu_from_synthetic_config_tree(self, tmp_path: Path) -> None:
        mumu_root = tmp_path / "MuMuPlayer"
        (mumu_root / "nx_main" / "sdk").mkdir(parents=True)
        (mumu_root / "nx_device" / "12.0" / "shell").mkdir(parents=True)
        cfg_dir = mumu_root / "vms" / "MuMuPlayerGlobal-12.0-0" / "configs"
        cfg_dir.mkdir(parents=True)

        (mumu_root / "nx_device" / "12.0" / "shell" / "adb.exe").write_bytes(b"MZ")
        (mumu_root / "nx_main" / "sdk" / "external_renderer_ipc.dll").write_bytes(b"MZ")
        (cfg_dir / "vm_config.json").write_text(
            json.dumps({"vm": {"nat": {"port_forward": {"adb": {"host_port": "16416"}}}}}),
            encoding="utf-8",
        )
        (cfg_dir / "customer_config.json").write_text(
            json.dumps({"setting": {"resolution": {"current": "1080.000000:1920.000000:320.000000"}}}),
            encoding="utf-8",
        )

        info: MuMuEnvironmentInfo = discover_mumu_environment(vm_index=0, mumu_dir=str(mumu_root))
        assert info.installed is True
        assert info.adb_port == 16416
        assert info.adb_serial == "127.0.0.1:16416"
        assert info.configured_width == 1080
        assert info.configured_height == 1920
        assert info.configured_dpi == 320
        assert info.emulator_state == "stopped"
        assert info.bundled_adb_exe is not None
        assert info.ipc_dll_path is not None

    def test_emulator_serial_filter_rejects_usb_hardware_serials(self) -> None:
        assert _is_emulator_serial("127.0.0.1:16384") is True
        assert _is_emulator_serial("127.0.0.1:7555") is True
        assert _is_emulator_serial("localhost:5555") is True
        assert _is_emulator_serial("emulator-5554") is True
        assert _is_emulator_serial("60a36dc3") is False

    def test_host_mumu_discovery_readonly_smoke(self) -> None:
        host_info = discover_mumu_environment(vm_index=0)
        assert isinstance(host_info, MuMuEnvironmentInfo)
        assert host_info.emulator_state in ("running", "starting", "stopped", "not_installed")
        assert host_info.adb_port > 0
        assert ":" in host_info.adb_serial

    def test_find_executables_reject_bluestacks_hd_adb(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
        fake_hd = tmp_path / "HD-Adb.exe"
        fake_hd.write_bytes(b"MZ")
        monkeypatch.setattr("shutil.which", lambda name: str(fake_hd) if name == "adb" else None)
        resolved = find_adb_executable(mumu_dir=str(tmp_path / "nonexistent"))
        assert "hd-adb" not in Path(resolved).name.lower()

        assert find_ffmpeg_executable() != ""
        scrcpy_exe = find_scrcpy_executable()
        assert scrcpy_exe is None or Path(scrcpy_exe).name.lower().startswith("scrcpy")


class TestLiveH264StreamDecoding:
    """Verifies real H.264 subprocess pipe decoding via ffmpeg on real Clash Royale frames."""

    def test_real_h264_clash_royale_frames_decode_and_telemetry(self) -> None:
        frames = _load_real_or_fallback_frames(8)
        h264_blob = _encode_h264_annexb(frames, fps=30)

        bridge = ScrcpyStreamBridge(
            device_id="127.0.0.1:16384",
            target_fps=30.0,
            width=720,
            height=1280,
            max_age_ms=2000.0,
            max_reconnects=0,
            stream_command=lambda: _spawn_byte_streamer(h264_blob, chunk_size=16384, chunk_delay_s=0.002),
        )

        collected = []
        last_id = 0
        bridge.start()
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and bridge.buffer.metrics.published_frames < len(frames):
                fr = bridge.get_latest_frame(max_age_ms=2000.0, timeout_s=0.05)
                if fr is not None and fr.metadata.frame_id > last_id:
                    collected.append(fr)
                    last_id = fr.metadata.frame_id
                time.sleep(0.005)
        finally:
            tel = bridge.telemetry
            bridge.stop()

        assert tel.published_frames == len(frames)
        assert len(collected) >= 1
        sample = collected[-1]
        exp_h, exp_w = frames[0].shape[:2]
        assert sample.data.shape == (exp_h, exp_w, 3)
        assert sample.data.dtype == np.uint8
        assert sample.metadata.width == exp_w
        assert sample.metadata.height == exp_h
        assert sample.metadata.monotonic_ns > 0
        assert sample.metadata.fps_estimate >= 0.0
        assert sample.metadata.source_name == "mumu_h264:127.0.0.1:16384"

        # Verify pixel fidelity against the last source frame (not blank or channel-swapped)
        mad_bgr = float(np.mean(np.abs(sample.data.astype(np.int16) - frames[-1].astype(np.int16))))
        mad_rgb = float(np.mean(np.abs(sample.data[:, :, ::-1].astype(np.int16) - frames[-1].astype(np.int16))))
        assert mad_bgr < 18.0, f"Decoded H.264 frame drifted from source BGR (MAD={mad_bgr:.2f})"
        assert mad_bgr < mad_rgb, "Decoded frame appears RGB-swapped instead of BGR"

    def test_duplicate_frame_detection_flag(self) -> None:
        base_frames = _load_real_or_fallback_frames(3)
        f0, f1, f2 = base_frames[0], base_frames[1], base_frames[2]
        seq = [f0, f0, f0, f1, f1, f2]
        h264_blob = _encode_h264_annexb(seq, fps=30)

        seen_flags: list[tuple[int, bool]] = []
        bridge = ScrcpyStreamBridge(
            device_id="test_dup",
            max_age_ms=2000.0,
            max_reconnects=0,
            stream_command=lambda: _spawn_byte_streamer(h264_blob, chunk_size=4096, chunk_delay_s=0.015),
        )

        orig_publish = bridge.buffer.publish_frame

        def _spy_publish(image: np.ndarray, source_name: str = "capture", **kwargs: object) -> int:
            fid = orig_publish(image, source_name=source_name, **kwargs)  # type: ignore[arg-type]
            seen_flags.append((fid, bool(kwargs.get("is_duplicate", False))))
            return fid

        bridge.buffer.publish_frame = _spy_publish  # type: ignore[method-assign]
        bridge.start()
        try:
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline and len(seen_flags) < len(seq):
                time.sleep(0.02)
            dup_count = bridge.duplicate_frames
        finally:
            bridge.stop()

        assert len(seen_flags) == 6
        flags_only = [flag for _, flag in seen_flags]
        # Frame 1: fresh f0 (False); Frames 2,3: dup f0 (True, True); Frame 4: fresh f1 (False); Frame 5: dup f1 (True); Frame 6: fresh f2 (False)
        assert flags_only == [False, True, True, False, True, False]
        assert dup_count == 3

    def test_delayed_frame_detection_flag_on_stream_stall(self) -> None:
        frames = _load_real_or_fallback_frames(3)
        ffmpeg = find_ffmpeg_executable()

        def _make_bmp_bytes(bgr: np.ndarray) -> bytes:
            ok, enc = cv2.imencode(".bmp", bgr)
            assert ok
            return enc.tobytes()

        bmps = [_make_bmp_bytes(f) for f in frames]

        def _spawn_stalling_bmp_pipe() -> subprocess.Popen:
            code = (
                "import sys, time, struct\n"
                "raw = sys.stdin.buffer.read()\n"
                "idx = 0\n"
                "n = 0\n"
                "while idx < len(raw):\n"
                "    sz = struct.unpack_from('<I', raw, idx + 2)[0]\n"
                "    if n == 2: time.sleep(0.18)\n"
                "    else: time.sleep(0.01)\n"
                "    sys.stdout.buffer.write(raw[idx:idx+sz])\n"
                "    sys.stdout.buffer.flush()\n"
                "    idx += sz\n"
                "    n += 1\n"
            )
            p = subprocess.Popen(
                [sys.executable, "-c", code],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                bufsize=0,
            )
            assert p.stdin is not None
            p.stdin.write(b"".join(bmps))
            p.stdin.close()
            return p

        _ = ffmpeg
        delayed_log: list[bool] = []
        bridge = ScrcpyStreamBridge(
            device_id="test_delay",
            transport="bmp_pipe",
            delayed_threshold_ms=80.0,
            max_age_ms=2000.0,
            max_reconnects=0,
            stream_command=_spawn_stalling_bmp_pipe,
        )
        orig_pub = bridge.buffer.publish_frame

        def _spy(image: np.ndarray, source_name: str = "capture", **kwargs: object) -> int:
            delayed_log.append(bool(kwargs.get("is_delayed", False)))
            return orig_pub(image, source_name=source_name, **kwargs)  # type: ignore[arg-type]

        bridge.buffer.publish_frame = _spy  # type: ignore[method-assign]
        bridge.start()
        try:
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline and len(delayed_log) < 3:
                time.sleep(0.02)
            del_total = bridge.delayed_frames
        finally:
            bridge.stop()

        assert len(delayed_log) == 3
        assert delayed_log[0] is False
        assert delayed_log[1] is False
        assert delayed_log[2] is True
        assert del_total == 1

    def test_dynamic_midstream_resolution_change_h264(self) -> None:
        base = _load_real_or_fallback_frames(4)
        seg_576 = base[:2]  # 576x1280
        seg_720 = [cv2.resize(f, (720, 1280)) for f in base[2:4]]
        seg_landscape = [cv2.resize(f, (640, 360)) for f in base[:2]]

        mixed_h264 = (
            _encode_h264_annexb(seg_576, fps=30)
            + _encode_h264_annexb(seg_720, fps=30)
            + _encode_h264_annexb(seg_landscape, fps=30)
        )

        observed_dims: list[tuple[int, int, tuple[int, int, int]]] = []
        bridge = ScrcpyStreamBridge(
            device_id="test_multires",
            width=720,
            height=1280,
            max_age_ms=2000.0,
            max_reconnects=0,
            # Small chunk size stresses chunk-boundary NALU/SPS splitting
            stream_command=lambda: _spawn_byte_streamer(mixed_h264, chunk_size=1024, chunk_delay_s=0.001),
        )
        orig_pub = bridge.buffer.publish_frame

        def _spy(image: np.ndarray, source_name: str = "capture", **kwargs: object) -> int:
            fid = orig_pub(image, source_name=source_name, **kwargs)  # type: ignore[arg-type]
            observed_dims.append((image.shape[1], image.shape[0], image.shape))
            return fid

        bridge.buffer.publish_frame = _spy  # type: ignore[method-assign]
        bridge.start()
        try:
            deadline = time.monotonic() + 6.0
            while time.monotonic() < deadline and len(observed_dims) < 6:
                time.sleep(0.02)
            final_w, final_h = bridge.width, bridge.height
        finally:
            bridge.stop()

        assert len(observed_dims) == 6
        assert observed_dims[0][:2] == (576, 1280)
        assert observed_dims[1][:2] == (576, 1280)
        assert observed_dims[2][:2] == (720, 1280)
        assert observed_dims[3][:2] == (720, 1280)
        assert observed_dims[4][:2] == (640, 360)
        assert observed_dims[5][:2] == (640, 360)
        assert (final_w, final_h) == (640, 360)


class TestScreencapAndReconnectionLifecycle:
    """Verifies raw screencap parsing, disconnect auto-recovery, and zero zombie processes."""

    def test_screencap_rgba_parser_and_transport(self) -> None:
        src = _load_real_or_fallback_frames(1)[0][:120, :80]
        rgba = cv2.cvtColor(src, cv2.COLOR_BGR2RGBA)
        raw_16 = struct.pack("<IIII", 80, 120, 1, 0) + rgba.tobytes()
        raw_12 = struct.pack("<III", 80, 120, 1) + rgba.tobytes()

        parsed_16 = _parse_screencap_bytes(raw_16)
        parsed_12 = _parse_screencap_bytes(raw_12)
        assert parsed_16 is not None and np.array_equal(parsed_16, src)
        assert parsed_12 is not None and np.array_equal(parsed_12, src)
        assert _parse_screencap_bytes(b"short") is None

        bridge = ScrcpyStreamBridge(
            device_id="test_screencap",
            transport="screencap",
            target_fps=60.0,
            max_age_ms=1000.0,
            max_reconnects=0,
            stream_command=lambda: _spawn_byte_streamer(raw_16, chunk_size=65536, chunk_delay_s=0.0),
        )
        bridge.start()
        try:
            fr = None
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and fr is None:
                fr = bridge.get_latest_frame(max_age_ms=1000.0, timeout_s=0.05)
        finally:
            bridge.stop()

        assert fr is not None
        assert fr.data.shape == (120, 80, 3)
        assert fr.metadata.width == 80
        assert fr.metadata.height == 120
        assert np.array_equal(fr.data, src)

    def test_disconnect_auto_reconnect_and_clean_restart_without_zombies(self) -> None:
        frames = _load_real_or_fallback_frames(3)
        h264_seg = _encode_h264_annexb(frames, fps=30)
        spawned_procs: list[subprocess.Popen] = []

        def _flaky_producer() -> subprocess.Popen:
            # First session emits 3 frames then drops pipe; second session emits 3 more frames
            p = _spawn_byte_streamer(h264_seg, chunk_size=8192, chunk_delay_s=0.002)
            spawned_procs.append(p)
            return p

        bridge = ScrcpyStreamBridge(
            device_id="test_reconnect",
            max_age_ms=2000.0,
            reconnect_backoff_s=0.05,
            max_reconnects=3,
            stream_command=_flaky_producer,
        )

        bridge.start()
        assert bridge.is_running() is True
        try:
            deadline = time.monotonic() + 6.0
            while time.monotonic() < deadline and bridge.buffer.metrics.published_frames < 6:
                time.sleep(0.03)
            tel_mid = bridge.telemetry
        finally:
            bridge.stop()

        assert bridge.is_running() is False
        assert bridge.connection_state == "stopped"
        assert tel_mid.published_frames >= 6
        assert tel_mid.reconnect_count >= 1
        assert len(spawned_procs) >= 2

        # Verify clean restart after stop()
        bridge.start()
        try:
            deadline = time.monotonic() + 4.0
            while time.monotonic() < deadline and bridge.buffer.metrics.published_frames < 3:
                time.sleep(0.02)
            restarted_pub = bridge.buffer.metrics.published_frames
        finally:
            bridge.stop()

        assert restarted_pub >= 3
        # Verify zero zombie child processes left behind
        for p in spawned_procs:
            assert p.poll() is not None, f"Child process PID {p.pid} leaked after bridge.stop()"

    def test_bounded_reconnect_stops_cleanly_when_port_offline(self) -> None:
        bridge = ScrcpyStreamBridge(
            device_id="127.0.0.1:65431",
            max_reconnects=1,
            reconnect_backoff_s=0.03,
        )
        bridge.start()
        try:
            deadline = time.monotonic() + 3.0
            while time.monotonic() < deadline and bridge.is_running():
                time.sleep(0.02)
            assert bridge.is_running() is False
            assert bridge.connection_state == "error"
            assert bridge.reconnect_count == 2
            assert bridge.last_error != ""
        finally:
            bridge.stop()


def test_missing_ffmpeg_does_not_leak_the_producer(monkeypatch) -> None:
    """PR #1 review: when the decoder cannot start, the adb producer of that session is terminated."""
    import subprocess

    from aegiscr.capture import source as src

    bridge = src.ScrcpyStreamBridge(device_id="127.0.0.1:65431")
    producer = subprocess.Popen(["cmd", "/c", "ping -n 30 127.0.0.1"], stdout=subprocess.PIPE)
    monkeypatch.setattr(bridge, "_spawn_producer", lambda serial: producer)
    monkeypatch.setattr(bridge, "_spawn_ffmpeg_decoder", lambda: (_ for _ in ()).throw(FileNotFoundError("ffmpeg")))
    try:
        with pytest.raises(FileNotFoundError):
            bridge._run_h264_session("127.0.0.1:65431")
        assert producer.poll() is not None
    finally:
        if producer.poll() is None:
            producer.kill()
