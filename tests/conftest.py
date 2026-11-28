"""Pytest fixtures and environment setup for AegisCR test suites."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

# Ensure root directory is on PYTHONPATH and tests resolve repo-relative paths from any working directory.
root_dir = Path(__file__).resolve().parent.parent
if str(root_dir) not in sys.path:
    sys.path.insert(0, str(root_dir))
os.chdir(root_dir)

# Model weights, recordings and game art are local (not in Git). Tests that read them are skipped, not failed,
# on a clean clone; everything else must pass without them.
LOCAL_ASSET = root_dir / "Referencias/RoyaleBot/runs/yolo11_v3/yolo11s_cr.onnx"


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    if LOCAL_ASSET.exists():
        return
    skip = pytest.mark.skip(reason=f"local assets missing ({LOCAL_ASSET.relative_to(root_dir)})")
    needs_assets = {}
    for item in items:
        path = Path(str(item.fspath))
        if path not in needs_assets:
            needs_assets[path] = "Referencias" in path.read_text(encoding="utf-8")
        if needs_assets[path]:
            item.add_marker(skip)
