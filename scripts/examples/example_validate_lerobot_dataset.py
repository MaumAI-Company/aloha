#!/usr/bin/env python3
"""
Example: Validate the integrity of a LeRobot v2.0 dataset.

Checks that all required files exist, schemas match expectations,
frame counts are consistent across parquet and metadata, and videos
are readable.

Usage:
    python3 example_validate_lerobot_dataset.py /path/to/dataset
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq


class ValidationResult:
    """Tracks pass/fail/warning counts during validation."""

    def __init__(self):
        self.passed: list[str] = []
        self.failed: list[str] = []
        self.warnings: list[str] = []

    def ok(self, msg: str) -> None:
        self.passed.append(msg)
        print(f"  ✅ {msg}")

    def fail(self, msg: str) -> None:
        self.failed.append(msg)
        print(f"  ❌ {msg}")

    def warn(self, msg: str) -> None:
        self.warnings.append(msg)
        print(f"  ⚠️  {msg}")

    def summary(self) -> bool:
        total = len(self.passed) + len(self.failed) + len(self.warnings)
        print(f"\n{'=' * 60}")
        print(f"Validation complete: {len(self.passed)}/{total} passed, "
              f"{len(self.failed)} failed, {len(self.warnings)} warnings")
        if self.failed:
            print("\nFailures:")
            for f in self.failed:
                print(f"  ❌ {f}")
        return len(self.failed) == 0


def validate_metadata(root: Path, result: ValidationResult) -> dict | None:
    """Validate all metadata files and return parsed info.json."""
    print("\n--- Metadata Validation ---")
    meta = root / "meta"

    if not meta.exists():
        result.fail("meta/ directory missing")
        return None

    # info.json
    info_path = meta / "info.json"
    if not info_path.exists():
        result.fail("meta/info.json missing")
        return None

    info = json.loads(info_path.read_text())
    result.ok("meta/info.json exists and is valid JSON")

    required_keys = ["codebase_version", "robot_type", "total_episodes",
                     "total_frames", "fps", "features", "splits"]
    for key in required_keys:
        if key in info:
            result.ok(f"info.json has '{key}'")
        else:
            result.fail(f"info.json missing '{key}'")

    # tasks.jsonl
    tasks_path = meta / "tasks.jsonl"
    if tasks_path.exists():
        tasks = [json.loads(line) for line in tasks_path.read_text().strip().splitlines()]
        if all("task_index" in t and "task" in t for t in tasks):
            result.ok(f"tasks.jsonl valid ({len(tasks)} tasks)")
        else:
            result.fail("tasks.jsonl has records missing 'task_index' or 'task'")
    else:
        result.fail("meta/tasks.jsonl missing")

    # episodes.jsonl
    episodes_path = meta / "episodes.jsonl"
    if episodes_path.exists():
        episodes = [json.loads(line) for line in episodes_path.read_text().strip().splitlines()]
        if len(episodes) == info.get("total_episodes", -1):
            result.ok(f"episodes.jsonl count matches info.json ({len(episodes)})")
        else:
            result.fail(f"episodes.jsonl has {len(episodes)} records but "
                        f"info.json says {info.get('total_episodes')}")
        total_from_episodes = sum(ep.get("length", 0) for ep in episodes)
        if total_from_episodes == info.get("total_frames", -1):
            result.ok(f"Total frames consistent: {total_from_episodes}")
        else:
            result.fail(f"Frame count mismatch: episodes sum={total_from_episodes}, "
                        f"info.json={info.get('total_frames')}")
    else:
        result.fail("meta/episodes.jsonl missing")

    # stats.json
    if (meta / "stats.json").exists():
        result.ok("meta/stats.json exists")
    else:
        result.fail("meta/stats.json missing")

    return info


def validate_parquet(root: Path, info: dict, result: ValidationResult) -> None:
    """Validate parquet data files."""
    print("\n--- Parquet Data Validation ---")
    data_dir = root / "data"

    if not data_dir.exists():
        result.fail("data/ directory missing")
        return

    parquet_files = sorted(data_dir.rglob("episode_*.parquet"))
    expected = info.get("total_episodes", 0)
    if len(parquet_files) == expected:
        result.ok(f"Found {len(parquet_files)} parquet files (matches total_episodes)")
    else:
        result.fail(f"Found {len(parquet_files)} parquet files, expected {expected}")

    total_rows = 0
    for pf in parquet_files:
        table = pq.read_table(pf)
        total_rows += table.num_rows

        # Check essential columns
        for col in ["observation.state", "action", "episode_index", "frame_index",
                     "timestamp", "next.done", "index"]:
            if col in table.column_names:
                pass  # fine
            else:
                result.fail(f"{pf.name} missing column '{col}'")
                break
        else:
            result.ok(f"{pf.name}: {table.num_rows} rows, schema OK")

    if total_rows == info.get("total_frames", -1):
        result.ok(f"Total parquet rows ({total_rows}) matches total_frames")
    else:
        result.fail(f"Total parquet rows ({total_rows}) != total_frames ({info.get('total_frames')})")


def validate_videos(root: Path, info: dict, result: ValidationResult) -> None:
    """Validate video files existence and readability."""
    print("\n--- Video Validation ---")
    videos_dir = root / "videos"

    if not videos_dir.exists():
        result.warn("videos/ directory missing (may be a parquet-only dataset)")
        return

    features = info.get("features", {})
    camera_features = [k for k in features if k.startswith("observation.images.")]
    total_episodes = info.get("total_episodes", 0)

    for cam_feat in camera_features:
        cam_dir = videos_dir / cam_feat
        if not cam_dir.exists():
            result.fail(f"Video directory missing: {cam_feat}")
            continue

        mp4_files = sorted(cam_dir.rglob("*.mp4"))
        if len(mp4_files) == total_episodes:
            result.ok(f"{cam_feat}: {len(mp4_files)} videos (matches total_episodes)")
        else:
            result.fail(f"{cam_feat}: {len(mp4_files)} videos, expected {total_episodes}")

        # Check first video is readable
        if mp4_files:
            cap = cv2.VideoCapture(str(mp4_files[0]))
            if cap.isOpened():
                n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = cap.get(cv2.CAP_PROP_FPS)
                w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
                h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
                result.ok(f"{mp4_files[0].name}: {n_frames}f, {w}x{h}@{fps:.0f}fps")

                # Check FPS matches info.json
                expected_fps = info.get("fps", 50)
                if abs(fps - expected_fps) > 1.0:
                    result.warn(f"Video FPS {fps:.1f} != info.json fps {expected_fps}")
            else:
                result.fail(f"Cannot open {mp4_files[0].name}")
            cap.release()


def validate_consistency(root: Path, info: dict, result: ValidationResult) -> None:
    """Cross-validate data between parquet files and episodes metadata."""
    print("\n--- Cross-Validation ---")
    meta = root / "meta"
    episodes_path = meta / "episodes.jsonl"

    if not episodes_path.exists():
        return

    episodes = [json.loads(line) for line in episodes_path.read_text().strip().splitlines()]
    data_dir = root / "data"

    for ep in episodes:
        ep_idx = ep["episode_index"]
        ep_len = ep["length"]

        # Find parquet
        found = False
        for chunk_dir in sorted(data_dir.iterdir()) if data_dir.exists() else []:
            pf = chunk_dir / f"episode_{ep_idx:06d}.parquet"
            if pf.exists():
                table = pq.read_table(pf)
                if table.num_rows == ep_len:
                    result.ok(f"Episode {ep_idx}: parquet rows ({table.num_rows}) == "
                              f"episodes.jsonl length ({ep_len})")
                else:
                    result.fail(f"Episode {ep_idx}: parquet rows ({table.num_rows}) != "
                                f"episodes.jsonl length ({ep_len})")
                found = True
                break

        if not found:
            result.fail(f"Episode {ep_idx}: no parquet file found")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Validate a LeRobot v2.0 dataset.")
    parser.add_argument("dataset_dir", type=str, help="Path to dataset root directory")
    args = parser.parse_args()

    root = Path(args.dataset_dir)
    if not root.exists():
        print(f"ERROR: {root} does not exist")
        sys.exit(1)

    result = ValidationResult()
    info = validate_metadata(root, result)

    if info:
        validate_parquet(root, info, result)
        validate_videos(root, info, result)
        validate_consistency(root, info, result)

    success = result.summary()
    sys.exit(0 if success else 1)

