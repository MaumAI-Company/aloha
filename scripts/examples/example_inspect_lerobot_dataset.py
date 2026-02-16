#!/usr/bin/env python3
"""
Example: Inspect a LeRobot v2.0 dataset recorded by ALOHA 2.

Reads and prints metadata, episode statistics, parquet contents,
and optionally displays video frames from the dataset.

Usage:
    python3 example_inspect_lerobot_dataset.py /path/to/dataset [--show-frames]
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq


def inspect_metadata(dataset_root: Path) -> None:
    """Print all metadata files."""
    meta_dir = dataset_root / "meta"
    if not meta_dir.exists():
        print(f"ERROR: No meta/ directory found at {meta_dir}")
        sys.exit(1)

    # ---- info.json ----
    info_path = meta_dir / "info.json"
    if info_path.exists():
        info = json.loads(info_path.read_text())
        print("=" * 60)
        print("info.json")
        print("=" * 60)
        print(f"  Codebase version: {info.get('codebase_version')}")
        print(f"  Robot type:       {info.get('robot_type')}")
        print(f"  Repo ID:          {info.get('repo_id')}")
        print(f"  Total episodes:   {info.get('total_episodes')}")
        print(f"  Total frames:     {info.get('total_frames')}")
        print(f"  FPS:              {info.get('fps')}")
        print(f"  Chunks size:      {info.get('chunks_size')}")
        print(f"  Splits:           {info.get('splits')}")
        print(f"  Features ({len(info.get('features', {}))} total):")
        for feat_name, feat_info in info.get("features", {}).items():
            dtype = feat_info.get("dtype", "?")
            shape = feat_info.get("shape", "?")
            print(f"    {feat_name}: dtype={dtype}, shape={shape}")
    else:
        print(f"WARNING: {info_path} not found")

    # ---- tasks.jsonl ----
    tasks_path = meta_dir / "tasks.jsonl"
    if tasks_path.exists():
        print(f"\ntasks.jsonl")
        print("-" * 40)
        for line in tasks_path.read_text().strip().splitlines():
            task = json.loads(line)
            print(f"  Task {task['task_index']}: {task['task']}")

    # ---- episodes.jsonl ----
    episodes_path = meta_dir / "episodes.jsonl"
    if episodes_path.exists():
        print(f"\nepisodes.jsonl")
        print("-" * 40)
        for line in episodes_path.read_text().strip().splitlines():
            ep = json.loads(line)
            print(f"  Episode {ep['episode_index']}: {ep['length']} frames, tasks={ep.get('tasks')}")

    # ---- stats.json ----
    stats_path = meta_dir / "stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text())
        print(f"\nstats.json ({len(stats)} features)")
        print("-" * 40)
        for feat_name, feat_stats in stats.items():
            min_v = feat_stats.get("min", [])
            max_v = feat_stats.get("max", [])
            count = feat_stats.get("count", [])
            if len(min_v) <= 3:
                print(f"  {feat_name}: min={min_v}, max={max_v}, count={count}")
            else:
                print(f"  {feat_name}: min=[{min_v[0]:.4f}..{min_v[-1]:.4f}], "
                      f"max=[{max_v[0]:.4f}..{max_v[-1]:.4f}], count={count}")


def inspect_parquet(dataset_root: Path, max_episodes: int = 3) -> None:
    """Read and print parquet file contents."""
    data_dir = dataset_root / "data"
    if not data_dir.exists():
        print(f"\nNo data/ directory found.")
        return

    parquet_files = sorted(data_dir.rglob("episode_*.parquet"))
    print(f"\n{'=' * 60}")
    print(f"Parquet files: {len(parquet_files)} found")
    print("=" * 60)

    for pf in parquet_files[:max_episodes]:
        table = pq.read_table(pf)
        print(f"\n  {pf.relative_to(dataset_root)}: {table.num_rows} rows, {table.num_columns} columns")
        print(f"  Columns: {table.column_names}")
        if "observation.state" in table.column_names:
            states = np.array(table.column("observation.state").to_pylist())
            print(f"  observation.state: shape={states.shape}, "
                  f"range=[{states.min():.4f}, {states.max():.4f}]")
        if "action" in table.column_names:
            actions = np.array(table.column("action").to_pylist())
            print(f"  action: shape={actions.shape}, "
                  f"range=[{actions.min():.4f}, {actions.max():.4f}]")


def show_video_frames(dataset_root: Path, max_cams: int = 2) -> None:
    """Display first frame from each camera video."""
    videos_dir = dataset_root / "videos"
    if not videos_dir.exists():
        print(f"\nNo videos/ directory found.")
        return

    mp4_files = sorted(videos_dir.rglob("*.mp4"))
    print(f"\n{'=' * 60}")
    print(f"Video files: {len(mp4_files)} found")
    print("=" * 60)

    for vf in mp4_files[:max_cams]:
        cap = cv2.VideoCapture(str(vf))
        fps = cap.get(cv2.CAP_PROP_FPS)
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"  {vf.relative_to(dataset_root)}: {n_frames} frames, "
              f"{w}x{h} @ {fps:.0f}fps")
        ret, frame = cap.read()
        if ret:
            cv2.imshow(str(vf.name), frame)
        cap.release()

    if mp4_files:
        print("\nPress any key to close windows...")
        cv2.waitKey(0)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inspect a LeRobot v2.0 dataset.")
    parser.add_argument("dataset_dir", type=str, help="Path to dataset root directory")
    parser.add_argument("--show-frames", action="store_true", help="Show video frames in GUI window")
    args = parser.parse_args()

    root = Path(args.dataset_dir)
    if not root.exists():
        print(f"ERROR: {root} does not exist")
        sys.exit(1)

    inspect_metadata(root)
    inspect_parquet(root)
    if args.show_frames:
        show_video_frames(root)
    print("\nDone.")

