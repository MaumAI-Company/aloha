#!/usr/bin/env python3
"""
Example: Visualize a LeRobot v2.0 episode recorded by ALOHA 2.

Generates matplotlib plots of joint trajectories, action commands,
and optionally displays video frames from cameras.

Usage:
    python3 example_visualize_lerobot_episode.py /path/to/dataset --episode 0 [--save-plots]
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

# Motor names for axis labels (14-dim: 7 per arm)
MOTOR_NAMES = [
    "L waist", "L shoulder", "L elbow", "L forearm", "L wrist_a", "L wrist_r", "L grip",
    "R waist", "R shoulder", "R elbow", "R forearm", "R wrist_a", "R wrist_r", "R grip",
]


def load_episode(dataset_root: Path, episode_idx: int) -> dict:
    """Load a single episode from parquet file.

    Returns dict with keys: state, action, effort, timestamps, episode_index.
    """
    # Scan all chunks for this episode
    data_dir = dataset_root / "data"
    parquet_path = None
    for chunk_dir in sorted(data_dir.iterdir()):
        candidate = chunk_dir / f"episode_{episode_idx:06d}.parquet"
        if candidate.exists():
            parquet_path = candidate
            break

    if parquet_path is None:
        print(f"ERROR: episode_{episode_idx:06d}.parquet not found in {data_dir}")
        sys.exit(1)

    table = pq.read_table(parquet_path)
    result = {
        "timestamps": np.array(table.column("timestamp").to_pylist(), dtype=np.float32),
        "frame_index": np.array(table.column("frame_index").to_pylist(), dtype=np.int64),
        "done": np.array(table.column("next.done").to_pylist(), dtype=bool),
    }

    if "observation.state" in table.column_names:
        result["state"] = np.array(table.column("observation.state").to_pylist(), dtype=np.float32)
    if "action" in table.column_names:
        result["action"] = np.array(table.column("action").to_pylist(), dtype=np.float32)
    if "observation.effort" in table.column_names:
        result["effort"] = np.array(table.column("observation.effort").to_pylist(), dtype=np.float32)

    return result


def plot_joint_trajectories(episode: dict, episode_idx: int, save_path: Path | None = None):
    """Plot joint position and action trajectories for all 14 joints."""
    try:
        import matplotlib
        matplotlib.use("Agg" if save_path else "TkAgg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("WARNING: matplotlib not available, skipping plots")
        return

    t = episode["timestamps"]
    fig, axes = plt.subplots(4, 4, figsize=(20, 12), sharex=True)
    fig.suptitle(f"Episode {episode_idx} — Joint Trajectories", fontsize=14)

    for j in range(14):
        ax = axes[j // 4, j % 4]

        if "state" in episode:
            ax.plot(t, episode["state"][:, j], label="state (qpos)", linewidth=1.2, alpha=0.9)
        if "action" in episode:
            ax.plot(t, episode["action"][:, j], label="action", linewidth=0.8, alpha=0.7,
                    linestyle="--")
        ax.set_title(MOTOR_NAMES[j], fontsize=9)
        ax.tick_params(labelsize=7)
        ax.grid(True, alpha=0.3)
        if j == 0:
            ax.legend(fontsize=7)

    # Hide unused subplots (14 joints in 4x4 grid = 2 unused)
    for idx in range(14, 16):
        axes[idx // 4, idx % 4].set_visible(False)

    for ax in axes[-1]:
        if ax.get_visible():
            ax.set_xlabel("Time (s)", fontsize=8)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved joint trajectory plot: {save_path}")
    else:
        plt.show()
    plt.close()




def plot_effort(episode: dict, episode_idx: int, save_path: Path | None = None):
    """Plot joint effort trajectories."""
    if "effort" not in episode:
        print("  No effort data — skipping effort plot")
        return

    try:
        import matplotlib
        matplotlib.use("Agg" if save_path else "TkAgg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("WARNING: matplotlib not available, skipping plots")
        return

    t = episode["timestamps"]
    fig, axes = plt.subplots(2, 7, figsize=(20, 6), sharex=True)
    fig.suptitle(f"Episode {episode_idx} — Joint Efforts", fontsize=14)

    for j in range(14):
        ax = axes[j // 7, j % 7]
        ax.plot(t, episode["effort"][:, j], color="tab:red", linewidth=0.8)
        ax.set_title(MOTOR_NAMES[j], fontsize=8)
        ax.tick_params(labelsize=6)
        ax.grid(True, alpha=0.3)

    for ax in axes[-1]:
        ax.set_xlabel("Time (s)", fontsize=7)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved effort plot: {save_path}")
    else:
        plt.show()
    plt.close()


def show_video_snapshots(
    dataset_root: Path, episode_idx: int, num_snapshots: int = 5,
    save_path: Path | None = None,
):
    """Show evenly-spaced snapshots from each camera video."""
    videos_dir = dataset_root / "videos"
    if not videos_dir.exists():
        print("  No videos directory — skipping video snapshots")
        return

    try:
        import matplotlib
        matplotlib.use("Agg" if save_path else "TkAgg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("WARNING: matplotlib not available, skipping video snapshots")
        return

    # Find all camera video files for this episode
    cam_dirs = sorted([d for d in videos_dir.iterdir() if d.is_dir()])
    video_files = []
    for cam_dir in cam_dirs:
        for mp4 in cam_dir.rglob(f"episode_{episode_idx:06d}.mp4"):
            video_files.append((cam_dir.name, mp4))

    if not video_files:
        print(f"  No video files found for episode {episode_idx}")
        return

    num_cams = len(video_files)
    fig, axes = plt.subplots(num_cams, num_snapshots, figsize=(3 * num_snapshots, 3 * num_cams))
    if num_cams == 1:
        axes = axes[np.newaxis, :]
    fig.suptitle(f"Episode {episode_idx} — Video Snapshots", fontsize=14)

    for row, (cam_name, vf) in enumerate(video_files):
        cap = cv2.VideoCapture(str(vf))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames == 0:
            cap.release()
            continue

        indices = np.linspace(0, total_frames - 1, num_snapshots, dtype=int)
        for col, fidx in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
            ret, frame = cap.read()
            if ret:
                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                axes[row, col].imshow(frame_rgb)
            axes[row, col].set_title(f"f={fidx}", fontsize=7)
            axes[row, col].axis("off")
        axes[row, 0].set_ylabel(cam_name.replace("observation.images.", ""), fontsize=8)
        cap.release()

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved video snapshots: {save_path}")
    else:
        plt.show()
    plt.close()


def print_episode_summary(episode: dict, episode_idx: int) -> None:
    """Print a text summary of episode statistics."""
    print(f"\n{'=' * 60}")
    print(f"Episode {episode_idx} Summary")
    print(f"{'=' * 60}")
    print(f"  Frames:    {len(episode['timestamps'])}")
    print(f"  Duration:  {episode['timestamps'][-1]:.2f}s")

    if "state" in episode:
        s = episode["state"]
        print(f"  State:     shape={s.shape}, range=[{s.min():.4f}, {s.max():.4f}]")
    if "action" in episode:
        a = episode["action"]
        print(f"  Action:    shape={a.shape}, range=[{a.min():.4f}, {a.max():.4f}]")
    if "effort" in episode:
        e = episode["effort"]
        print(f"  Effort:    shape={e.shape}, range=[{e.min():.4f}, {e.max():.4f}]")

    # State-action difference
    if "state" in episode and "action" in episode:
        diff = np.abs(episode["state"] - episode["action"])
        print(f"  |S-A| max: {diff.max():.6f}, mean: {diff.mean():.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize a LeRobot v2.0 episode.")
    parser.add_argument("dataset_dir", type=str, help="Path to dataset root directory")
    parser.add_argument("--episode", type=int, default=0, help="Episode index to visualize")
    parser.add_argument("--save-plots", action="store_true",
                        help="Save plots as PNG instead of showing interactive windows")
    args = parser.parse_args()

    root = Path(args.dataset_dir)
    if not root.exists():
        print(f"ERROR: {root} does not exist")
        sys.exit(1)

    episode = load_episode(root, args.episode)
    print_episode_summary(episode, args.episode)

    save_dir = root / "plots" if args.save_plots else None
    if save_dir:
        save_dir.mkdir(parents=True, exist_ok=True)

    plot_joint_trajectories(
        episode, args.episode,
        save_path=save_dir / f"joints_ep{args.episode:04d}.png" if save_dir else None,
    )
    plot_effort(
        episode, args.episode,
        save_path=save_dir / f"effort_ep{args.episode:04d}.png" if save_dir else None,
    )
    show_video_snapshots(
        root, args.episode,
        save_path=save_dir / f"video_ep{args.episode:04d}.png" if save_dir else None,
    )

    print("\nDone.")
