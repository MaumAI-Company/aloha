#!/usr/bin/env python3
"""
Example: Generate a synthetic LeRobot v2.0 dataset for ALOHA 2.

Creates a complete dataset with sinusoidal joint trajectories and
synthetic camera frames — no hardware or ROS 2 required.

This is useful for:
- Testing downstream training pipelines
- Validating dataset loading code
- Understanding the LeRobot data format

Usage:
    python3 example_generate_sample_dataset.py [--output_dir /tmp/sample_dataset] [--num_episodes 3]
"""

import argparse
import sys
from pathlib import Path

import cv2
import numpy as np

# Add parent directories to import the recorder module
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from record_episodes_lerobot import (
    MOTOR_NAMES,
    VIDEO_CODEC,
    VIDEO_FPS,
    RunningStats,
    build_features,
    build_info,
    write_metadata,
)

import pyarrow as pa
import pyarrow.parquet as pq


def generate_sinusoidal_trajectory(
    num_frames: int,
    num_joints: int = 14,
    amplitude: float = 0.5,
    freq_hz: float = 0.5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate smooth sinusoidal joint trajectories.

    Returns:
        Tuple of (states, actions) each shaped (num_frames, num_joints).
        Actions are the finite-difference of states (velocity-like).
    """
    rng = np.random.default_rng(seed)
    t = np.linspace(0, num_frames / VIDEO_FPS, num_frames, dtype=np.float64)

    # Per-joint random phase and frequency offsets
    phases = rng.uniform(0, 2 * np.pi, size=num_joints)
    freq_offsets = rng.uniform(0.8, 1.2, size=num_joints)

    states = np.zeros((num_frames, num_joints), dtype=np.float32)
    for j in range(num_joints):
        states[:, j] = amplitude * np.sin(
            2 * np.pi * freq_hz * freq_offsets[j] * t + phases[j]
        ).astype(np.float32)

    # Actions: shifted state (leader arm positions one step ahead)
    actions = np.roll(states, -1, axis=0).copy()
    actions[-1] = states[-1]  # last action same as last state

    return states, actions


def generate_synthetic_frame(
    frame_idx: int, height: int = 480, width: int = 640, cam_id: int = 0,
) -> np.ndarray:
    """Generate a synthetic camera frame with color gradient and text.

    Each camera gets a different base color. The gradient shifts with frame_idx
    to simulate motion.
    """
    base_colors = [
        (0.2, 0.6, 1.0),   # blue-ish
        (1.0, 0.4, 0.2),   # orange-ish
        (0.2, 1.0, 0.4),   # green-ish
        (1.0, 0.8, 0.2),   # yellow-ish
    ]
    r, g, b = base_colors[cam_id % len(base_colors)]

    # Horizontal gradient that shifts with frame
    x = np.linspace(0, 1, width, dtype=np.float32)
    shift = (frame_idx % 100) / 100.0
    gradient = np.clip(np.sin(2 * np.pi * (x + shift)), 0, 1)

    frame = np.zeros((height, width, 3), dtype=np.uint8)
    for row in range(height):
        row_factor = row / height
        frame[row, :, 0] = (gradient * r * 255 * row_factor).astype(np.uint8)
        frame[row, :, 1] = (gradient * g * 255 * row_factor).astype(np.uint8)
        frame[row, :, 2] = (gradient * b * 255 * row_factor).astype(np.uint8)

    # Add frame number text overlay
    cv2.putText(
        frame, f"cam{cam_id} f{frame_idx:04d}",
        (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2,
    )
    return frame


def save_synthetic_episode(
    dataset_root: Path,
    episode_idx: int,
    global_frame_offset: int,
    task_index: int,
    states: np.ndarray,
    actions: np.ndarray,
    camera_names: list[str],
    seed: int = 0,
) -> int:
    """Save one synthetic episode (parquet + MP4 videos).

    Mirrors the structure of record_episodes_lerobot.save_episode_parquet()
    but uses synthetic frames instead of real camera data.
    """
    chunk_idx = episode_idx // 1000
    num_frames = len(actions)

    # ---- Write MP4 videos ----
    for cam_id, cam in enumerate(camera_names):
        video_dir = (
            dataset_root / "videos" / f"observation.images.{cam}"
            / f"chunk-{chunk_idx:03d}"
        )
        video_dir.mkdir(parents=True, exist_ok=True)
        video_path = video_dir / f"episode_{episode_idx:06d}.mp4"

        fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
        writer = cv2.VideoWriter(str(video_path), fourcc, VIDEO_FPS, (640, 480))
        for frame_idx in range(num_frames):
            frame = generate_synthetic_frame(frame_idx, cam_id=cam_id)
            frame_bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
            writer.write(frame_bgr)
        writer.release()
        print(f"  Video: {video_path} ({num_frames} frames)")

    # ---- Build parquet columns ----
    frame_indices = np.arange(num_frames, dtype=np.int64)
    global_indices = np.arange(
        global_frame_offset, global_frame_offset + num_frames, dtype=np.int64
    )
    timestamps = (frame_indices / VIDEO_FPS).astype(np.float32)
    done_flags = np.zeros(num_frames, dtype=bool)
    done_flags[-1] = True
    efforts = np.zeros_like(states, dtype=np.float32)

    table_dict = {
        "observation.state": [states[i].tolist() for i in range(num_frames)],
        "observation.effort": [efforts[i].tolist() for i in range(num_frames)],
        "action": [actions[i].tolist() for i in range(num_frames)],
        "episode_index": np.full(num_frames, episode_idx, dtype=np.int64).tolist(),
        "frame_index": frame_indices.tolist(),
        "timestamp": timestamps.tolist(),
        "next.done": done_flags.tolist(),
        "index": global_indices.tolist(),
        "task_index": np.full(num_frames, task_index, dtype=np.int64).tolist(),
    }

    for cam in camera_names:
        video_rel = (
            f"videos/observation.images.{cam}"
            f"/chunk-{chunk_idx:03d}/episode_{episode_idx:06d}.mp4"
        )
        table_dict[f"observation.images.{cam}"] = [
            {"path": video_rel, "timestamp": float(timestamps[i])}
            for i in range(num_frames)
        ]

    # ---- Convert to pyarrow Table ----
    schema_fields = []
    arrays = []

    for col in ["observation.state", "observation.effort", "action"]:
        schema_fields.append(pa.field(col, pa.list_(pa.float32())))
        arrays.append(pa.array(table_dict[col], type=pa.list_(pa.float32())))

    for col, atype in [
        ("episode_index", pa.int64()), ("frame_index", pa.int64()),
        ("timestamp", pa.float32()), ("next.done", pa.bool_()),
        ("index", pa.int64()), ("task_index", pa.int64()),
    ]:
        schema_fields.append(pa.field(col, atype))
        arrays.append(pa.array(table_dict[col], type=atype))

    video_struct = pa.struct([pa.field("path", pa.string()), pa.field("timestamp", pa.float64())])
    for cam in camera_names:
        col = f"observation.images.{cam}"
        schema_fields.append(pa.field(col, video_struct))
        arrays.append(pa.array(table_dict[col], type=video_struct))

    table = pa.table(arrays, schema=pa.schema(schema_fields))
    parquet_dir = dataset_root / "data" / f"chunk-{chunk_idx:03d}"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = parquet_dir / f"episode_{episode_idx:06d}.parquet"
    pq.write_table(table, parquet_path)
    print(f"  Parquet: {parquet_path} ({num_frames} rows)")

    return num_frames


def main():
    parser = argparse.ArgumentParser(description="Generate a synthetic LeRobot v2.0 dataset.")
    parser.add_argument("--output_dir", type=str, default="/tmp/aloha_sample_lerobot_dataset",
                        help="Output directory for the dataset")
    parser.add_argument("--num_episodes", type=int, default=3,
                        help="Number of episodes to generate")
    parser.add_argument("--frames_per_episode", type=int, default=100,
                        help="Number of frames per episode (at 50Hz = 2 seconds)")
    parser.add_argument("--repo_id", type=str, default="sample/aloha_synthetic",
                        help="Repo ID for metadata")
    parser.add_argument("--task_description", type=str,
                        default="synthetic sinusoidal joint trajectory demo",
                        help="Task description string")
    args = parser.parse_args()

    dataset_root = Path(args.output_dir)
    camera_names = ["cam_high", "cam_left_wrist", "cam_right_wrist", "cam_low"]
    stats = RunningStats()
    episode_lengths: list[int] = []
    global_frame_offset = 0

    print(f"Generating {args.num_episodes} episodes with {args.frames_per_episode} frames each")
    print(f"Output: {dataset_root}\n")

    for ep_idx in range(args.num_episodes):
        print(f"--- Episode {ep_idx} ---")
        states, actions = generate_sinusoidal_trajectory(
            num_frames=args.frames_per_episode,
            seed=ep_idx * 100,
        )

        nf = save_synthetic_episode(
            dataset_root=dataset_root,
            episode_idx=ep_idx,
            global_frame_offset=global_frame_offset,
            task_index=0,
            states=states,
            actions=actions,
            camera_names=camera_names,
            seed=ep_idx,
        )

        # Update stats
        stats.update("observation.state", states)
        stats.update("observation.effort", np.zeros_like(states))
        stats.update("action", actions)

        episode_lengths.append(nf)
        global_frame_offset += nf

    # Write metadata
    print("\n--- Writing metadata ---")
    write_metadata(
        dataset_root=dataset_root,
        repo_id=args.repo_id,
        camera_names=camera_names,
        task_description=args.task_description,
        episode_lengths=episode_lengths,
        stats=stats,
    )

    print(f"\n✅ Dataset generated: {dataset_root}")
    print(f"   Episodes: {args.num_episodes}")
    print(f"   Total frames: {global_frame_offset}")
    print(f"   Cameras: {camera_names}")


if __name__ == "__main__":
    main()


