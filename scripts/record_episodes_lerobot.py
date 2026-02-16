#!/usr/bin/env python3
"""
Record ALOHA 2 master arm teleoperation episodes in LeRobot v2.0 dataset format.

Outputs a directory structure compatible with HuggingFace LeRobot:
    <dataset_root>/
    ├── data/
    │   └── chunk-000/
    │       └── episode_000000.parquet  (per-frame tabular data)
    ├── videos/
    │   └── observation.images.<cam>/
    │       └── chunk-000/
    │           └── episode_000000.mp4
    └── meta/
        ├── info.json
        ├── stats.json
        ├── episodes.jsonl
        └── tasks.jsonl

Usage:
    python3 record_episodes_lerobot.py --task_name aloha_stationary_dummy [--repo_id user/dataset] [-g]
"""

import argparse
import json
import logging
import os
import signal
import time
from functools import partial
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from tqdm import tqdm

from aloha.constants import (
    DATA_DIR,
    FOLLOWER_GRIPPER_JOINT_OPEN,
    FPS,
    FREQ_THRESHOLD,
    IS_MOBILE,
    RECORD_MOVING_TIME,
    TASK_CONFIGS,
)
from aloha.real_env import get_action, make_real_env
from aloha.robot_utils import (
    disable_gravity_compensation,
    move_grippers,
    opening_ceremony,
    torque_on,
)
from interbotix_common_modules.common_robot.robot import (
    create_interbotix_global_node,
    robot_shutdown,
    robot_startup,
)
from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS

_logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# LeRobot ALOHA motor naming convention (14-dim action/state)
# ---------------------------------------------------------------------------
MOTOR_NAMES = [
    "left_waist", "left_shoulder", "left_elbow", "left_forearm_roll",
    "left_wrist_angle", "left_wrist_rotate", "left_gripper",
    "right_waist", "right_shoulder", "right_elbow", "right_forearm_roll",
    "right_wrist_angle", "right_wrist_rotate", "right_gripper",
]

# LeRobot dataset format version
CODEBASE_VERSION = "v2.0"

# Video encoding settings
VIDEO_CODEC = "mp4v"
VIDEO_FPS = FPS  # 50


# ---------------------------------------------------------------------------
# Metadata helpers
# ---------------------------------------------------------------------------
def build_features(camera_names: list[str]) -> dict:
    """Build the LeRobot features schema dict for info.json."""
    features: dict = {}

    # Per-camera video features
    for cam in camera_names:
        features[f"observation.images.{cam}"] = {
            "dtype": "video",
            "shape": [480, 640, 3],
            "names": ["height", "width", "channel"],
            "video_info": {
                "video.fps": float(VIDEO_FPS),
                "video.codec": VIDEO_CODEC,
                "video.pix_fmt": "yuv420p",
                "video.is_depth_map": False,
                "has_audio": False,
            },
        }

    # Observation state (follower joint positions, 14-dim)
    features["observation.state"] = {
        "dtype": "float32",
        "shape": [14],
        "names": {"motors": MOTOR_NAMES},
    }

    # Observation effort (follower joint efforts, 14-dim)
    features["observation.effort"] = {
        "dtype": "float32",
        "shape": [14],
        "names": {"motors": MOTOR_NAMES},
    }

    # Action (leader joint commands, 14-dim)
    features["action"] = {
        "dtype": "float32",
        "shape": [14],
        "names": {"motors": MOTOR_NAMES},
    }

    # Standard LeRobot bookkeeping columns
    for col_name, col_dtype in [
        ("episode_index", "int64"),
        ("frame_index", "int64"),
        ("timestamp", "float32"),
        ("next.done", "bool"),
        ("index", "int64"),
        ("task_index", "int64"),
    ]:
        features[col_name] = {
            "dtype": col_dtype,
            "shape": [1],
            "names": None,
        }

    return features


def build_info(
    repo_id: str,
    camera_names: list[str],
    total_episodes: int = 0,
    total_frames: int = 0,
    total_tasks: int = 1,
) -> dict:
    """Build the top-level info.json dict."""
    return {
        "codebase_version": CODEBASE_VERSION,
        "robot_type": "aloha",
        "total_episodes": total_episodes,
        "total_frames": total_frames,
        "total_tasks": total_tasks,
        "chunks_size": 1000,
        "fps": FPS,
        "splits": {"train": f"0:{total_episodes}"},
        "data_path": "data/chunk-{chunk_index:03d}/episode_{episode_index:06d}.parquet",
        "video_path": (
            "videos/{video_key}/chunk-{chunk_index:03d}/episode_{episode_index:06d}.mp4"
        ),
        "repo_id": repo_id,
        "features": build_features(camera_names),
    }



# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------
class RunningStats:
    """Accumulates min/max/mean/std/count across episodes for each feature."""

    def __init__(self):
        self._stats: dict[str, dict] = {}

    def update(self, key: str, values: np.ndarray):
        """Update running statistics with a new batch of values.

        Args:
            key: Feature name (e.g. 'observation.state', 'action').
            values: Array of shape (T, D) or (T,).
        """
        values = np.asarray(values, dtype=np.float64)
        if values.ndim == 1:
            values = values.reshape(-1, 1)

        batch_min = values.min(axis=0)
        batch_max = values.max(axis=0)
        batch_sum = values.sum(axis=0)
        batch_sum_sq = (values ** 2).sum(axis=0)
        batch_count = values.shape[0]

        if key not in self._stats:
            self._stats[key] = {
                "min": batch_min.copy(),
                "max": batch_max.copy(),
                "sum": batch_sum.copy(),
                "sum_sq": batch_sum_sq.copy(),
                "count": batch_count,
            }
        else:
            s = self._stats[key]
            s["min"] = np.minimum(s["min"], batch_min)
            s["max"] = np.maximum(s["max"], batch_max)
            s["sum"] += batch_sum
            s["sum_sq"] += batch_sum_sq
            s["count"] += batch_count

    def to_dict(self) -> dict:
        """Export as a JSON-serialisable dict matching LeRobot stats.json."""
        out = {}
        for key, s in self._stats.items():
            mean = s["sum"] / s["count"]
            variance = (s["sum_sq"] / s["count"]) - (mean ** 2)
            std = np.sqrt(np.maximum(variance, 0.0))
            out[key] = {
                "min": s["min"].tolist(),
                "max": s["max"].tolist(),
                "mean": mean.tolist(),
                "std": std.tolist(),
                "count": [int(s["count"])],
            }
        return out


# ---------------------------------------------------------------------------
# Episode saving
# ---------------------------------------------------------------------------
def save_episode_parquet(
    dataset_root: Path,
    episode_idx: int,
    global_frame_offset: int,
    task_index: int,
    actions: list[np.ndarray],
    timesteps: list,
    camera_names: list[str],
) -> int:
    """Save one episode as a parquet file + per-camera MP4 videos.

    Args:
        dataset_root: Root directory of the LeRobot dataset.
        episode_idx: Index of the current episode.
        global_frame_offset: Global frame counter offset from previous episodes.
        task_index: Task index for this episode.
        actions: List of 14-dim action arrays (length T).
        timesteps: List of dm_env.TimeStep objects (length T+1, first is from reset).
        camera_names: Camera names to record.

    Returns:
        Number of frames saved (T).
    """
    chunk_idx = episode_idx // 1000
    num_frames = len(actions)  # T

    # ---- Collect per-frame data ----
    qpos_list = []
    effort_list = []
    image_buffers: dict[str, list[np.ndarray]] = {cam: [] for cam in camera_names}

    # timesteps[0..T-1] are paired with actions[0..T-1]
    for action, ts in zip(actions, timesteps):
        qpos_list.append(ts.observation["qpos"].astype(np.float32))
        effort_list.append(ts.observation["effort"].astype(np.float32))
        for cam in camera_names:
            image_buffers[cam].append(ts.observation["images"][cam])

    qpos_arr = np.array(qpos_list, dtype=np.float32)     # (T, 14)
    effort_arr = np.array(effort_list, dtype=np.float32)  # (T, 14)
    action_arr = np.array(actions, dtype=np.float32)      # (T, 14)

    # ---- Write MP4 videos ----
    for cam in camera_names:
        video_dir = (
            dataset_root / "videos" / f"observation.images.{cam}"
            / f"chunk-{chunk_idx:03d}"
        )
        video_dir.mkdir(parents=True, exist_ok=True)
        video_path = video_dir / f"episode_{episode_idx:06d}.mp4"

        fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
        writer = cv2.VideoWriter(str(video_path), fourcc, VIDEO_FPS, (640, 480))
        for frame_rgb in image_buffers[cam]:
            # OpenCV expects BGR
            frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
            writer.write(frame_bgr)
        writer.release()
        print(f"  Saved video: {video_path} ({num_frames} frames)")

    # ---- Build parquet columns ----
    frame_indices = np.arange(num_frames, dtype=np.int64)
    global_indices = np.arange(
        global_frame_offset, global_frame_offset + num_frames, dtype=np.int64
    )
    timestamps_col = (frame_indices / FPS).astype(np.float32)
    done_flags = np.zeros(num_frames, dtype=bool)
    done_flags[-1] = True

    table_dict: dict[str, list] = {
        "observation.state": [qpos_arr[i].tolist() for i in range(num_frames)],
        "observation.effort": [effort_arr[i].tolist() for i in range(num_frames)],
        "action": [action_arr[i].tolist() for i in range(num_frames)],
        "episode_index": np.full(num_frames, episode_idx, dtype=np.int64).tolist(),
        "frame_index": frame_indices.tolist(),
        "timestamp": timestamps_col.tolist(),
        "next.done": done_flags.tolist(),
        "index": global_indices.tolist(),
        "task_index": np.full(num_frames, task_index, dtype=np.int64).tolist(),
    }

    # Add video path references for each camera
    for cam in camera_names:
        video_rel = (
            f"videos/observation.images.{cam}"
            f"/chunk-{chunk_idx:03d}/episode_{episode_idx:06d}.mp4"
        )
        table_dict[f"observation.images.{cam}"] = [
            {"path": video_rel, "timestamp": float(timestamps_col[i])}
            for i in range(num_frames)
        ]

    # ---- Convert to pyarrow Table ----
    schema_fields = []
    arrays = []

    # Numeric list columns (state, effort, action)
    for col_name in ["observation.state", "observation.effort", "action"]:
        schema_fields.append(pa.field(col_name, pa.list_(pa.float32())))
        arrays.append(pa.array(table_dict[col_name], type=pa.list_(pa.float32())))

    # Scalar columns
    for col_name, arrow_type in [
        ("episode_index", pa.int64()),
        ("frame_index", pa.int64()),
        ("timestamp", pa.float32()),
        ("next.done", pa.bool_()),
        ("index", pa.int64()),
        ("task_index", pa.int64()),
    ]:
        schema_fields.append(pa.field(col_name, arrow_type))
        arrays.append(pa.array(table_dict[col_name], type=arrow_type))

    # Video reference columns (struct with path + timestamp)
    video_struct_type = pa.struct([
        pa.field("path", pa.string()),
        pa.field("timestamp", pa.float64()),
    ])
    for cam in camera_names:
        col_name = f"observation.images.{cam}"
        schema_fields.append(pa.field(col_name, video_struct_type))
        arrays.append(pa.array(table_dict[col_name], type=video_struct_type))

    schema = pa.schema(schema_fields)
    table = pa.table(arrays, schema=schema)

    # Write parquet
    parquet_dir = dataset_root / "data" / f"chunk-{chunk_idx:03d}"
    parquet_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = parquet_dir / f"episode_{episode_idx:06d}.parquet"
    pq.write_table(table, parquet_path)
    print(f"  Saved parquet: {parquet_path} ({num_frames} rows)")

    return num_frames


def write_metadata(
    dataset_root: Path,
    repo_id: str,
    camera_names: list[str],
    task_description: str,
    episode_lengths: list[int],
    stats: RunningStats,
):
    """Write all LeRobot metadata files under meta/.

    Args:
        dataset_root: Root directory of the LeRobot dataset.
        repo_id: HuggingFace repo ID (e.g. 'user/dataset').
        camera_names: Camera names used in recording.
        task_description: Description of the task.
        episode_lengths: List of frame counts per episode.
        stats: Running statistics accumulator.
    """
    meta_dir = dataset_root / "meta"
    meta_dir.mkdir(parents=True, exist_ok=True)

    total_episodes = len(episode_lengths)
    total_frames = sum(episode_lengths)

    # ---- info.json ----
    info = build_info(
        repo_id=repo_id,
        camera_names=camera_names,
        total_episodes=total_episodes,
        total_frames=total_frames,
        total_tasks=1,
    )
    with open(meta_dir / "info.json", "w") as f:
        json.dump(info, f, indent=2)
    print(f"  Wrote meta/info.json")

    # ---- tasks.jsonl ----
    with open(meta_dir / "tasks.jsonl", "w") as f:
        f.write(json.dumps({"task_index": 0, "task": task_description}) + "\n")
    print(f"  Wrote meta/tasks.jsonl")

    # ---- episodes.jsonl ----
    with open(meta_dir / "episodes.jsonl", "w") as f:
        for ep_idx, ep_len in enumerate(episode_lengths):
            record = {
                "episode_index": ep_idx,
                "tasks": [task_description],
                "length": ep_len,
            }
            f.write(json.dumps(record) + "\n")
    print(f"  Wrote meta/episodes.jsonl ({total_episodes} episodes)")

    # ---- stats.json ----
    stats_dict = stats.to_dict()
    # Add bookkeeping stats (episode_index, frame_index, timestamp, etc.)
    stats_dict["episode_index"] = {
        "min": [0],
        "max": [total_episodes - 1] if total_episodes > 0 else [0],
        "mean": [(total_episodes - 1) / 2] if total_episodes > 0 else [0.0],
        "std": [np.std(np.arange(total_episodes)).item()] if total_episodes > 1 else [0.0],
        "count": [total_frames],
    }
    max_frame = max(episode_lengths) - 1 if episode_lengths else 0
    stats_dict["frame_index"] = {
        "min": [0],
        "max": [max_frame],
        "mean": [max_frame / 2],
        "std": [np.std(np.arange(max_frame + 1)).item()] if max_frame > 0 else [0.0],
        "count": [total_frames],
    }
    max_ts = max_frame / FPS
    stats_dict["timestamp"] = {
        "min": [0.0],
        "max": [max_ts],
        "mean": [max_ts / 2],
        "std": [np.std(np.arange(max_frame + 1) / FPS).item()] if max_frame > 0 else [0.0],
        "count": [total_frames],
    }
    stats_dict["next.done"] = {
        "min": [False],
        "max": [True],
        "mean": [total_episodes / total_frames] if total_frames > 0 else [0.0],
        "std": [0.0],
        "count": [total_frames],
    }

    with open(meta_dir / "stats.json", "w") as f:
        json.dump(stats_dict, f, indent=4)
    print(f"  Wrote meta/stats.json")


# ---------------------------------------------------------------------------
# Signal handler
# ---------------------------------------------------------------------------
def signal_handler(sig, frame, leader_bot_left, leader_bot_right):
    """Ctrl+C handler — disable gravity comp and torque on leader arms."""
    print("\nCtrl+C received — cleaning up leader arms...")
    try:
        disable_gravity_compensation(leader_bot_left)
        disable_gravity_compensation(leader_bot_right)
        torque_on(leader_bot_left)
        torque_on(leader_bot_right)
    except Exception as e:
        print(f"Warning: cleanup failed: {e}")
    exit(1)


# ---------------------------------------------------------------------------
# Frequency diagnostics (same as record_episodes.py)
# ---------------------------------------------------------------------------
def print_dt_diagnosis(actual_dt_history: list) -> float:
    """Print timing diagnostics and return mean frequency."""
    actual_dt_history = np.array(actual_dt_history)
    get_action_time = actual_dt_history[:, 1] - actual_dt_history[:, 0]
    step_env_time = actual_dt_history[:, 2] - actual_dt_history[:, 1]
    total_time = actual_dt_history[:, 2] - actual_dt_history[:, 0]

    dt_mean = np.mean(total_time)
    freq_mean = 1 / dt_mean
    print(
        f"Avg freq: {freq_mean:.2f} Hz  |  "
        f"Get action: {np.mean(get_action_time):.3f}s  |  "
        f"Step env: {np.mean(step_env_time):.3f}s"
    )
    return freq_mean


def get_auto_index(dataset_root: Path) -> int:
    """Find the next available episode index by scanning existing parquet files."""
    data_dir = dataset_root / "data"
    if not data_dir.exists():
        return 0
    max_idx = -1
    for parquet_file in data_dir.rglob("episode_*.parquet"):
        try:
            idx = int(parquet_file.stem.split("_")[1])
            max_idx = max(max_idx, idx)
        except (IndexError, ValueError):
            continue
    return max_idx + 1


# ---------------------------------------------------------------------------
# Core recording function
# ---------------------------------------------------------------------------
def capture_one_episode(
    max_timesteps: int,
    camera_names: list[str],
    dataset_root: Path,
    episode_idx: int,
    global_frame_offset: int,
    task_index: int,
    stats: RunningStats,
    gravity_compensation: bool = False,
    torque_base: bool = False,
) -> tuple[bool, int]:
    """Record a single episode and save in LeRobot format.

    Returns:
        Tuple of (is_healthy, num_frames). is_healthy is False if avg freq < threshold.
    """
    print(f"\n{'='*60}")
    print(f"Recording episode {episode_idx} (LeRobot format)")
    print(f"{'='*60}")

    node = create_interbotix_global_node("aloha")

    # Create leader bots (source of data)
    leader_bot_left = InterbotixManipulatorXS(
        robot_model="wx250s",
        robot_name="leader_left",
        node=node,
        iterative_update_fk=False,
    )
    leader_bot_right = InterbotixManipulatorXS(
        robot_model="wx250s",
        robot_name="leader_right",
        node=node,
        iterative_update_fk=False,
    )

    signal.signal(
        signal.SIGINT,
        partial(signal_handler, leader_bot_left=leader_bot_left, leader_bot_right=leader_bot_right),
    )

    env = make_real_env(
        node=node,
        setup_robots=False,
        setup_base=IS_MOBILE,
        torque_base=torque_base,
    )

    robot_startup(node)

    disable_gravity_compensation(leader_bot_left)
    disable_gravity_compensation(leader_bot_right)

    # Opening ceremony — move to start pose, wait for operator
    opening_ceremony(
        leader_bot_left,
        leader_bot_right,
        env.follower_bot_left,
        env.follower_bot_right,
        moving_time=RECORD_MOVING_TIME,
        gravity_compensation=gravity_compensation,
    )

    # ---- Data collection loop (50 Hz) ----
    ts = env.reset(fake=True)
    timesteps = [ts]
    actions = []
    actual_dt_history = []
    time0 = time.time()
    dt = 1 / FPS
    for t in tqdm(range(max_timesteps), desc=f"Episode {episode_idx}"):
        t0 = time.time()
        action = get_action(leader_bot_left, leader_bot_right)
        t1 = time.time()
        ts = env.step(action, get_base_vel=IS_MOBILE)
        t2 = time.time()
        timesteps.append(ts)
        actions.append(action)
        actual_dt_history.append([t0, t1, t2])
        time.sleep(max(0, dt - (time.time() - t0)))
    print(f"Avg fps: {max_timesteps / (time.time() - time0):.1f}")

    # End teleoperation
    if gravity_compensation:
        disable_gravity_compensation(leader_bot_left)
        disable_gravity_compensation(leader_bot_right)
    else:
        torque_on(leader_bot_left)
        torque_on(leader_bot_right)

    # Open follower grippers
    env.follower_bot_left.core.robot_set_operating_modes("single", "gripper", "position")
    env.follower_bot_right.core.robot_set_operating_modes("single", "gripper", "position")
    move_grippers(
        [env.follower_bot_left, env.follower_bot_right],
        [FOLLOWER_GRIPPER_JOINT_OPEN] * 2,
        moving_time=0.5,
    )

    # Check frequency
    freq_mean = print_dt_diagnosis(actual_dt_history)
    if freq_mean < FREQ_THRESHOLD:
        print(f"\nfreq_mean is {freq_mean:.1f}, lower than {FREQ_THRESHOLD}, re-collecting...\n")
        robot_shutdown()
        return False, 0

    # ---- Save episode in LeRobot format ----
    print("Saving episode in LeRobot format...")
    t_save = time.time()
    num_frames = save_episode_parquet(
        dataset_root=dataset_root,
        episode_idx=episode_idx,
        global_frame_offset=global_frame_offset,
        task_index=task_index,
        actions=actions,
        timesteps=timesteps,  # first T timesteps (paired with actions)
        camera_names=camera_names,
    )

    # Update running statistics
    action_arr = np.array(actions, dtype=np.float32)
    qpos_arr = np.array(
        [ts.observation["qpos"] for ts in timesteps[:num_frames]], dtype=np.float32
    )
    effort_arr = np.array(
        [ts.observation["effort"] for ts in timesteps[:num_frames]], dtype=np.float32
    )
    stats.update("action", action_arr)
    stats.update("observation.state", qpos_arr)
    stats.update("observation.effort", effort_arr)

    print(f"Saving took {time.time() - t_save:.1f}s")

    robot_shutdown()
    return True, num_frames


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------
def main(args: dict):
    task_name = args["task_name"]
    task_config = TASK_CONFIGS[task_name]
    max_timesteps = task_config["episode_len"]
    camera_names = task_config["camera_names"]
    num_episodes = args.get("num_episodes", 1)
    gravity_compensation = args.get("gravity_compensation", False)
    torque_base = args.get("enable_base_torque", False)

    # Dataset root: use --dataset_dir or default to ~/aloha_data_lerobot/<task_name>
    if args.get("dataset_dir"):
        dataset_root = Path(args["dataset_dir"])
    else:
        dataset_root = Path(DATA_DIR + "_lerobot") / task_name
    dataset_root.mkdir(parents=True, exist_ok=True)

    repo_id = args.get("repo_id") or f"aloha/{task_name}"
    task_description = args.get("task_description") or task_name.replace("_", " ")

    # Determine starting episode index
    if args.get("episode_idx") is not None:
        start_episode = args["episode_idx"]
    else:
        start_episode = get_auto_index(dataset_root)

    print(f"\n{'#'*60}")
    print(f"# LeRobot Dataset Recorder — ALOHA 2")
    print(f"# Task:       {task_name}")
    print(f"# Repo ID:    {repo_id}")
    print(f"# Dataset:    {dataset_root}")
    print(f"# Episodes:   {start_episode} .. {start_episode + num_episodes - 1}")
    print(f"# Max steps:  {max_timesteps}")
    print(f"# Cameras:    {camera_names}")
    print(f"# FPS:        {FPS}")
    print(f"{'#'*60}\n")

    stats = RunningStats()
    episode_lengths: list[int] = []
    global_frame_offset = 0

    # Load existing metadata if resuming
    meta_episodes_path = dataset_root / "meta" / "episodes.jsonl"
    if meta_episodes_path.exists():
        with open(meta_episodes_path) as f:
            for line in f:
                record = json.loads(line.strip())
                episode_lengths.append(record["length"])
                global_frame_offset += record["length"]
        print(f"Resuming: found {len(episode_lengths)} existing episodes "
              f"({global_frame_offset} frames)")

    for i in range(num_episodes):
        episode_idx = start_episode + i
        while True:
            is_healthy, num_frames = capture_one_episode(
                max_timesteps=max_timesteps,
                camera_names=camera_names,
                dataset_root=dataset_root,
                episode_idx=episode_idx,
                global_frame_offset=global_frame_offset,
                task_index=0,
                stats=stats,
                gravity_compensation=gravity_compensation,
                torque_base=torque_base,
            )
            if is_healthy:
                episode_lengths.append(num_frames)
                global_frame_offset += num_frames
                break
            # else: re-collect this episode

    # ---- Write/update metadata ----
    print("\nFinalizing dataset metadata...")
    write_metadata(
        dataset_root=dataset_root,
        repo_id=repo_id,
        camera_names=camera_names,
        task_description=task_description,
        episode_lengths=episode_lengths,
        stats=stats,
    )

    print(f"\n{'='*60}")
    print(f"Done! Recorded {num_episodes} episodes.")
    print(f"Dataset at: {dataset_root}")
    print(f"Total episodes: {len(episode_lengths)}")
    print(f"Total frames:   {global_frame_offset}")
    print(f"{'='*60}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Record ALOHA 2 teleop episodes in LeRobot dataset format."
    )
    parser.add_argument(
        "--task_name",
        type=str,
        required=True,
        help="Task name (must exist in TASK_CONFIGS in constants.py).",
    )
    parser.add_argument(
        "--episode_idx",
        type=int,
        default=None,
        help="Starting episode index. Auto-detected if not set.",
    )
    parser.add_argument(
        "--num_episodes",
        type=int,
        default=1,
        help="Number of episodes to record (default: 1).",
    )
    parser.add_argument(
        "--repo_id",
        type=str,
        default=None,
        help="HuggingFace repo ID (e.g. 'user/dataset'). Default: aloha/<task_name>.",
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default=None,
        help="Output directory. Default: ~/aloha_data_lerobot/<task_name>.",
    )
    parser.add_argument(
        "--task_description",
        type=str,
        default=None,
        help="Human-readable task description for metadata. Default: task_name.",
    )
    parser.add_argument(
        "-b", "--enable_base_torque",
        action="store_true",
        help="Enable mobile base torque during recording.",
    )
    parser.add_argument(
        "-g", "--gravity_compensation",
        action="store_true",
        help="Enable gravity compensation for leader robots during teleop.",
    )
    main(vars(parser.parse_args()))