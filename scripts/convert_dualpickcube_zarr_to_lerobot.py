"""Convert the dualpickcube replay-buffer Zarr dataset to LeRobot v2.1.

The source dataset stores each pose as ``position(3) + rotation_6d(6)``. Its
29-dimensional state/action layout is::

    left_pose9 + right_pose9 + left_gripper1 + right_gripper1 + ego_pose9

The UMI data transforms in this repository consume a 23-dimensional on-disk
layout instead::

    left[position3, quaternion_wxyz4, gripper1]
    + right[position3, quaternion_wxyz4, gripper1]
    + ego[position3, quaternion_wxyz4]

This script performs that rotation conversion, preserves the source action at
the same timestep, and stores the two wrist cameras as LeRobot videos.

Start with a validation-only run::

    uv run --with 'zarr<3' --with 'numcodecs<0.16' \
        scripts/convert_dualpickcube_zarr_to_lerobot.py \
        --output-root /path/to/dualpickcube_lerobot --dry-run

Then convert one episode before converting the full dataset::

    uv run --with 'zarr<3' --with 'numcodecs<0.16' \
        scripts/convert_dualpickcube_zarr_to_lerobot.py \
        --output-root /path/to/dualpickcube_lerobot_smoke \
        --max-episodes 1

The Zarr 2 overlay is recommended because the source is a Zarr v2 store and
Zarr 3 can be very slow when opening it on the network filesystem used here.
Zarr 2 also requires the older Numcodecs API used by ``numcodecs<0.16``.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil

import numpy as np
from scipy.spatial.transform import Rotation
from tqdm import tqdm
import zarr

DEFAULT_INPUT_ZARR = Path(
    "/mnt/workspace/shenyibo/datasets/dualpickcube_0622_0623_full_consist124/zarr/replay_buffer.zarr"
)

SOURCE_KEYS = {
    "action": (29,),
    "target": (29,),
    "left_robot_tcp_pose": (9,),
    "right_robot_tcp_pose": (9,),
    "left_robot_gripper_width": (1,),
    "right_robot_gripper_width": (1,),
    "left_eye_tcp_pose": (9,),
}
IMAGE_KEYS = ("left_wrist_img", "right_wrist_img")


def _rotation_6d_columns_to_quat_wxyz(rotation_6d: np.ndarray) -> np.ndarray:
    """Convert the source project's two-column 6D rotations to wxyz quaternions."""
    rotation_6d = np.asarray(rotation_6d, dtype=np.float64)
    if rotation_6d.shape[-1] != 6:
        raise ValueError(f"Expected rotation_6d[..., 6], got {rotation_6d.shape}")

    first = rotation_6d[..., :3]
    second = rotation_6d[..., 3:6]
    first_norm = np.linalg.norm(first, axis=-1, keepdims=True)
    if np.any(first_norm < 1e-8):
        raise ValueError("Found a degenerate first rotation-6D vector")
    first = first / first_norm

    second = second - np.sum(first * second, axis=-1, keepdims=True) * first
    second_norm = np.linalg.norm(second, axis=-1, keepdims=True)
    if np.any(second_norm < 1e-8):
        raise ValueError("Found collinear rotation-6D vectors")
    second = second / second_norm
    third = np.cross(first, second)

    # The source diffusion-policy code stacks these vectors as matrix columns.
    matrix = np.stack((first, second, third), axis=-1)
    quat_xyzw = Rotation.from_matrix(matrix).as_quat()
    quat_wxyz = np.concatenate((quat_xyzw[..., 3:4], quat_xyzw[..., :3]), axis=-1)
    return np.where(quat_wxyz[..., :1] < 0, -quat_wxyz, quat_wxyz).astype(np.float32)


def _pose9_to_pose7(pose9: np.ndarray) -> np.ndarray:
    """Convert ``[..., position3, rotation_6d6]`` to ``[..., position3, quat_wxyz4]``."""
    pose9 = np.asarray(pose9)
    if pose9.shape[-1] != 9:
        raise ValueError(f"Expected pose9[..., 9], got {pose9.shape}")
    return np.concatenate(
        (pose9[..., :3].astype(np.float32), _rotation_6d_columns_to_quat_wxyz(pose9[..., 3:9])),
        axis=-1,
    )


def _vector29_to_openpi23(vector29: np.ndarray) -> np.ndarray:
    """Map source dual-arm + ego vectors to the raw UMI layout OpenPI expects."""
    vector29 = np.asarray(vector29)
    if vector29.shape[-1] != 29:
        raise ValueError(f"Expected vector29[..., 29], got {vector29.shape}")

    left = np.concatenate(
        (_pose9_to_pose7(vector29[..., 0:9]), vector29[..., 18:19].astype(np.float32)), axis=-1
    )
    right = np.concatenate(
        (_pose9_to_pose7(vector29[..., 9:18]), vector29[..., 19:20].astype(np.float32)), axis=-1
    )
    ego = _pose9_to_pose7(vector29[..., 20:29])
    return np.concatenate((left, right, ego), axis=-1).astype(np.float32)


def _open_source(path: Path):
    if not path.is_dir():
        raise FileNotFoundError(f"Input Zarr directory does not exist: {path}")
    return zarr.open_group(str(path), mode="r")


def _validate_source(root) -> tuple[int, np.ndarray, tuple[int, int, int]]:
    if "data" not in root or "meta" not in root:
        raise ValueError("Expected top-level Zarr groups 'data' and 'meta'")
    data = root["data"]
    meta = root["meta"]

    if "episode_ends" not in meta:
        raise ValueError("Missing meta/episode_ends")
    episode_ends = np.asarray(meta["episode_ends"][:], dtype=np.int64)
    if episode_ends.ndim != 1 or len(episode_ends) == 0:
        raise ValueError("meta/episode_ends must be a non-empty 1D array")
    if np.any(np.diff(episode_ends) <= 0):
        raise ValueError("meta/episode_ends must be strictly increasing")

    total_frames = int(episode_ends[-1])
    for key, trailing_shape in SOURCE_KEYS.items():
        if key not in data:
            raise ValueError(f"Missing data/{key}")
        if tuple(data[key].shape) != (total_frames, *trailing_shape):
            raise ValueError(
                f"data/{key} has shape {data[key].shape}; expected {(total_frames, *trailing_shape)}"
            )

    image_shape = tuple(data[IMAGE_KEYS[0]].shape[1:])
    if len(image_shape) != 3 or image_shape[-1] != 3:
        raise ValueError(f"Expected HWC RGB images, got {image_shape}")
    for key in IMAGE_KEYS:
        if key not in data:
            raise ValueError(f"Missing data/{key}")
        if tuple(data[key].shape) != (total_frames, *image_shape):
            raise ValueError(f"data/{key} has inconsistent shape {data[key].shape}")
        if np.dtype(data[key].dtype) != np.dtype(np.uint8):
            raise ValueError(f"data/{key} must be uint8, got {data[key].dtype}")

    return total_frames, episode_ends, image_shape


def _read_state29(data, start: int, end: int) -> np.ndarray:
    return np.concatenate(
        (
            data["left_robot_tcp_pose"][start:end],
            data["right_robot_tcp_pose"][start:end],
            data["left_robot_gripper_width"][start:end],
            data["right_robot_gripper_width"][start:end],
            data["left_eye_tcp_pose"][start:end],
        ),
        axis=-1,
    ).astype(np.float32)


def _validate_episode_semantics(data, start: int, end: int, episode_index: int) -> None:
    state29 = _read_state29(data, start, end)
    action29 = np.asarray(data["action"][start:end], dtype=np.float32)
    target29 = np.asarray(data["target"][start:end], dtype=np.float32)

    for name, values in (("state", state29), ("action", action29), ("target", target29)):
        if not np.isfinite(values).all():
            raise ValueError(f"Episode {episode_index} contains non-finite {name} values")

    # These equalities are true for this specific dualpickcube dataset. Keeping
    # them explicit prevents accidentally applying this converter to a dataset
    # with different action semantics.
    if not np.array_equal(action29, target29):
        raise ValueError(f"Episode {episode_index}: action and target differ")
    if not np.array_equal(action29, state29):
        raise ValueError(f"Episode {episode_index}: action does not match the recorded 29D state")


def _features(image_shape: tuple[int, int, int]) -> dict:
    return {
        "observation.state": {
            "dtype": "float32",
            "shape": (23,),
            "names": ["state"],
        },
        "action": {
            "dtype": "float32",
            "shape": (23,),
            "names": ["action"],
        },
        "observation.images.wrist_image_1": {
            "dtype": "video",
            "shape": image_shape,
            "names": ["height", "width", "channel"],
        },
        "observation.images.wrist_image_2": {
            "dtype": "video",
            "shape": image_shape,
            "names": ["height", "width", "channel"],
        },
    }


def convert(args: argparse.Namespace) -> None:
    root = _open_source(args.input_zarr)
    total_frames, episode_ends, image_shape = _validate_source(root)
    episode_count = len(episode_ends)
    if args.max_episodes is not None:
        if args.max_episodes <= 0:
            raise ValueError("--max-episodes must be greater than zero")
        episode_count = min(episode_count, args.max_episodes)

    selected_frames = int(episode_ends[episode_count - 1])
    print(
        f"Validated source: {len(episode_ends)} episodes, {total_frames} frames, "
        f"images={image_shape}, fps={args.fps}"
    )
    print(f"Selected for conversion: {episode_count} episodes, {selected_frames} frames")

    # Validate all selected low-dimensional data before creating output files.
    start = 0
    for episode_index, end in enumerate(episode_ends[:episode_count]):
        _validate_episode_semantics(root["data"], start, int(end), episode_index)
        start = int(end)

    if args.dry_run:
        sample = np.asarray(root["data"]["action"][0:1], dtype=np.float32)
        converted = _vector29_to_openpi23(sample)
        print(f"Dry run passed: sample action {sample.shape} -> {converted.shape}")
        return

    if args.output_root.exists():
        if not args.overwrite:
            raise FileExistsError(
                f"Output already exists: {args.output_root}. Pass --overwrite only if it may be deleted."
            )
        shutil.rmtree(args.output_root)

    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        root=args.output_root,
        robot_type="dual_arm",
        fps=args.fps,
        features=_features(image_shape),
        use_videos=True,
        image_writer_threads=args.image_writer_threads,
        image_writer_processes=0,
    )

    data = root["data"]
    start = 0
    for end_value in tqdm(episode_ends[:episode_count], desc="Episodes"):
        end = int(end_value)
        state23 = _vector29_to_openpi23(_read_state29(data, start, end))
        action23 = _vector29_to_openpi23(np.asarray(data["action"][start:end], dtype=np.float32))

        for local_index, global_index in enumerate(range(start, end)):
            dataset.add_frame(
                {
                    "observation.state": state23[local_index],
                    "action": action23[local_index],
                    "observation.images.wrist_image_1": np.asarray(data["left_wrist_img"][global_index]),
                    "observation.images.wrist_image_2": np.asarray(data["right_wrist_img"][global_index]),
                    "task": args.task,
                }
            )
        dataset.save_episode()
        start = end

    print(f"Conversion complete: {args.output_root}")
    print(f"LeRobot repo_id: {args.repo_id}")
    print(f"Episodes: {episode_count}; frames: {selected_frames}; expected videos: {episode_count * 2}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert the dualpickcube replay-buffer Zarr dataset to OpenPI's LeRobot v2.1 layout."
    )
    parser.add_argument("--input-zarr", type=Path, default=DEFAULT_INPUT_ZARR)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--repo-id", default="local/dualpickcube_0622_0623_full_consist124")
    parser.add_argument("--task", default="pick up the cube with both robot arms")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--max-episodes", type=int)
    parser.add_argument("--image-writer-threads", type=int, default=8)
    parser.add_argument("--dry-run", action="store_true", help="Validate and test one mapping without writing output")
    parser.add_argument("--overwrite", action="store_true", help="Delete output-root first if it already exists")
    return parser.parse_args()


if __name__ == "__main__":
    convert(parse_args())
