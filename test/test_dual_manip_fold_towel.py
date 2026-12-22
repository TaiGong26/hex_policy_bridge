################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: taigong26 thetaigon@qq.com
# Date  : 2026-11-18
################################################################
"""Standalone JSON trajectory replay node over Zenoh proto links.

The node depends only on numpy, rclpy and hex_util_zenoh; it does not
import the rest of the package. Every new proto observation advances the
trajectory by ``STRIDE`` steps, cuts one absolute joint action block and
publishes it on ``policy/dual/action``.

Example:
    python test/test_dual_manip_fold_towel.py \\
        --ros-args -p traj_json:=traj/traj_daul_manip_fold_towel.json
"""

from __future__ import annotations

import json
import os
import time
import traceback
from collections import deque
from pathlib import Path

import numpy as np
import rclpy
import rclpy.node
from hex_util_zenoh import HexZenohNode
from hex_util_zenoh.proto_util import pack, unpack

# Number of action steps in one published block.
BLOCK_LEN = 8
# Trajectory steps advanced per new observation.
STRIDE = 1

# Zenoh topics shared with the simulator side.
OBS_TOPIC = "policy/dual/observation"
INFERENCE_TOPIC = "policy/dual/inference"
JOINT_TOPIC = "policy/dual/action"

# Timeout waiting for a new observation frame, in seconds.
OBS_TIMEOUT = 1800.0

# Fixed proto action fields: absolute joint targets with position control.
PROTO_ACTION_MODE = "abs"
PROTO_ARM_CTRL_MODE = "pos"
# Print at most this many callback tracebacks to avoid log flooding.
_MAX_CALLBACK_ERROR_LOGS = 3


class LatestBytesSlot:
    """Single-slot mailbox keeping only the latest byte payload.

    The Zenoh callback overwrites the slot and the main loop consumes it.
    """

    def __init__(self) -> None:
        """Create an empty slot."""
        self.__queue: deque[bytes] = deque(maxlen=1)

    def put(self, blob: bytes) -> None:
        """Store the latest payload.

        Args:
            blob (bytes): Payload received by the callback.
        """
        self.__queue.append(blob)

    def take(self) -> bytes | None:
        """Pop and return the latest payload.

        Returns:
            bytes | None: Latest payload, or ``None`` when empty.
        """
        if not self.__queue:
            return None
        return self.__queue.pop()


class HeaderObsSlot:
    """Single-slot observation mailbox keeping only the latest header.

    The callback unpacks the frame header and the main loop consumes the
    latest one.
    """

    def __init__(self) -> None:
        """Create an empty observation slot."""
        self.__queue: deque[dict[str, int]] = deque(maxlen=1)
        self.__failures = 0

    @property
    def failures(self) -> int:
        """Return the number of dropped observation frames.

        Returns:
            int: Count of frames that failed to parse.
        """
        return self.__failures

    def put(self, blob: bytes) -> None:
        """Parse one observation frame from the Zenoh callback.

        Errors are counted and logged at most
        ``_MAX_CALLBACK_ERROR_LOGS`` times, and never propagate out of the
        callback.

        Args:
            blob (bytes): Observation payload received by the callback.
        """
        try:
            header = parse_proto_obs_header(blob)
        except Exception:  # noqa: BLE001
            self.__failures += 1
            if self.__failures <= _MAX_CALLBACK_ERROR_LOGS:
                print(
                    f"\n[proto] observation frame parse failed "
                    f"(attempt {self.__failures}):\n"
                    f"{traceback.format_exc()}",
                    flush=True,
                )
                if self.__failures == _MAX_CALLBACK_ERROR_LOGS:
                    print(
                        "[proto] further parse errors are only counted.",
                        flush=True,
                    )
            return
        self.__queue.append(header)

    def take(self) -> dict[str, int] | None:
        """Pop and return the latest observation header.

        Returns:
            dict[str, int] | None: Header with ``secs`` and ``nsecs``, or
            ``None`` when empty.
        """
        if not self.__queue:
            return None
        return self.__queue.pop()


def parse_proto_obs_header(blob: bytes) -> dict[str, int]:
    """Extract the header from one observation frame.

    Images and arm positions are ignored.

    Args:
        blob (bytes): Observation payload packed by ``proto_util``.

    Returns:
        dict[str, int]: Mapping with ``secs`` and ``nsecs``.

    Raises:
        ValueError: If the frame lacks ``header``, ``secs`` or ``nsecs``.
    """
    frame = unpack(blob)
    if not isinstance(frame, dict) or "header" not in frame:
        keys = list(frame) if isinstance(frame, dict) else type(frame)
        raise ValueError(
            f"invalid observation frame: missing header, keys={keys}"
        )
    hdr = frame["header"]
    if not isinstance(hdr, dict) or "secs" not in hdr or "nsecs" not in hdr:
        raise ValueError(f"observation header lacks secs/nsecs: {hdr!r}")
    return {"secs": int(hdr["secs"]), "nsecs": int(hdr["nsecs"])}


def parse_inference_switch(blob: bytes) -> bool:
    """Unpack one inference switch frame.

    Args:
        blob (bytes): Inference switch payload.

    Returns:
        bool: Whether inference is enabled.

    Raises:
        ValueError: If the payload is not an inference switch frame.
    """
    frame = unpack(blob)
    if not isinstance(frame, dict) or "inference_enabled" not in frame:
        raise ValueError(f"invalid inference switch frame: {frame!r}")
    return bool(frame["inference_enabled"])


def encode_proto_action(
    block: np.ndarray,
    header: dict[str, int],
    *,
    active_arms: list[str],
    arm_joints: list[int],
    grip_dim: list[int],
    control_hz: float,
) -> bytes:
    """Pack one absolute joint action block into proto bytes.

    The fields match ``v2_action_to_proto_bytes`` field by field.

    Args:
        block (np.ndarray): Action block of shape
            ``(T, sum(arm_joints) + sum(grip_dim))`` holding absolute joint
            and gripper targets.
        header (dict[str, int]): Observation header with ``secs`` and
            ``nsecs``.
        active_arms (list[str]): Arm names, for example
            ``["left", "right"]``.
        arm_joints (list[int]): Joint count of each arm, for example
            ``[6, 6]``.
        grip_dim (list[int]): Gripper dimension of each arm, for example
            ``[1, 1]``.
        control_hz (float): Control frequency in Hz; 30 Hz maps to a
            ``chunk_step_interval_ms`` of 33.

    Returns:
        bytes: Payload returned by ``proto_util.pack``.

    Raises:
        ValueError: If the block shape does not match the joint layout.
    """
    arr = np.asarray(block, dtype=np.float64)
    expected_dim = sum(arm_joints) + sum(grip_dim)
    if arr.ndim != 2 or arr.shape[1] != expected_dim:
        raise ValueError(
            f"action block must have shape (T, {expected_dim}), "
            f"got {arr.shape}"
        )

    arm: dict[str, list[list[float]]] = {}
    grip: dict[str, list[list[float]]] = {}
    arm_offset = 0
    grip_offset = sum(arm_joints)
    for name, n_j, n_g in zip(active_arms, arm_joints, grip_dim):
        arm[name] = arr[:, arm_offset : arm_offset + n_j].tolist()
        grip[name] = arr[:, grip_offset : grip_offset + n_g].tolist()
        arm_offset += n_j
        grip_offset += n_g

    frame = {
        "header": {
            "secs": int(header["secs"]),
            "nsecs": int(header["nsecs"]),
        },
        "chunk_step_interval_ms": int(round(1000.0 / float(control_hz))),
        "action_mode": PROTO_ACTION_MODE,
        "arm_ctrl_mode": PROTO_ARM_CTRL_MODE,
        "arm": arm,
        "grip": grip,
    }
    return pack(frame)


class JsonTrajectorySource:
    """Fixed absolute joint trajectory loaded from a JSON file.

    Attributes:
        path (str): Resolved path of the trajectory file.
        traj_key (str): Trajectory key, defaulting to the file stem.
        control_hz (float): Control frequency in Hz.
        active_arms (list[str]): Arm names in protocol order.
        arm_joints (list[int]): Joint count of each arm.
        grip_dim (list[int]): Gripper dimension of each arm.
        actions (np.ndarray): Absolute joint actions of shape ``(L, D)``.
        length (int): Number of steps in the trajectory.
        block_len (int): Number of steps in one published block.
    """

    def __init__(self, json_path: str, block_len: int = 15) -> None:
        """Load and validate one trajectory file.

        Args:
            json_path (str): Path of the trajectory JSON file.
            block_len (int): Number of steps in one published block.

        Raises:
            FileNotFoundError: If the file does not exist.
            ValueError: If ``block_len`` is smaller than one, or if the
                actions or control frequency are invalid.
        """
        path = Path(os.path.expanduser(json_path)).resolve()
        if not path.is_file():
            raise FileNotFoundError(f"trajectory JSON not found: {path}")
        if block_len < 1:
            raise ValueError(f"block_len must be >= 1, got {block_len}")

        data = json.loads(path.read_text(encoding="utf-8"))
        self.path = str(path)
        self.traj_key = str(data.get("traj_key", path.stem))
        self.control_hz = float(data["control_hz"])
        self.active_arms = [str(item) for item in data["active_arms"]]
        self.arm_joints = [int(item) for item in data["arm_joints"]]
        self.grip_dim = [int(item) for item in data["grip_dim"]]

        actions = np.asarray(data["actions"], dtype=np.float64)
        expected_dim = sum(self.arm_joints) + sum(self.grip_dim)
        if (
            actions.ndim != 2
            or actions.shape[0] == 0
            or actions.shape[1] != expected_dim
        ):
            raise ValueError(
                f"JSON actions must have shape (L, {expected_dim}), "
                f"got {actions.shape}"
            )
        if not np.isfinite(actions).all():
            raise ValueError("JSON actions contain NaN or Inf.")
        if self.control_hz <= 0 or not np.isfinite(self.control_hz):
            raise ValueError(f"invalid control_hz={self.control_hz!r}")

        self.actions = actions
        self.length = int(actions.shape[0])
        self.block_len = int(block_len)

    def block(self, start: int) -> np.ndarray:
        """Return one action block starting at ``start``.

        The last block is padded with its final action when it is shorter
        than ``block_len``.

        Args:
            start (int): Start step in the trajectory.

        Returns:
            np.ndarray: Action block of shape ``(block_len, D)``.
        """
        blk = self.actions[start : start + self.block_len]
        if blk.shape[0] < self.block_len:
            pad = np.repeat(blk[-1:], self.block_len - blk.shape[0], axis=0)
            blk = np.concatenate([blk, pad], axis=0)
        return blk


class StepPlanner:
    """Advance the trajectory start by one stride per observation."""

    def __init__(self, length: int, stride: int = 1) -> None:
        """Create a planner starting at step zero.

        Args:
            length (int): Number of steps in the trajectory.
            stride (int): Steps advanced per observation.

        Raises:
            ValueError: If ``stride`` is smaller than one.
        """
        if stride < 1:
            raise ValueError(f"stride must be >= 1, got {stride}")
        self.length = int(length)
        self.stride = int(stride)
        self.step = 0

    def next_start(self) -> int | None:
        """Return the next block start and advance the pointer.

        Returns:
            int | None: Start step of this block, or ``None`` when the
            trajectory is exhausted.
        """
        if self.step >= self.length:
            return None
        start = self.step
        self.step += self.stride
        return start


def run_replay(
    traj_json: str,
    ros_node: rclpy.node.Node,
) -> None:
    """Run the observation-driven replay loop.

    Args:
        traj_json (str): Path of the fixed trajectory JSON file.
        ros_node (rclpy.node.Node): ROS node used for lifecycle and
            logging.

    Raises:
        TimeoutError: If no observation arrives before ``OBS_TIMEOUT``.
    """
    logger = ros_node.get_logger()
    source = JsonTrajectorySource(traj_json, block_len=BLOCK_LEN)
    planner = StepPlanner(source.length, stride=STRIDE)

    zenoh_node = HexZenohNode()
    zenoh_node.start()

    obs_slot = HeaderObsSlot()
    inference_slot = LatestBytesSlot()
    zenoh_node.create_sub(OBS_TOPIC, obs_slot.put)
    zenoh_node.create_sub(INFERENCE_TOPIC, inference_slot.put)
    zenoh_node.create_pub(JOINT_TOPIC)

    logger.info(
        f"[replay] JSON={source.path}\n"
        f"         trajectory {source.traj_key}: {source.length} steps "
        f"@ {source.control_hz:g} Hz, block T={source.block_len}, "
        f"observation driven (stride={planner.stride})\n"
        "         protocol: HexZenohNode + proto_util (abs / pos)\n"
        f"         subscribe {OBS_TOPIC} (switch {INFERENCE_TOPIC}) -> "
        f"publish {JOINT_TOPIC}"
    )

    inference_enabled = True
    published = 0
    deadline = time.monotonic() + OBS_TIMEOUT

    try:
        while True:
            rclpy.spin_once(ros_node, timeout_sec=0.0)
            inf_blob = inference_slot.take()
            if inf_blob is not None:
                try:
                    new_enabled = parse_inference_switch(inf_blob)
                except ValueError as error:
                    logger.warning(
                        f"[replay] ignoring invalid switch frame: {error}"
                    )
                else:
                    if new_enabled != inference_enabled:
                        logger.info(
                            f"[replay] inference switch = {new_enabled}"
                        )
                    inference_enabled = new_enabled

            header = obs_slot.take()
            if header is None:
                if time.monotonic() > deadline:
                    raise TimeoutError(
                        f"{OBS_TIMEOUT:g}s without a new observation "
                        "frame; is the simulator still running?"
                    )
                time.sleep(0.002)
                continue
            deadline = time.monotonic() + OBS_TIMEOUT

            if not inference_enabled:
                continue

            start = planner.next_start()
            if start is None:
                break

            blk = source.block(start)
            payload = encode_proto_action(
                blk,
                header,
                active_arms=source.active_arms,
                arm_joints=source.arm_joints,
                grip_dim=source.grip_dim,
                control_hz=source.control_hz,
            )
            zenoh_node.pub(JOINT_TOPIC, payload)
            published += 1
            if published == 1 or published % 20 == 0:
                logger.info(
                    f"[replay] sent block #{published} "
                    f"(steps {start}~{start + blk.shape[0] - 1} "
                    f"/ {source.length})"
                )

        logger.info(
            f"[replay] done: sent {published} blocks, trajectory "
            f"{source.length} steps (dropped {obs_slot.failures} frames)"
        )
    except KeyboardInterrupt:
        pass
    finally:
        zenoh_node.close()


def main() -> None:
    """Run the replay node until completion or interruption."""
    rclpy.init()
    ros_node = rclpy.node.Node("dual_manip_fold_towel_replay")
    logger = ros_node.get_logger()
    try:
        ros_node.declare_parameter("traj_json", "")
        traj_json = str(
            ros_node.get_parameter("traj_json").value
        ).strip()
        if not traj_json:
            logger.error("missing ROS parameter 'traj_json'")
            return
        try:
            run_replay(traj_json, ros_node)
        except (FileNotFoundError, ValueError, TimeoutError) as error:
            logger.error(str(error))
    finally:
        try:
            ros_node.destroy_node()
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
