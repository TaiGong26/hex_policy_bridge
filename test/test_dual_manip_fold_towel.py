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
        --traj-json traj/traj_daul_manip_fold_towel.json
"""

from __future__ import annotations

import argparse
import json
import os
import time
import traceback
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
import rclpy.node
import zenoh
from ament_index_python.packages import get_package_share_directory
from hex_util_zenoh import HexZenohNode
from hex_util_zenoh.proto_util import pack, unpack

# Fixed trajectory JSON name, looked up under the package share directory
# or the source tree traj/ directory.
TRAJ_JSON_NAME = "traj_daul_manip_fold_towel.json"
# Number of action steps in one published block.
BLOCK_LEN = 8
# Trajectory steps advanced per new observation.
STRIDE = 1

# Zenoh topics shared with the simulator side.
OBS_TOPIC = "policy/dual/observation"
INFERENCE_TOPIC = "policy/dual/inference"
JOINT_TOPIC = "policy/dual/action"

# Zenoh network settings.
KEY_PREFIX = ""
ZENOH_MODE = "peer"
ZENOH_CONNECT: list[str] = []
ZENOH_LISTEN: list[str] = []
ZENOH_EXPRESS = False
ZENOH_CONFIG: str | None = None

# Timeout waiting for a new observation frame, in seconds.
OBS_TIMEOUT = 1800.0

# Fixed proto action fields: absolute joint targets with position control.
PROTO_ACTION_MODE = "abs"
PROTO_ARM_CTRL_MODE = "pos"
# Print at most this many callback tracebacks to avoid log flooding.
_MAX_CALLBACK_ERROR_LOGS = 3


def default_traj_json() -> Path:
    """Return the default trajectory JSON path.

    Returns:
        Path: Path under the installed package share directory, or under
        the source tree ``traj/`` directory when the package is not
        installed.
    """
    try:
        candidate = (
            Path(get_package_share_directory("hex_ros_policy_client"))
            / "traj"
            / TRAJ_JSON_NAME
        )
        if candidate.is_file():
            return candidate
    except Exception:  # noqa: BLE001
        pass
    return (
        Path(__file__).resolve().parents[1] / "traj" / TRAJ_JSON_NAME
    )


def key_expr(topic: str, prefix: str = "") -> str:
    """Build a Zenoh key expression from a topic and a prefix.

    Args:
        topic (str): Topic name, with or without surrounding slashes.
        prefix (str): Optional key prefix.

    Returns:
        str: Joined key expression.

    Raises:
        ValueError: If the topic name is empty.
    """
    clean_topic = topic.strip("/")
    clean_prefix = prefix.strip("/")
    if not clean_topic:
        raise ValueError("Zenoh topic must not be empty.")
    if clean_prefix:
        return f"{clean_prefix}/{clean_topic}"
    return clean_topic


def check_keys(keys: tuple[str, ...]) -> None:
    """Reject conflicting subscription and publication topics.

    Args:
        keys (tuple[str, ...]): Zenoh key expressions to check.

    Raises:
        ValueError: If two keys are equal.
    """
    if len(set(keys)) != len(keys):
        raise ValueError(f"Zenoh topics conflict: {keys}")


def build_zenoh_config(
    mode: str = "peer",
    connect: list[str] | None = None,
    listen: list[str] | None = None,
    config_file: str | None = None,
) -> Any:
    """Build a Zenoh configuration from the module settings.

    Args:
        mode (str): Zenoh mode, either ``"peer"`` or ``"client"``.
        connect (list[str] | None): Endpoints to connect to.
        listen (list[str] | None): Endpoints to listen on.
        config_file (str | None): Optional JSON5 configuration path that
            overrides the network arguments.

    Returns:
        Any: Zenoh configuration object.

    Raises:
        ValueError: If the mode is invalid, or if a client has no
            connect endpoint.
    """
    external = config_file or os.environ.get("ZENOH_CONFIG")
    if external:
        return zenoh.Config.from_file(os.path.expanduser(external))

    if mode not in ("peer", "client"):
        raise ValueError(
            f"zenoh_mode must be 'peer' or 'client', got {mode!r}"
        )
    connect = list(connect or [])
    listen = list(listen or [])
    if mode == "client" and not connect:
        raise ValueError(
            "zenoh_mode='client' requires at least one zenoh_connect"
        )

    config = zenoh.Config()
    config.insert_json5("mode", json.dumps(mode))
    if connect:
        config.insert_json5("connect/endpoints", json.dumps(connect))
    if listen:
        config.insert_json5("listen/endpoints", json.dumps(listen))
    return config


class ProtoNode(HexZenohNode):
    """Zenoh node with publisher creation matching the legacy transport.

    ``HexZenohNode`` does not forward publisher QoS options, so this class
    adds the legacy ``create_pub`` signature and return value.
    """

    def create_pub(
        self,
        topic: str,
        *,
        congestion_control: Any | None = None,
        express: bool | None = None,
    ) -> Any:
        """Declare one Zenoh publisher and return it.

        Args:
            topic (str): Zenoh key expression of the publisher.
            congestion_control (Any | None): Optional congestion control
                passed to ``declare_publisher``.
            express (bool | None): Optional express flag passed to
                ``declare_publisher``.

        Returns:
            Any: The declared publisher, or the existing one for ``topic``.

        Raises:
            RuntimeError: If the session has not been started.
        """
        if self._session is None:
            raise RuntimeError("Session not opened. Call start() first.")
        if topic in self._publishers:
            return self._publishers[topic]

        kwargs: dict[str, Any] = {}
        if congestion_control is not None:
            kwargs["congestion_control"] = congestion_control
        if express is not None:
            kwargs["express"] = express
        publisher = self._session.declare_publisher(topic, **kwargs)
        self._publishers[topic] = publisher
        return publisher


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


class ProtoHeaderObsSlot:
    """Single-slot observation mailbox that skips image decoding.

    The callback unpacks only the header and arm joint positions; the main
    loop consumes the latest parsed observation.
    """

    def __init__(self, active_arms: list[str]) -> None:
        """Create an empty observation slot.

        Args:
            active_arms (list[str]): Arm names in the order used by the
                protocol, for example ``["left", "right"]``.
        """
        self.__queue: deque[dict[str, Any]] = deque(maxlen=1)
        self.__active_arms = list(active_arms)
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
            obs = parse_proto_obs_header_qpos(blob, self.__active_arms)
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
        self.__queue.append(obs)

    def take(self) -> dict[str, Any] | None:
        """Pop and return the latest parsed observation.

        Returns:
            dict[str, Any] | None: Parsed observation, or ``None`` when
            empty.
        """
        if not self.__queue:
            return None
        return self.__queue.pop()


def parse_proto_obs_header_qpos(
    blob: bytes,
    active_arms: list[str],
) -> dict[str, Any]:
    """Extract the header and arm joint positions from an observation.

    Images are not decoded.

    Args:
        blob (bytes): Observation payload packed by ``proto_util``.
        active_arms (list[str]): Arm names in protocol order, for example
            ``["left", "right"]``.

    Returns:
        dict[str, Any]: Mapping with ``header`` holding ``secs`` and
        ``nsecs``, and ``qpos`` holding the concatenated arm and gripper
        positions or ``None``.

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
    header = {"secs": int(hdr["secs"]), "nsecs": int(hdr["nsecs"])}

    qpos = None
    arms = frame.get("arm")
    if isinstance(arms, dict) and all(name in arms for name in active_arms):
        arm_parts = []
        grip_parts = []
        valid = True
        for name in active_arms:
            entry = arms[name]
            pos_key = (
                "pos"
                if isinstance(entry, dict) and "pos" in entry
                else "arm_pos"
            )
            if not isinstance(entry, dict) or pos_key not in entry:
                valid = False
                break
            arm_parts.append(
                np.asarray(entry[pos_key], dtype=np.float64).reshape(-1)
            )
            if "grip_pos" in entry:
                grip_parts.append(
                    np.asarray(
                        entry["grip_pos"], dtype=np.float64
                    ).reshape(-1)
                )
        if valid:
            parts = arm_parts + (
                grip_parts
                if len(grip_parts) == len(active_arms)
                else []
            )
            qpos = np.concatenate(parts, axis=0)
    return {"header": header, "qpos": qpos}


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
        source_h5 (str): Source recording name stored in the file.
        traj_key (str): Trajectory key, defaulting to the file stem.
        action_space (str): Action space declared in the file.
        control_hz (float): Control frequency in Hz.
        active_arms (list[str]): Arm names in protocol order.
        arm_joints (list[int]): Joint count of each arm.
        grip_dim (list[int]): Gripper dimension of each arm.
        joint_names (list[str] | None): Optional joint names.
        init_qpos (np.ndarray | None): Optional initial joint positions.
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
        self.source_h5 = str(data.get("source_h5", ""))
        self.traj_key = str(data.get("traj_key", path.stem))
        self.action_space = str(data.get("action_space", "unknown"))
        self.control_hz = float(data["control_hz"])
        self.active_arms = [str(item) for item in data["active_arms"]]
        self.arm_joints = [int(item) for item in data["arm_joints"]]
        self.grip_dim = [int(item) for item in data["grip_dim"]]
        self.joint_names = (
            [str(item) for item in data["joint_names"]]
            if data.get("joint_names")
            else None
        )
        self.init_qpos = (
            np.asarray(data["init_qpos"], dtype=np.float64)
            if data.get("init_qpos") is not None
            else None
        )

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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    All settings except the trajectory path come from the module-level
    macros.

    Args:
        argv (list[str] | None): Argument list; ``None`` uses ``sys.argv``.

    Returns:
        argparse.Namespace: Parsed arguments with ``traj_json``.

    Raises:
        ValueError: If ``--traj-json`` is empty.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Standalone JSON trajectory replay node using HexZenohNode "
            "and proto_util with absolute joint targets."
        )
    )
    parser.add_argument(
        "--traj-json",
        default=str(default_traj_json()),
        help="Path of the fixed trajectory JSON file.",
    )
    args = parser.parse_args(argv)
    if not args.traj_json:
        raise ValueError(
            "missing --traj-json or TRAJ_JSON at the top of the script"
        )
    return args


def run_replay(
    args: argparse.Namespace,
    ros_node: rclpy.node.Node,
) -> None:
    """Run the observation-driven replay loop.

    Args:
        args (argparse.Namespace): Parsed command-line arguments.
        ros_node (rclpy.node.Node): ROS node used for lifecycle and
            logging.

    Raises:
        TimeoutError: If no observation arrives before ``OBS_TIMEOUT``.
    """
    logger = ros_node.get_logger()
    source = JsonTrajectorySource(args.traj_json, block_len=BLOCK_LEN)
    planner = StepPlanner(source.length, stride=STRIDE)

    obs_key = key_expr(OBS_TOPIC, KEY_PREFIX)
    inference_key = key_expr(INFERENCE_TOPIC, KEY_PREFIX)
    joint_key = key_expr(JOINT_TOPIC, KEY_PREFIX)
    check_keys((obs_key, inference_key, joint_key))

    zenoh_cfg = build_zenoh_config(
        mode=ZENOH_MODE,
        connect=ZENOH_CONNECT,
        listen=ZENOH_LISTEN,
        config_file=ZENOH_CONFIG,
    )
    zenoh_node = ProtoNode(zenoh_cfg)
    zenoh_node.start()

    obs_slot = ProtoHeaderObsSlot(source.active_arms)
    inference_slot = LatestBytesSlot()
    zenoh_node.create_sub(obs_key, obs_slot.put)
    zenoh_node.create_sub(inference_key, inference_slot.put)
    zenoh_node.create_pub(
        joint_key,
        congestion_control=zenoh.CongestionControl.BLOCK,
        express=bool(ZENOH_EXPRESS),
    )

    logger.info(
        f"[replay] JSON={source.path}\n"
        f"         trajectory {source.traj_key}: {source.length} steps "
        f"@ {source.control_hz:g} Hz, block T={source.block_len}, "
        f"observation driven (stride={planner.stride})\n"
        "         protocol: HexZenohNode + proto_util (abs / pos)\n"
        f"         subscribe {obs_key} (switch {inference_key}) -> "
        f"publish {joint_key}"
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

            obs = obs_slot.take()
            if obs is None:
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

            header = obs["header"]
            blk = source.block(start)
            payload = encode_proto_action(
                blk,
                header,
                active_arms=source.active_arms,
                arm_joints=source.arm_joints,
                grip_dim=source.grip_dim,
                control_hz=source.control_hz,
            )
            zenoh_node.pub(joint_key, payload)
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


def main(argv: list[str] | None = None) -> int:
    """Run the replay node until completion or interruption.

    Args:
        argv (list[str] | None): Argument list; ``None`` uses ``sys.argv``.

    Returns:
        int: Process exit code, ``0`` on normal return.
    """
    args = parse_args(argv)
    rclpy.init()
    ros_node = rclpy.node.Node("dual_manip_fold_towel_replay")
    try:
        run_replay(args, ros_node)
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
