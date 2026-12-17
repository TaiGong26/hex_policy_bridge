################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-11-18
################################################################

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from bisect import bisect_right
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ...struct.device_struct import (
    ArmObservation,
    ArmState,
    DeviceObservationFrame,
    GripState,
)
from ...struct.geom_struct import Pose, Quaternion, Vector3
from ...utils import linear_interpolate, pose_interpolate


@dataclass(frozen=True)
class ObservationFrameAssemblyParam:
    """Parameters shared by every observation frame assembler.

    Attributes:
        now_fn (Callable[[], int]): Clock injected by the node, returning the
            current time in nanoseconds.
        queue_capacity (int): How many pushed observations are kept for the
            interpolation; the oldest one leaves first, and two are needed to
            bracket one instant.
        logger (Any | None): Logger that receives the refusal lines.
    """

    now_fn: Callable[[], int]
    queue_capacity: int = 50
    logger: Any | None = None

    def __post_init__(self) -> None:
        """Reject a history that cannot hold a pair of observations.

        Raises:
            ValueError: If the capacity is smaller than two.
        """
        if self.queue_capacity < 2:
            raise ValueError(
                "queue_capacity must be at least 2, "
                f"got {self.queue_capacity}")


class ObservationFrameAssemblyBase(ABC):
    """Assemble a single observation frame from the kept history.

    A frame is one stamp plus one sample of every declared device at that
    instant. Samples are deep copied on entry and on exit, so neither the
    device that produced one nor the caller that received a frame can change
    the kept history.
    """

    def __init__(self, params: ObservationFrameAssemblyParam) -> None:
        """Initialize the history buffer and the injected clock.

        Args:
            params (ObservationFrameAssemblyParam): Parameters of the
                assembler, already checked when the parameter object was
                built.
        """
        self._now_ns_fn = params.now_fn
        self._logger = params.logger
        self.__capacity = int(params.queue_capacity)
        self.__history: list[dict] = []
        self.__stamps: list[int] = []

    def push_obs(self, observation: dict) -> None:
        """Deep copy and store one observation into the history.

        The entry is inserted by its stamp so the history stays sorted; when
        the capacity is exceeded the oldest entry is dropped.

        Args:
            observation (dict): Output of ``Robot.read_obs()``, grouped under
                ``camera`` and ``arm`` and keyed by device name; a frame
                without a ``stamp_ns`` is ignored.
        """
        stamp_ns = observation.get("stamp_ns")
        if stamp_ns is None:
            return

        # physical memory isolation via deep copy
        safe_observation = copy.deepcopy(observation)

        # maintain chronological order (O(N) for list insertion)
        entry_ns = int(stamp_ns)
        if not self.__stamps or entry_ns >= self.__stamps[-1]:
            self.__history.append(safe_observation)
            self.__stamps.append(entry_ns)
        else:
            idx = bisect_right(self.__stamps, entry_ns)
            self.__history.insert(idx, safe_observation)
            self.__stamps.insert(idx, entry_ns)

        # enforce capacity
        if len(self.__history) > self.__capacity:
            self.__history = self.__history[-self.__capacity:]
            self.__stamps = self.__stamps[-self.__capacity:]

    def reset(self) -> None:
        """Purge the observation history and its stamp index."""
        self.__history = []
        self.__stamps = []

    @abstractmethod
    def get_obs(self) -> DeviceObservationFrame | None:
        """Assemble the frame of the instant this assembler works on.

        Returns:
            DeviceObservationFrame | None: Frame of the chosen instant, or
            ``None`` when the frame is refused.
        """

    def _latest_observation(self) -> dict | None:
        """Return the newest observation in the buffer.

        Returns:
            dict | None: Newest kept observation, or ``None`` when the
            history is empty.
        """
        return self.__history[-1] if self.__history else None

    def _assemble_frame_at(
            self,
            target_ns: int,
    ) -> DeviceObservationFrame | None:
        """Assemble a device observation frame at a given instant.

        Aligns every device in the topology to ``target_ns`` by locating the
        bracketing pair of kept observations and interpolating the arm states
        between them. Camera samples are taken from the nearest kept frame
        without interpolation.

        Args:
            target_ns (int): Target instant, in nanoseconds, at which every
                device must be sampled.

        Returns:
            DeviceObservationFrame | None: Frame containing the aligned
            camera and arm samples, or ``None`` when the observation history
            is empty or a device has no sample around ``target_ns``.
        """
        if not self.__history:
            return None

        # 1. single-shot temporal indexing (O(log N))
        idx = bisect_right(self.__stamps, target_ns)
        left_idx = idx - 1 if idx > 0 else None
        right_idx = idx if idx < len(self.__stamps) else None

        # 2. cameras are not interpolated: copy from the nearest frame
        anchor_idx = left_idx if left_idx is not None else right_idx
        anchor_obs = self.__history[anchor_idx]

        assembled = DeviceObservationFrame(
            stamp_ns=target_ns,
            camera=copy.deepcopy(anchor_obs["camera"]),
            arm={},
        )

        # 3. interpolate every arm state to the target instant
        for name in anchor_obs["arm"]:
            pair = (
                self.__history[left_idx]["arm"].get(name)
                if left_idx is not None else None,
                self.__history[right_idx]["arm"].get(name)
                if right_idx is not None else None,
            )

            if pair[0] is None and pair[1] is None:
                self._logger.logw(
                    f"[obs.assemble/missing] {name} has no samples")
                return None

            assembled["arm"][name] = self.__interpolate_arm(
                pair=pair,
                target_ns=target_ns,
            )

        return assembled

    def __interpolate_arm(
            self,
            pair: tuple[ArmObservation | None, ArmObservation | None],
            target_ns: int) -> ArmObservation:
        """Interpolate one arm and gripper pair to the target instant.

        When both sides of the bracketing pair exist, positions and the end
        effector pose are interpolated; velocities and efforts are copied
        from the older sample. When only one side exists, that sample is
        deep copied with its stamp replaced by ``target_ns``.

        Args:
            pair (tuple[ArmObservation | None, ArmObservation | None]):
                Left (at or before) and right (after) arm observations; either
                side may be ``None``.
            target_ns (int): Instant the frame describes, in nanoseconds.

        Returns:
            ArmObservation: Sample stamped ``target_ns``, never sharing
            memory with the kept history.
        """
        left, right = pair

        if left is not None and right is not None:
            elapsed = target_ns - left.stamp_ns
            duration = right.stamp_ns - left.stamp_ns

            blended_arm = None
            if left.arm_state and right.arm_state:
                blended_arm = ArmState(
                    arm_pos=linear_interpolate(
                        left.arm_state.arm_pos,
                        right.arm_state.arm_pos,
                        elapsed,
                        duration,
                    ),
                    arm_vel=left.arm_state.arm_vel.copy(),
                    arm_eff=left.arm_state.arm_eff.copy(),
                    ee_base=self.__interpolate_pose(
                        left.arm_state.ee_base,
                        right.arm_state.ee_base,
                        elapsed,
                        duration,
                    ),
                )

            blended_grip = None
            if left.grip_state and right.grip_state:
                blended_grip = GripState(
                    grip_pos=linear_interpolate(
                        left.grip_state.grip_pos,
                        right.grip_state.grip_pos,
                        elapsed,
                        duration,
                    ),
                    grip_vel=left.grip_state.grip_vel.copy(),
                    grip_eff=left.grip_state.grip_eff.copy(),
                )

            return ArmObservation(
                stamp_ns=target_ns,
                arm_state=blended_arm,
                grip_state=blended_grip,
            )

        source = left if left is not None else right
        return copy.deepcopy(ArmObservation(
            stamp_ns=target_ns,
            arm_state=source.arm_state,
            grip_state=source.grip_state,
        ))

    def __interpolate_pose(
            self,
            older: Pose,
            newer: Pose,
            elapsed: int,
            duration: int,
    ) -> Pose:
        """Interpolate one end-effector pose between two samples.

        The position moves in proportion; the orientation follows the
        shortest arc, so the result is a unit quaternion in ``(w, x, y, z)``
        order.

        Args:
            older (Pose): Pose of the older sample.
            newer (Pose): Pose of the newer sample.
            elapsed (int): Nanoseconds from the older sample to the instant.
            duration (int): Nanoseconds between the two samples.

        Returns:
            Pose: Pose at the instant, built from new components.
        """
        interp_values = pose_interpolate(
            start=self.__flatten_pose(older),
            target=self.__flatten_pose(newer),
            elapsed_ns=elapsed,
            duration_ns=duration,
        )
        return Pose(
            position=Vector3(
                x=float(interp_values[0]),
                y=float(interp_values[1]),
                z=float(interp_values[2]),
            ),
            orientation=Quaternion(
                w=float(interp_values[3]),
                x=float(interp_values[4]),
                y=float(interp_values[5]),
                z=float(interp_values[6]),
            ),
        )

    @staticmethod
    def __flatten_pose(pose: Pose) -> np.ndarray:
        """Convert one pose into the seven numbers the interpolation uses.

        Args:
            pose (Pose): Position and orientation of the end effector.

        Returns:
            np.ndarray: Seven values ordered
            ``(x, y, z, qw, qx, qy, qz)``.
        """
        pos = pose.position
        ori = pose.orientation
        return np.array(
            [pos.x, pos.y, pos.z, ori.w, ori.x, ori.y, ori.z],
            dtype=np.float64,
        )
