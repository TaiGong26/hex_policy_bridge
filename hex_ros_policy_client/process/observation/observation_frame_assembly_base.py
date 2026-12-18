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
    instant. Inputs are deep copied on entry and outputs on exit, so neither
    the device that produced one nor the caller that received a frame can
    change the kept history.

    ``Robot.read_obs()`` supplies camera and arm samples only; it has no
    top-level ``stamp_ns``. Each arm is timed by its own
    ``ArmObservation.stamp_ns``. The assembled frame is the first place a
    top-level ``stamp_ns`` appears, and it equals the target instant chosen
    by the subclass.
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

    def push_obs(self, observation: dict) -> None:
        """Deep copy and append one ``Robot.read_obs()`` snapshot.

        Arrival order is kept; there is no top-level stamp to sort on. When
        the capacity is exceeded the oldest entry is dropped.

        Args:
            observation (dict): Output of ``Robot.read_obs()``, grouped under
                ``camera`` and ``arm`` and keyed by device name.
        """
        self.__history.append(copy.deepcopy(observation))
        if len(self.__history) > self.__capacity:
            self.__history = self.__history[-self.__capacity:]

    def reset(self) -> None:
        """Purge the observation history."""
        self.__history = []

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

        Cameras are taken from the newest kept observation without
        interpolation. Each arm is placed by finding the bracketing pair of
        that arm's own samples in history and interpolating between them.

        Args:
            target_ns (int): Target instant, in nanoseconds, at which every
                device must be sampled.

        Returns:
            DeviceObservationFrame | None: Frame containing the aligned
            camera and arm samples, or ``None`` when the observation history
            is empty or an arm has no usable sample around ``target_ns``.
        """
        latest_observation = self._latest_observation()
        if latest_observation is None:
            return None

        assembled = DeviceObservationFrame(
            stamp_ns=target_ns,
            camera=copy.deepcopy(latest_observation["camera"]),
            arm={},
        )

        for device_name, arm_sample in latest_observation["arm"].items():
            if arm_sample is None or arm_sample.arm_state is None:
                self._logger.logw(
                    f"[obs.assemble/source_missing] whole frame dropped: "
                    f"arm {device_name} has no sample")
                return None
            pair = self.__find_nearest_pair(
                device_name=device_name,
                target_ns=target_ns,
            )
            if pair is None:
                self._logger.logw(
                    f"[obs.assemble/source_missing] whole frame dropped: "
                    f"arm {device_name} has no sample in history")
                return None
            assembled["arm"][device_name] = self.__interpolate_arm(
                pair=pair,
                target_ns=target_ns,
            )

        return assembled

    def __find_nearest_pair(
            self,
            device_name: str,
            target_ns: int,
    ) -> tuple[ArmObservation | None, ArmObservation | None] | None:
        """Find the samples of one arm nearest to the target instant.

        Builds a monotonic stamp sequence from that arm's
        ``ArmObservation.stamp_ns`` across the history and bisects it. A
        non-monotonic entry is skipped.

        Args:
            device_name (str): Arm name of the topology.
            target_ns (int): Instant the frame describes, in nanoseconds.

        Returns:
            tuple | None: Left and right ``ArmObservation`` of that arm; the
            left one is stamped at or before ``target_ns`` and the right one
            after it. Either side may be ``None`` when the instant falls
            outside the range of the kept stamps. ``None`` when no sample of
            the arm exists in the history at all.
        """
        stamps: list[int] = []
        samples: list[ArmObservation] = []
        last_ns = -1
        for kept_observation in self.__history:
            arm_sample = kept_observation["arm"].get(device_name)
            if arm_sample is None or arm_sample.stamp_ns is None:
                continue
            if arm_sample.stamp_ns <= last_ns:
                continue
            stamps.append(arm_sample.stamp_ns)
            samples.append(arm_sample)
            last_ns = arm_sample.stamp_ns
        if not samples:
            return None
        index = bisect_right(stamps, target_ns)
        left = samples[index - 1] if index > 0 else None
        right = samples[index] if index < len(samples) else None
        return left, right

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
            if left.arm_state is not None and right.arm_state is not None:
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
            if left.grip_state is not None and right.grip_state is not None:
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
