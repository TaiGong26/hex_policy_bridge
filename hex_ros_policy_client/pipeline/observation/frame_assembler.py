################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-11-18
################################################################

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ...struct.device_struct import (
    ArmObservation,
    ArmState,
    CameraObservation,
    DeviceObservationFrame,
    GripState,
)
from ...struct.geom_struct import Pose, Quaternion, Vector3
from ...utils import linear_interpolate, pose_interpolate, time_util


@dataclass(frozen=True)
class BaseAssemblerParam:
    """Parameters shared by every observation frame assembler.

    Attributes:
        now_fn (Callable[[], int]): Clock injected by the node, returning the
            current time in nanoseconds.
        queue_capacity (int): How many samples each device queue keeps;
            the oldest one leaves first, and an arm needs two to bracket
            one instant.
        camera_sync_tolerance_ns (int): Largest distance in nanoseconds
            between a camera stamp and the frame instant; beyond it the
            frame is refused.
        logger (Any | None): Logger that receives the refusal lines.
    """

    now_fn: Callable[[], int]
    queue_capacity: int = 50
    camera_sync_tolerance_ns: int = 33 * time_util.NS_PER_MS
    logger: Any | None = None

    def __post_init__(self) -> None:
        """Reject a queue or a tolerance that cannot describe a frame.

        Raises:
            ValueError: If the capacity is smaller than two, or if the
                camera sync tolerance is not positive.
        """
        if self.queue_capacity < 2:
            raise ValueError(
                "queue_capacity must be at least 2, "
                f"got {self.queue_capacity}")
        if self.camera_sync_tolerance_ns <= 0:
            raise ValueError(
                "camera_sync_tolerance_ns must be positive, "
                f"got {self.camera_sync_tolerance_ns}")


class BaseAssembler(ABC):
    """Hold the per-device camera and arm queues shared by assemblers.

    A frame is one stamp plus one sample of every declared device at that
    instant. Camera frames and arm states are queued separately. Inputs are
    deep copied on entry and queries return independent copies, so neither
    the device that produced one nor the caller that received a frame can
    change the kept samples.

    Each arm is timed by its own ``ArmObservation.stamp_ns``. The assembled
    frame is the first place a top-level ``stamp_ns`` appears, and it equals
    the target instant chosen by the subclass.
    """

    def __init__(self, params: BaseAssemblerParam) -> None:
        """Initialize the device queues and the injected clock.

        Args:
            params (BaseAssemblerParam): Parameters of the
                assembler, already checked when the parameter object was
                built.
        """
        self._now_ns_fn = params.now_fn
        self._logger = params.logger
        self.__capacity = int(params.queue_capacity)
        self._camera_queue: dict[str, list[CameraObservation]] = {}
        self._camera_stamps: dict[str, list[int]] = {}
        self._arm_queue: dict[str, list[ArmObservation]] = {}
        self._arm_stamps: dict[str, list[int]] = {}

    def push_camera(
            self,
            cameras: dict[str, CameraObservation | None],
    ) -> None:
        """Insert one frame for each camera that has one.

        A ``None`` sample is skipped. Each camera queue stays strictly
        increasing by ``rgb.ts_ns``; an equal stamp replaces the kept frame,
        and a late stamp is inserted at the position found by binary search.
        The oldest frame leaves when the queue is full.

        Args:
            cameras (dict[str, CameraObservation | None]): Camera name to
                its newest frame.
        """
        for name, sample in cameras.items():
            if sample is None:
                continue
            sample = copy.deepcopy(sample)
            queue = self._camera_queue.setdefault(name, [])
            stamps = self._camera_stamps.setdefault(name, [])
            stamp_ns = int(sample.rgb.ts_ns)
            index = bisect_left(stamps, stamp_ns)
            if index < len(stamps) and stamps[index] == stamp_ns:
                queue[index] = sample
                continue
            queue.insert(index, sample)
            stamps.insert(index, stamp_ns)
            if len(queue) > self.__capacity:
                del queue[:-self.__capacity]
                del stamps[:-self.__capacity]

    def push_arm(
            self,
            arms: dict[str, ArmObservation | None],
    ) -> None:
        """Insert one state for each arm that has one.

        A ``None`` sample or a sample without a stamp is skipped. Each arm
        queue stays strictly increasing by ``stamp_ns``; an equal stamp
        replaces the kept sample, and a late stamp is inserted at the
        position found by binary search. The oldest state leaves when the
        queue is full.

        Args:
            arms (dict[str, ArmObservation | None]): Arm name to its newest
                state.
        """
        for name, sample in arms.items():
            if sample is None or sample.stamp_ns is None:
                continue
            sample = copy.deepcopy(sample)
            queue = self._arm_queue.setdefault(name, [])
            stamps = self._arm_stamps.setdefault(name, [])
            stamp_ns = int(sample.stamp_ns)
            index = bisect_left(stamps, stamp_ns)
            if index < len(stamps) and stamps[index] == stamp_ns:
                queue[index] = sample
                continue
            queue.insert(index, sample)
            stamps.insert(index, stamp_ns)
            if len(queue) > self.__capacity:
                del queue[:-self.__capacity]
                del stamps[:-self.__capacity]

    def reset(self) -> None:
        """Purge the camera queues and the arm queues."""
        self._camera_queue = {}
        self._camera_stamps = {}
        self._arm_queue = {}
        self._arm_stamps = {}

    def arrived_names(self) -> set[str]:
        """Return the devices that have at least one kept sample.

        Returns:
            set[str]: Camera and arm names whose queues are not empty.
        """
        return {
            name
            for queues in (self._camera_queue, self._arm_queue)
            for name, queue in queues.items()
            if queue
        }

    def sample_ages(self, now_ns: int) -> dict[str, int]:
        """Return the age of the newest sample of every queued device.

        Args:
            now_ns (int): Time of this query, in nanoseconds.

        Returns:
            dict[str, int]: Device name to the age of its newest sample, in
            nanoseconds. A device whose newest sample has no stamp is absent.
        """
        ages = {}
        for name, queue in self._camera_queue.items():
            if queue:
                ages[name] = now_ns - int(queue[-1].rgb.ts_ns)
        for name, queue in self._arm_queue.items():
            if queue and queue[-1].stamp_ns is not None:
                ages[name] = now_ns - int(queue[-1].stamp_ns)
        return ages

    @abstractmethod
    def get_obs(self) -> DeviceObservationFrame | None:
        """Assemble the frame of the instant this assembler works on.

        Returns:
            DeviceObservationFrame | None: Frame of the chosen instant, or
            ``None`` when the frame is refused.
        """

    def _bracket_indexes(
            self,
            stamps: list[int],
            target_ns: int,
    ) -> tuple[int | None, int | None] | None:
        """Return the indexes that bracket one instant in a stamp list.

        The list is kept strictly increasing on insertion, so this is a
        binary search and does not scan the samples.

        Args:
            stamps (list[int]): Strictly increasing stamps, in nanoseconds.
            target_ns (int): Instant to bracket, in nanoseconds.

        Returns:
            tuple | None: Left and right indexes. The left sample is stamped
            at or before ``target_ns`` and the right one after it. Either
            index may be ``None`` when the instant falls outside the kept
            stamps. ``None`` when the list is empty.
        """
        if not stamps:
            return None
        index = bisect_right(stamps, target_ns)
        left_idx = index - 1 if index > 0 else None
        right_idx = index if index < len(stamps) else None
        return left_idx, right_idx

    def _camera_at(
            self,
            name: str,
            target_ns: int,
    ) -> CameraObservation | None:
        """Return the kept camera frame bracketing an instant.

        The older side of the bracket is preferred; the earliest newer frame
        is used only when no kept frame precedes the instant.

        Args:
            name (str): Camera name.
            target_ns (int): Instant the frame should describe, in
                nanoseconds.

        Returns:
            CameraObservation | None: An independent copy of that frame, or
            ``None`` when that camera has no kept frame.
        """
        pair = self._bracket_indexes(
            stamps=self._camera_stamps.get(name, []),
            target_ns=target_ns,
        )
        if pair is None:
            return None
        left_idx, right_idx = pair
        index = left_idx if left_idx is not None else right_idx
        if index is None:
            return None
        
        return copy.deepcopy(self._camera_queue[name][index])

    def _arm_at(
            self,
            name: str,
            target_ns: int,
    ) -> ArmObservation | None:
        """Place one arm at an instant from its own queue.

        Args:
            name (str): Arm name.
            target_ns (int): Instant the sample should describe, in
                nanoseconds.

        Returns:
            ArmObservation | None: Interpolated sample, or ``None`` when
            that arm has no kept state.
        """
        pair = self._bracket_indexes(
            stamps=self._arm_stamps.get(name, []),
            target_ns=target_ns,
        )
        if pair is None:
            return None
        left_idx, right_idx = pair
        queue = self._arm_queue[name]
        return self.__interpolate_arm(
            pair=(
                queue[left_idx] if left_idx is not None else None,
                queue[right_idx] if right_idx is not None else None,
            ),
            target_ns=target_ns,
        )

    def __interpolate_arm(
            self,
            pair: tuple[ArmObservation | None, ArmObservation | None],
            target_ns: int) -> ArmObservation:
        """Interpolate one arm and gripper pair to the target instant.

        When both sides of the bracketing pair exist and carry arm state,
        positions and the end effector pose are interpolated; velocities and
        efforts are copied from the older sample. When only one side exists,
        that sample is deep copied with its stamp replaced by ``target_ns``.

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
