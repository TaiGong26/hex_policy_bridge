################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-11-18
################################################################

from __future__ import annotations

from abc import ABC, abstractmethod
from bisect import bisect_right
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

from ...struct.device_struct import (
    ArmObservation,
    ArmState,
    CameraObservation,
    DeviceObservationFrame,
    GripState,
    ImageFrame,
)
from ...struct.geom_struct import Pose, Quaternion, Vector3
from ...utils import linear_interpolate, pose_interpolate


@dataclass(frozen=True)
class ObservationFrameAssemblyParam:
    """Hold what every observation frame assembler needs at run time.

    Attributes:
        now_fn (Callable[[], int]): Clock injected by the node, returning the
            current time in nanoseconds.
        queue_capacity (int): How many pushed observations are kept for the
            blending; the oldest one leaves first, and two are needed to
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
    """Assemble the frame that the protocol layer publishes.

    A frame is one stamp plus one sample of every declared device at that
    instant. The node pushes the newest observations and asks for a frame at
    its own rate; this class keeps those observations and places every
    device at the instant a subclass asks for.

    Samples are copied on the way in and on the way out, so neither the device
    that produced one nor the caller that received a frame can change the kept
    history.

    Choosing the instant and refusing a frame are policy and stay in the
    subclass; keeping the observations and blending them happens once, here.
    """

    def __init__(self, params: ObservationFrameAssemblyParam) -> None:
        """Store the clock, the logger and an empty history.

        Args:
            params (ObservationFrameAssemblyParam): Parameters of the
                assembler, already checked when the parameter object was
                built.
        """
        self._now_ns_fn = params.now_fn
        self._logger = params.logger
        self.__history: deque[dict] = deque(maxlen=int(params.queue_capacity))

    def push_obs(self, observation: dict) -> None:
        """Keep one observation so a later frame can be blended from it.

        The device layer already returns independent copies from
        ``get_obs``, so the history holds them directly without copying
        again.

        Args:
            observation (dict): Output of ``Robot.read_obs()``, grouped under
                ``camera`` and ``arm`` and keyed by device name.
        """
        kept_observation: dict = {
            "camera": dict(observation["camera"]),
            "arm": dict(observation["arm"]),
        }
        self.__history.append(kept_observation)

    def reset(self) -> None:
        """Forget the kept observations so a new task starts empty."""
        self.__history.clear()

    @abstractmethod
    def get_obs(self) -> DeviceObservationFrame | None:
        """Assemble the frame of the instant this assembler works on.

        Returns:
            DeviceObservationFrame | None: ``{"stamp_ns", "camera", "arm"}``
            when every device can be placed at that instant, ``None`` when the
            frame is refused.
        """

    def _latest_observation(self) -> dict | None:
        """Return the newest kept observation.

        Returns:
            dict | None: Output of ``Robot.read_obs()``, ``None`` before the
            first one arrives.
        """
        return self.__history[-1] if self.__history else None

    def _blend_frame_at(self, target_ns: int) -> DeviceObservationFrame | None:
        """Place every device at one instant and return the frame.

        Every array of the frame is new, so a caller cannot reach the kept
        observations through it. Images are not blended, a picture cannot be
        interpolated, so the newest one is copied. Arm positions and the end
        effector pose are blended; velocities and efforts are copied from the
        older sample.

        Args:
            target_ns (int): Instant the frame describes, in nanoseconds.

        Returns:
            DeviceObservationFrame | None: ``{"stamp_ns", "camera", "arm"}``
            at ``target_ns``,
            ``None`` when an arm has no sample, or no pair of samples that
            brackets the instant.
        """
        latest_observation = self._latest_observation()
        if latest_observation is None:
            return None
        assembled_frame = DeviceObservationFrame(
            stamp_ns=target_ns,
            camera={},
            arm={},
        )
        for device_name, camera_sample in latest_observation[
                "camera"].items():
            assembled_frame["camera"][device_name] = (
                self.__copy_camera_for_output(
                    camera_sample=camera_sample))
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
            assembled_frame["arm"][device_name] = self.__blend_arm(
                pair=pair,
                target_ns=target_ns,
            )
        return assembled_frame

    def __find_nearest_pair(
            self, device_name: str,
            target_ns: int,
    ) -> tuple[ArmObservation | None, ArmObservation | None] | None:
        """Find the samples nearest to the instant in the history.

        Uses binary search on the stamp of each kept observation for the
        arm, so the search is logarithmic. The history is expected to hold
        strictly increasing stamps; a non-monotonic entry is skipped.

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


    @staticmethod
    def __blend_arm(
            pair: tuple[ArmObservation | None, ArmObservation | None],
            target_ns: int) -> ArmObservation:
        """Place one arm of the topology at the instant.

        When both sides exist, positions and the end effector pose are
        linearly interpolated; velocities and efforts are copied from the
        left sample. When only one side exists, that sample is returned with
        its stamp replaced by ``target_ns``.

        Args:
            pair (tuple): Left and right ``ArmObservation`` of the same arm;
            either side may be ``None`` when the instant falls outside the
            kept range.
            target_ns (int): Instant the frame describes, in nanoseconds.

        Returns:
            ArmObservation: Sample stamped ``target_ns``.
        """
        left, right = pair
        if left is not None and right is not None:
            elapsed_ns = target_ns - left.stamp_ns
            duration_ns = right.stamp_ns - left.stamp_ns
            blended_arm_state = None
            if right.arm_state is not None:
                blended_arm_state = ArmState(
                    arm_pos=linear_interpolate(
                        start=left.arm_state.arm_pos,
                        target=right.arm_state.arm_pos,
                        elapsed_ns=elapsed_ns,
                        duration_ns=duration_ns,
                    ),
                    arm_vel=left.arm_state.arm_vel.copy(),
                    arm_eff=left.arm_state.arm_eff.copy(),
                    ee_base=ObservationFrameAssemblyBase.__blend_pose(
                        older_pose=left.arm_state.ee_base,
                        newer_pose=right.arm_state.ee_base,
                        elapsed_ns=elapsed_ns,
                        duration_ns=duration_ns,
                    ),
                )
            blended_grip_state = None
            if (left.grip_state is not None
                    and right.grip_state is not None):
                blended_grip_state = GripState(
                    grip_pos=linear_interpolate(
                        start=left.grip_state.grip_pos,
                        target=right.grip_state.grip_pos,
                        elapsed_ns=elapsed_ns,
                        duration_ns=duration_ns,
                    ),
                    grip_vel=left.grip_state.grip_vel.copy(),
                    grip_eff=left.grip_state.grip_eff.copy(),
                )
            return ArmObservation(
                stamp_ns=target_ns,
                arm_state=blended_arm_state,
                grip_state=blended_grip_state,
            )
        single = left if left is not None else right
        return ArmObservation(
            stamp_ns=target_ns,
            arm_state=single.arm_state,
            grip_state=single.grip_state,
        )

    @staticmethod
    def __copy_camera_for_output(
            camera_sample: CameraObservation | None
    ) -> CameraObservation | None:
        """Copy one camera sample so the output frame owns its buffers.

        Args:
            camera_sample (CameraObservation | None): Sample kept in the
            history.

        Returns:
            CameraObservation | None: Sample whose images are new arrays,
            ``None`` when there was no sample.
        """
        if camera_sample is None:
            return None
        return CameraObservation(
            rgb=ObservationFrameAssemblyBase.__copy_image_for_output(
                image=camera_sample.rgb),
            depth=None if camera_sample.depth is None
            else ObservationFrameAssemblyBase.__copy_image_for_output(
                image=camera_sample.depth),
        )

    @staticmethod
    def __copy_image_for_output(image: ImageFrame) -> ImageFrame:
        """Copy one image so the output frame owns its pixel buffer.

        Args:
            image (ImageFrame): Image kept in the history.

        Returns:
            ImageFrame: Same stamp, encoding and geometry, with a new buffer.
        """
        return ImageFrame(
            ts_ns=image.ts_ns,
            encoding=image.encoding,
            width=image.width,
            height=image.height,
            data=image.data.copy(),
        )

    @staticmethod
    def __blend_pose(older_pose: Pose, newer_pose: Pose, elapsed_ns: int,
                     duration_ns: int) -> Pose:
        """Place one end effector pose at the instant.

        The position moves in proportion; the orientation follows the shortest
        arc, so the result is a unit quaternion in ``(w, x, y, z)`` order.

        Args:
            older_pose (Pose): Pose of the older sample.
            newer_pose (Pose): Pose of the newer sample.
            elapsed_ns (int): Nanoseconds from the older sample to the
                instant.
            duration_ns (int): Nanoseconds between the two samples.

        Returns:
            Pose: Pose at the instant.
        """
        blended_values = pose_interpolate(
            start=ObservationFrameAssemblyBase.__flatten_pose(
                pose=older_pose),
            target=ObservationFrameAssemblyBase.__flatten_pose(
                pose=newer_pose),
            elapsed_ns=elapsed_ns,
            duration_ns=duration_ns,
        )
        return Pose(
            position=Vector3(
                x=float(blended_values[0]),
                y=float(blended_values[1]),
                z=float(blended_values[2]),
            ),
            orientation=Quaternion(
                w=float(blended_values[3]),
                x=float(blended_values[4]),
                y=float(blended_values[5]),
                z=float(blended_values[6]),
            ),
        )

    @staticmethod
    def __flatten_pose(pose: Pose) -> np.ndarray:
        """Read one pose as the seven numbers the interpolation works on.

        Args:
            pose (Pose): Position and orientation of the end effector.

        Returns:
            np.ndarray: Seven values ordered
            ``(x, y, z, qw, qx, qy, qz)``.
        """
        position = pose.position
        orientation = pose.orientation
        return np.array([position.x, position.y, position.z,
                         orientation.w, orientation.x,
                         orientation.y, orientation.z], dtype=np.float64)
