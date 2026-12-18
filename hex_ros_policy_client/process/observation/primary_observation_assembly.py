################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-11-18
################################################################

from __future__ import annotations

from dataclasses import dataclass

from ...struct.device_struct import DeviceObservationFrame
from .observation_frame_assembly_base import (
    ObservationFrameAssemblyBase,
    ObservationFrameAssemblyParam,
)

from ...utils import time_util


@dataclass(frozen=True)
class PrimaryAssemblyParam(ObservationFrameAssemblyParam):
    """Parameters of the assembler that follows the primary camera.

    Attributes:
        primary_camera (str): Camera name whose stamp becomes the frame
            instant; it has to be one of the declared cameras.
        camera_sync_tolerance_ns (int): Largest distance in nanoseconds
            between another camera stamp and the primary one; beyond it the
            frame is refused, because the pictures would not describe one
            instant.
    """

    primary_camera: str = ""
    camera_sync_tolerance_ns: int = 50 * time_util.NS_PER_MS

    def __post_init__(self) -> None:
        """Reject a missing primary camera or a bad sync tolerance.

        Raises:
            ValueError: If the primary camera name is empty or the sync
                tolerance is not positive.
        """
        super().__post_init__()
        if not self.primary_camera:
            raise ValueError("primary_camera must be a camera name")
        if self.camera_sync_tolerance_ns <= 0:
            raise ValueError(
                "camera_sync_tolerance_ns must be positive, "
                f"got {self.camera_sync_tolerance_ns}")


class PrimaryObservationAssembly(ObservationFrameAssemblyBase):
    """Place every device at the instant the primary camera reports.

    The primary picture is used as it is, so its stamp is the instant of the
    frame and no clock is read. Every other picture has to sit within
    ``camera_sync_tolerance_ns`` of it, and the arm positions and the end
    effector are blended from the kept observations.
    """

    def __init__(self, params: PrimaryAssemblyParam) -> None:
        """Store the primary camera and the camera sync tolerance.

        Args:
            params (PrimaryAssemblyParam): Parameters of the assembler,
                already checked when the parameter object was built.
        """
        super().__init__(params=params)
        self.__primary_camera = params.primary_camera
        self.__camera_sync_tolerance_ns = int(params.camera_sync_tolerance_ns)

    def get_obs(self) -> DeviceObservationFrame | None:
        """Assemble the frame anchored to the primary camera's instant.

        Uses the stamp of the primary camera picture as the frame instant,
        refuses the frame when any camera is missing or sits further than
        ``camera_sync_tolerance_ns`` from that instant, and delegates the
        arm interpolation to the base assembler.

        Returns:
            DeviceObservationFrame | None: Frame stamped at the primary
            camera instant, or ``None`` when the frame is refused.
        """
        latest = self._latest_observation()
        if latest is None:
            return None

        primary = latest["camera"].get(self.__primary_camera)
        if primary is None:
            self._logger.logw(
                f"[obs.assemble/source_missing] primary camera "
                f"{self.__primary_camera} missing")
            return None

        target_ns = primary.rgb.ts_ns

        # validate inter-camera synchronization
        for name, sample in latest["camera"].items():
            if name == self.__primary_camera:
                continue

            if sample is None:
                self._logger.logw(
                    f"[obs.assemble/source_missing] camera {name} missing")
                return None

            sync_error = abs(sample.rgb.ts_ns - target_ns)
            if sync_error > self.__camera_sync_tolerance_ns:
                limit_ms = time_util.ns_to_ms(self.__camera_sync_tolerance_ns)
                error_ms = time_util.ns_to_ms(sync_error)
                self._logger.logw(
                    f"[obs.assemble/camera_sync] camera {name} skew "
                    f"{error_ms:.1f}ms > {limit_ms:.1f}ms")
                return None

        return self._assemble_frame_at(target_ns=target_ns)
