################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-11-18
################################################################

from __future__ import annotations

import copy
from dataclasses import dataclass

from ...struct.device_struct import DeviceObservationFrame
from .frame_assembler import (
    BaseAssembler,
    BaseAssemblerParam,
)

from ...utils import time_util


@dataclass(frozen=True)
class PrimaryAssemblerParam(BaseAssemblerParam):
    """Parameters of the assembler that follows the primary camera.

    Attributes:
        primary_camera (str): Camera name whose stamp becomes the frame
            instant; it has to be one of the declared cameras.
    """

    primary_camera: str = ""

    def __post_init__(self) -> None:
        """Reject a missing primary camera.

        Raises:
            ValueError: If the primary camera name is empty.
        """
        super().__post_init__()
        if not self.primary_camera:
            raise ValueError("primary_camera must be a camera name")


class PrimaryAssembler(BaseAssembler):
    """Place every device at the instant the primary camera reports.

    The primary picture is used as it is, so its stamp is the instant of the
    frame and no clock is read. Every other picture has to sit within
    ``camera_sync_tolerance_ns`` of it, and the arm positions and the end
    effector are blended from the kept observations.
    """

    def __init__(self, params: PrimaryAssemblerParam) -> None:
        """Store the primary camera and the camera sync tolerance.

        Args:
            params (PrimaryAssemblerParam): Parameters of the assembler,
                already checked when the parameter object was built.
        """
        super().__init__(params=params)
        self.__primary_camera = params.primary_camera
        self.__camera_sync_tolerance_ns = int(
            params.camera_sync_tolerance_ns)

    def get_obs(self) -> DeviceObservationFrame | None:
        """Assemble the frame anchored to the primary camera's instant.

        Uses the newest primary camera frame as the instant. Every other
        camera is taken from the sample at or before that instant, or the
        earliest newer one when none precedes it, and must sit within
        ``camera_sync_tolerance_ns`` of it. Arm states are interpolated from
        their own queues.

        Returns:
            DeviceObservationFrame | None: Frame stamped at the primary
            camera instant, or ``None`` when the frame is refused.
        """
        primary_queue = self._camera_queue.get(self.__primary_camera)
        if not primary_queue:
            self._logger.logw(
                f"[obs.assemble/source_missing] primary camera "
                f"{self.__primary_camera} missing")
            return None

        target_ns = primary_queue[-1].rgb.ts_ns
        cameras = {}
        for name in self._camera_queue:
            sample = self._camera_at(name=name, target_ns=target_ns)
            if sample is None:
                self._logger.logw(
                    f"[obs.assemble/source_missing] camera {name} missing")
                return None
            
            if name == self.__primary_camera:
                cameras[name] = sample
                continue
            sync_error = abs(sample.rgb.ts_ns - target_ns)
            if sync_error > self.__camera_sync_tolerance_ns:
                limit_ms = time_util.ns_to_ms(self.__camera_sync_tolerance_ns)
                error_ms = time_util.ns_to_ms(sync_error)
                
                self._logger.logw(
                    f"[obs.assemble/camera_sync] camera {name} skew "
                    f"{error_ms:.1f}ms > {limit_ms:.1f}ms")
                return None
            
            cameras[name] = sample

        arms = {}
        for name, queue in self._arm_queue.items():
            
            if not queue or queue[-1].arm_state is None:
                self._logger.logw(
                    f"[obs.assemble/source_missing] whole frame dropped: "
                    f"arm {name} has no sample")
                return None
            
            placed = self._arm_at(name=name, target_ns=target_ns)
            if placed is None:
                self._logger.logw(
                    f"[obs.assemble/source_missing] whole frame dropped: "
                    f"arm {name} has no sample in history")
                return None
            
            arms[name] = placed

        return DeviceObservationFrame(
            stamp_ns=target_ns,
            camera=cameras,
            arm=arms,
        )
