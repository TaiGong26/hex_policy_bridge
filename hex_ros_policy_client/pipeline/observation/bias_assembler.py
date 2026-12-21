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
class BiasAssemblerParam(BaseAssemblerParam):
    """Parameters of the assembler that follows the biased clock.

    Attributes:
        bias_ns (int): Offset added to the clock to choose the frame instant,
            in nanoseconds; zero asks for the current instant, a negative
            one asks for an instant the samples already cover.
    """

    bias_ns: int = 0


class BiasAssembler(BaseAssembler):
    """Place every device at the instant the clock reports plus a bias.

    The instant comes from the injected clock, so it does not depend on when
    the observations arrived. A picture cannot be blended, so each one has to
    sit within ``camera_sync_tolerance_ns`` of that instant; the arm
    positions and the end effector are blended from the kept observations.
    """

    def __init__(self, params: BiasAssemblerParam) -> None:
        """Store the bias and the camera sync tolerance.

        Args:
            params (BiasAssemblerParam): Parameters of the assembler, already
                checked when the parameter object was built.
        """
        super().__init__(params=params)
        self.__bias_ns = int(params.bias_ns)
        self.__camera_sync_tolerance_ns = int(params.camera_sync_tolerance_ns)

    def get_obs(self) -> DeviceObservationFrame | None:
        """Assemble the frame based on the current clock plus a bias.

        Uses ``now + bias_ns`` as the frame instant. Every camera is taken
        from the sample at or before that instant, or the earliest newer one
        when none precedes it, and must sit within ``camera_sync_tolerance_ns``
        of it. Arm states are interpolated from their own queues.

        Returns:
            DeviceObservationFrame | None: Frame stamped at the biased
            instant, or ``None`` when the frame is refused.
        """
        if not self._camera_queue and not self._arm_queue:
            return None

        target_ns = self._now_ns_fn() + self.__bias_ns
        
        # cameras
        cameras = {}
        for name in self._camera_queue:
            sample = self._camera_at(name=name, target_ns=target_ns)
            if sample is None:
                self._logger.logw(
                    f"[obs.assemble/source_missing] camera {name} missing")
                return None
            
            distance = abs(sample.rgb.ts_ns - target_ns)
            if distance > self.__camera_sync_tolerance_ns:
                limit_ms = time_util.ns_to_ms(self.__camera_sync_tolerance_ns)
                error_ms = time_util.ns_to_ms(distance)
                self._logger.logw(
                    f"[obs.assemble/camera_stale] camera {name} distance "
                    f"{error_ms:.1f}ms > {limit_ms:.1f}ms")
                return None
            
            cameras[name] = copy.deepcopy(sample)

    
        # arms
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
