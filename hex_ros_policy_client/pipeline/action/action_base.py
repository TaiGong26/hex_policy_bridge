################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-11-18
################################################################

from __future__ import annotations

from abc import ABC, abstractmethod
from bisect import bisect_left
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

import copy
import numpy as np

from ...utils import time_util
from ...struct.cmd_struct import ControlIntent
from ...utils import time_util
from ...struct.device_struct import DeviceObservationFrame
from ...utils import time_util
from ...struct.geom_struct import Pose

# How many observations are kept, so the increments have a reference to use.
DEFAULT_ANCHOR_CAPACITY = 100


@dataclass(frozen=True)
class ActionParam:
    """Parameters every action pipeline takes.

    Attributes:
        now_fn (Callable[[], int]): Clock injected by the node, returning the
            current time in nanoseconds.
        state_match_tolerance_ns (int): Largest distance in nanoseconds
            between a chunk stamp and the observation used as its
            reference; beyond it the chunk has no usable reference.
        anchor_capacity (int): How many observations are kept; the oldest
            one is dropped first.
        logger (Any | None): Logger used for drop lines.
    """

    now_fn: Callable[[], int]
    state_match_tolerance_ns: int
    anchor_capacity: int = DEFAULT_ANCHOR_CAPACITY
    logger: Any | None = None

    def __post_init__(self) -> None:
        """Reject a limit that cannot describe a history.

        Raises:
            ValueError: If the tolerance or the capacity is not positive.
        """
        if self.state_match_tolerance_ns <= 0:
            raise ValueError(
                "state_match_tolerance_ns must be positive, "
                f"got {self.state_match_tolerance_ns}")
        if self.anchor_capacity <= 0:
            raise ValueError(
                "anchor_capacity must be positive, "
                f"got {self.anchor_capacity}")


class ActionBase(ABC):
    """Base class of the action pipelines.

    The node calls :meth:`push_chunk` when a chunk arrives, :meth:`push_obs`
    for every observation it publishes, :meth:`get_target` on every control
    tick and :meth:`reset` when a task starts. The calls interleave, so no
    order between them is assumed.
    """

    def __init__(self, params: ActionParam) -> None:
        """Initialize the reference buffer.

        Args:
            params (ActionParam): Parameters of the action pipeline.
        """
        self._now_ns_fn = params.now_fn
        self._logger = params.logger
        self.__state_match_tolerance_ns = int(params.state_match_tolerance_ns)
        self.__anchor_capacity = int(params.anchor_capacity)
        self.__anchors: list[tuple[int, dict]] = []

    def push_obs(self, observation: DeviceObservationFrame) -> None:
        """Capture one observation frame as a temporal reference.

        Args:
            observation (DeviceObservationFrame): Frame stamped with the
                assembly instant; arm and gripper values are copied out of it.
        """
        stamp_ns = observation.get("stamp_ns")

        if stamp_ns is None:
            return
        reference = {"arm": {}, "grip": {}}

        for name, sample in observation.get("arm", {}).items():
            state = sample.arm_state
            if state is None:
                continue

            joints = np.array(state.arm_pos, dtype=np.float64).reshape(-1)
            pose = np.asarray(
                self._pose_values(pose=state.ee_base), dtype=np.float64)

            reference["arm"][name] = {"pos": joints, "ee": pose}

            grip = sample.grip_state
            if grip is not None:
                reference["grip"][name] = np.array(
                    grip.grip_pos, dtype=np.float64).reshape(-1)

        if not reference["arm"] and not reference["grip"]:
            return

        entry = (int(stamp_ns), reference)
        
        # maintain the buffer in chronological order
        if not self.__anchors or entry[0] >= self.__anchors[-1][0]:
            self.__anchors.append(entry)
        else:
            idx = bisect_left(self.__anchors, (entry[0],))
            self.__anchors.insert(idx, entry)

        # enforce capacity
        if len(self.__anchors) > self.__anchor_capacity:
            self.__anchors = self.__anchors[-self.__anchor_capacity:]

    def _match_reference_state(self, query_ns: int, ctrl_mode: str) -> dict | None:
        """Retrieve the reference state nearest to the query time.

        Args:
            query_ns (int): Chunk stamp to match, in nanoseconds.
            ctrl_mode (str): Arm control mode whose reference values are
                returned.

        Returns:
            dict | None: ``arm`` and ``grip`` reference values deep copied
            out of the nearest anchor, or ``None`` when no anchor lies within
            ``state_match_tolerance_ns``.
        """
        if not self.__anchors:
            self._logger.logw(
                f"[chunk.anchor/empty] dropped: no reference for {query_ns}")
            return None

        # 1. nearest neighbor search (O(log N))
        stamps = [a[0] for a in self.__anchors]
        idx = bisect_left(stamps, query_ns)

        if idx == 0:
            best_idx = 0
        elif idx == len(stamps):
            best_idx = -1
        else:
            # tie-break to the older sample
            best_idx = idx - 1 if (query_ns - stamps[idx-1] <= stamps[idx] - query_ns) else idx

        stamp_ns, state_data = self.__anchors[best_idx]

        # 2. temporal gating
        if abs(stamp_ns - query_ns) > self.__state_match_tolerance_ns:
            limit_ms = time_util.ns_to_ms(self.__state_match_tolerance_ns)
            self._logger.logw(
                f"[chunk.anchor/stale] no reference within {limit_ms:.1f}ms "
                f"of {query_ns}")
            return None

        # 3. protect and return (deep copy everything retrieved from history)
        return copy.deepcopy({
            "arm": {name: modes[ctrl_mode]
                    for name, modes in state_data["arm"].items()
                    if ctrl_mode in modes},
            "grip": state_data["grip"]
        })

    @abstractmethod
    def push_chunk(self, chunk: dict) -> bool:
        """Accept one chunk received from the model side.

        A chunk that cannot be used is dropped with a warning rather than
        raised, so the caller keeps pushing at the rate the model sends.

        Args:
            chunk (dict): Decoded chunk with ``stamp_ns``,
                ``chunk_step_interval_ms``, ``action_mode``, ``arm_ctrl_mode``
                and one step list per device under ``arm`` and ``grip``, each
                shaped ``steps x dof`` with ``dof`` 1 for a gripper, keyed by
                the name the model uses; the implementation turns those lists
                into arrays, the protocol helper does not.

        Returns:
            bool: ``True`` when the chunk was stored, ``False`` when it
            was dropped.
        """

    @abstractmethod
    def get_target(
        self,
        query_offset_ns: int | None = None,
    ) -> ControlIntent | None:
        """Return the target that applies at the target query instant.

        Args:
            query_offset_ns (int | None): Query time offset in nanoseconds;
                defaults to the action chunk step interval if None.

        Returns:
            ControlIntent | None: Commands keyed by ``arm`` and ``grip``,
            ``None`` when no stored chunk applies to the target instant.
        """

    def reset(self) -> None:
        """Drop every kept reference so a new task starts empty.

        A subclass stores its own state and calls this one first, so no
        reference of the finished task can be the anchor of the next one.
        """
        self.__anchors.clear()


    def _pose_values(self, pose: Pose) -> list[float]:
        """Flatten one pose into the seven values the wire carries.

        Args:
            pose (Pose): Position and orientation of the end effector.

        Returns:
            list[float]: Seven values as ``(x, y, z, qw, qx, qy, qz)``.
        """
        position = pose.position
        orientation = pose.orientation
        return [position.x, position.y, position.z,
                orientation.w, orientation.x, orientation.y, orientation.z]
