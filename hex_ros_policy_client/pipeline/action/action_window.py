################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: taigong26 thetaigon@qq.com
# Date  : 2026-11-18
################################################################

from __future__ import annotations

from bisect import bisect_left
from dataclasses import dataclass, field
from operator import attrgetter
from typing import Callable

import copy
import numpy as np

from ...struct.cmd_struct import (
    ARM_CTRL_MODES,
    ArmCommand,
    ControlIntent,
    GripCommand,
)
from ...utils import time_util, DEFAULT_DECAY, weight_recency
from .action_base import ActionBase, ActionParam
from .action_resolver import ACTION_RESOLVERS, as_received

# How many resolved points are kept by default; the oldest one leaves first.
DEFAULT_QUEUE_CAPACITY = 50

# How far the window reaches by default; the meaning of the two numbers is
# described on ``ActionWindowParam.window_steps``.
DEFAULT_WINDOW_STEPS = (1.0, 1.0)

# Class of the command of each group; the group names are also the fields of
# the ``ControlIntent`` the window assembles, so the two cannot drift apart.
_COMMANDS = {"arm": ArmCommand, "grip": GripCommand}

_GROUPS = tuple(_COMMANDS)


@dataclass(frozen=True)
class ActionWindowParam(ActionParam):
    """Parameters of the action window.

    Attributes:
        window_steps (tuple[float, float]): How far the window reaches around
            the query instant, as multiples of half a step, ``(past,
            future)``; neither one may be negative, and both ends are closed.
            The two reaches trade smoothness against sharpness: a bigger one
            blends more points and smooths the motion, a smaller one follows
            the newest point more sharply.
        queue_capacity (int): How many resolved points are kept; the oldest
            one leaves first.
        decay (float): Weight of the newer samples of one device; zero
            weights every sample the same.
    """

    window_steps: tuple[float, float] = DEFAULT_WINDOW_STEPS
    queue_capacity: int = DEFAULT_QUEUE_CAPACITY
    decay: float = DEFAULT_DECAY

    def __post_init__(self) -> None:
        """Reject a window or a limit that cannot describe a target.

        Raises:
            ValueError: If a reach is not finite or is negative, if the
                capacity is not positive, or if the decay is not finite.
        """
        super().__post_init__()
        past_steps, future_steps = self.window_steps
        if not (np.isfinite(past_steps) and np.isfinite(future_steps)):
            raise ValueError(
                f"window_steps must be finite, got {self.window_steps!r}")
        if past_steps < 0.0 or future_steps < 0.0:
            raise ValueError(
                "window_steps must not be negative, "
                f"got {self.window_steps!r}")
        if self.queue_capacity <= 0:
            raise ValueError(
                f"queue_capacity must be positive, "
                f"got {self.queue_capacity}")
        if not np.isfinite(self.decay):
            raise ValueError(f"decay must be finite, got {self.decay!r}")


@dataclass(frozen=True)
class _Setpoint:
    """One instantaneous control target within the setpoint buffer.

    Attributes:
        t_ns (int): Absolute time of the setpoint in nanoseconds.
        control (dict): Group name to the device name to the absolute values.
    """

    t_ns: int
    control: dict = field(default_factory=dict)


class ActionWindow(ActionBase):
    """Action pipeline that answers a time window with one weighted target.

    A chunk is resolved once, on arrival, and cut into one point per step.
    A query takes the points that fall inside a window around the current
    instant and blends them, so no time grid is kept and no step is
    interpolated here.
    """

    def __init__(self, params: ActionWindowParam) -> None:
        """Initialize the window state and the setpoint buffer.

        Args:
            params (ActionWindowParam): Parameters of the action window.
        """
        super().__init__(params=params)
        self.__params = params
        self.__setpoint_buffer: list[_Setpoint] = []
        self.__latched_step_ns = 0
        self.__last_query_ns = 0

    def push_chunk(self, chunk: dict) -> bool:
        """Ingest a new action chunk into the setpoint buffer.

        Args:
            chunk (dict): Decoded chunk from the middleware.

        Returns:
            bool: ``True`` when the chunk was stored, ``False`` when it was
            dropped.
        """
        try:
            points = self.__chunk_to_points(chunk=chunk)
            self.__enqueue_setpoints(points=points)
            return True
        except (ValueError, TypeError) as error:
            self._logger.logw(
                "[chunk.push/invalid] action chunk dropped: "
                f"{error}")
            return False

    def get_target(
        self,
        query_offset_ns: int | None = None,
    ) -> ControlIntent | None:
        """Return the target that applies at the target query instant.

        Args:
            query_offset_ns (int | None): Query time offset in nanoseconds;
                defaults to the action chunk step interval if None.

        Returns:
            ControlIntent | None: Commands keyed by ``arm`` and ``grip``;
            ``None`` when no stored point falls in the window.
        """
        now_ns = self._now_ns_fn()
        self.__warn_clock_backwards(now_ns=now_ns)
        self.__last_query_ns = now_ns
        offset_ns = (
            int(query_offset_ns)
            if query_offset_ns is not None
            else self.__latched_step_ns
        )
        target_time_ns = now_ns + offset_ns
        points = self.__points_in_window(now_ns=target_time_ns)
        if not points:
            self._logger.logd(
                "[chunk.target/queue_empty] no target this tick: no point "
                "falls in the window, holding the measured snapshot")
            return None
        
        samples = self.__gather_samples(points=points)
        blended = self.__blend_samples(samples=samples)
        target = self.__build_commands(
            blended=blended,
            stamp_ns=target_time_ns,
        )
        return target

    def __gather_samples(
            self,
            points: list[_Setpoint]) -> dict[str, dict[str, list[np.ndarray]]]:
        """Collect raw values into per-device sample lists with deep copies.

        Args:
            points (list[_Setpoint]): Setpoints inside the current window.

        Returns:
            dict[str, dict[str, list[np.ndarray]]]: Group name to device name
            to the values of every point, oldest point first.
        """
        grouped = {group: {} for group in _COMMANDS}
        for point in points:
            for group, group_ctrl in point.control.items():
                target_group = grouped[group]
                for device_name, value in group_ctrl.items():
                    # deep copy every sample from the setpoint buffer
                    target_group.setdefault(device_name, []).append(
                        copy.deepcopy(value))
        return grouped

    def __blend_samples(
            self,
            samples: dict[str, dict[str, list[np.ndarray]]],
    ) -> dict[str, dict[str, np.ndarray]]:
        """Weight-average the samples of each device.

        Args:
            samples (dict[str, dict[str, list[np.ndarray]]]): Group name to
                device name to its samples.

        Returns:
            dict[str, dict[str, np.ndarray]]: Group name to device name to
            the weighted average.
        """
        return {
            group: {
                name: weight_recency(device_samples, weight=self.__params.decay)
                for name, device_samples in per_device.items()
            }
            for group, per_device in samples.items()
        }

    def __build_commands(
        self,
        blended: dict[str, dict[str, np.ndarray]],
        stamp_ns: int | None = None,
    ) -> ControlIntent:
        """Convert blended values into specific control commands.

        Args:
            blended (dict[str, dict[str, np.ndarray]]): Group name to device
                name to the weighted average.
            stamp_ns (int | None): Target time of the intent in nanoseconds;
                ``None`` leaves the intent without a stamp.

        Returns:
            ControlIntent: Arm and gripper commands keyed by device name.
        """
        return ControlIntent(
            stamp_ns=stamp_ns,
            **{
                group: {
                    name: _COMMANDS[group](pos=value)
                    for name, value in per_group.items()
                }
                for group, per_group in blended.items()
            }
        )

    def reset(self) -> None:
        """Drop every stored setpoint, the latched step and the references."""
        super().reset()
        self.__setpoint_buffer = []
        self.__latched_step_ns = 0
        self.__last_query_ns = 0

    def __chunk_to_points(self, chunk: dict) -> list[_Setpoint]:
        """Check one chunk and turn it into absolute setpoints.

        Args:
            chunk (dict): Chunk as delivered by the middleware.

        Returns:
            list[_Setpoint]: One point per step, oldest first.

        Raises:
            ValueError: If a required key is missing, if a mode is unsupported,
                if no anchor is found, or if a value cannot be resolved.
        """
        # 1. extract metadata and basic check
        try:
            arm_mode = chunk["arm_ctrl_mode"]
            action_mode = chunk["action_mode"]
            stamp_ns = int(chunk["stamp_ns"])
            declared_ms = chunk["chunk_step_interval_ms"]
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"invalid or missing chunk metadata: {error}")

        # 2. validate modes and get resolver
        resolver = ACTION_RESOLVERS.get((arm_mode, action_mode))
        if resolver is None:
            raise ValueError(
                f"unsupported mode pair: arm={arm_mode}, action={action_mode}")

        if arm_mode != ARM_CTRL_MODES[0]:
            raise ValueError(
                f"arm_ctrl_mode={arm_mode!r} is not dispatched at this stage")

        # 3. latch step and find anchor
        step_ns = self.__latch_step(declared_ms=declared_ms)
        if step_ns is None:
            raise ValueError(f"invalid chunk_step_interval_ms: {declared_ms!r}")

        anchor = None
        if resolver is not as_received:
            anchor = self._match_reference_state(
                query_ns=stamp_ns, ctrl_mode=arm_mode)
            if anchor is None:
                raise ValueError(
                    f"no observation anchor found for stamp {stamp_ns}")

        # 4. resolve and segment
        matrices = self.__resolve_matrices(
            chunk=chunk,
            anchor=anchor,
            resolver=resolver,
        )

        return self.__matrices_to_points(
            stamp_ns=stamp_ns,
            step_ns=step_ns,
            matrices=matrices)

    def __resolve_matrices(
            self,
            chunk: dict,
            anchor: dict | None,
            resolver: Callable[..., np.ndarray],
    ) -> dict[str, dict[str, np.ndarray]]:
        """Turn the received values of one chunk into absolute matrices.

        Args:
            chunk (dict): Chunk as delivered by the middleware; ``arm`` and
                ``grip`` hold one step list per device.
            anchor (dict | None): Absolute values the increments start from,
                keyed by group and device name; ``None`` for absolute chunks.
            resolver (Callable[..., np.ndarray]): Conversion chosen by the
                modes of the chunk.

        Returns:
            dict[str, dict[str, np.ndarray]]: Group name to device name to
            its matrix of shape ``(steps, width)``.

        Raises:
            ValueError: If a group is missing, not a mapping or empty, if a
                device has no reference of the right width, if a matrix is
                empty or not two dimensional, or if a value is not finite.
        """
        matrices: dict[str, dict[str, np.ndarray]] = {}
        for group in _GROUPS:
            if group not in chunk:
                raise ValueError(f"missing group {group!r}")
            devices = chunk[group]
            if not isinstance(devices, dict):
                raise ValueError(f"{group} is not a mapping")
            matrices[group] = {}

            for name, rows in devices.items():
                matrix = np.array(rows, dtype=np.float64)
                if matrix.ndim != 2 or matrix.shape[0] == 0:
                    raise ValueError(f"{group}.{name} has an invalid shape")
                reference = None
                if anchor is not None:
                    reference = anchor.get(group, {}).get(name)
                    if reference is None:
                        raise ValueError(
                            f"{group}.{name} has no reference in the anchor")
                    if np.shape(reference) != (matrix.shape[1],):
                        raise ValueError(
                            f"{group}.{name} is {matrix.shape[1]} wide but "
                            f"its reference is {np.shape(reference)}")
                resolved = resolver(received=matrix, anchor=reference)
                if not np.isfinite(resolved).all():
                    raise ValueError(
                        f"{group}.{name} has a value that is not finite")
                matrices[group][name] = resolved
            if not matrices[group]:
                raise ValueError(f"{group} is empty")
        return matrices

    def __matrices_to_points(
            self,
            stamp_ns: int,
            step_ns: int,
            matrices: dict[str, dict[str, np.ndarray]],
    ) -> list[_Setpoint]:
        """Cut the resolved matrices into one setpoint per step.

        Args:
            stamp_ns (int): Chunk stamp of the first point, in nanoseconds.
            step_ns (int): Time between two points, in nanoseconds.
            matrices (dict[str, dict[str, np.ndarray]]): Group name to device
                name to absolute matrices of shape ``(steps, width)``.

        Returns:
            list[_Setpoint]: Setpoints in step order, one per row up to the
            longest matrix.
        """
        active_devices = [
            (group, name, matrix)
            for group in _GROUPS
            for name, matrix in matrices[group].items()
        ]

        rows = max(matrix.shape[0] for _, _, matrix in active_devices)

        points = []
        for i in range(rows):
            control = {group: {} for group in _GROUPS}
            for group, name, matrix in active_devices:
                if matrix.shape[0] > i:
                    control[group][name] = matrix[i]

            points.append(_Setpoint(t_ns=stamp_ns + i * step_ns, control=control))
        return points

    def __latch_step(self, declared_ms: int | None) -> int | None:
        """Latch the step of the first chunk and return the one to use.

        Args:
            declared_ms (int | None): Step interval declared by the chunk, in
                milliseconds.

        Returns:
            int | None: Latched step in nanoseconds, or ``None`` when the
            interval is not positive.
        """
        if not declared_ms or int(declared_ms) <= 0:
            self._logger.logw(
                f"[chunk.push/step_missing] dropped: invalid ms={declared_ms!r}")
            return None

        declared_ns = int(declared_ms) * time_util.NS_PER_MS

        if not self.__latched_step_ns:
            self.__latched_step_ns = declared_ns
            return declared_ns

        if declared_ns != self.__latched_step_ns:
            self._logger.logw(
                "[chunk.push/step_mismatch] subsequent action chunk "
                "declared a different step interval: episode locked "
                f"{self.__latched_step_ns}ns from the first chunk, got "
                f"{declared_ns}ns; ignored the new chunk's "
                "chunk_step_interval_ms and kept "
                f"{self.__latched_step_ns}ns")

        return self.__latched_step_ns

    def __enqueue_setpoints(self, points: list[_Setpoint]) -> None:
        """Store the setpoints of one chunk in time order.

        Args:
            points (list[_Setpoint]): Setpoints resolved from one chunk.
        """
        if not points:
            return

        self.__setpoint_buffer.extend(points)
        self.__setpoint_buffer.sort(key=attrgetter("t_ns"))

        limit = self.__params.queue_capacity
        if len(self.__setpoint_buffer) > limit:
            self.__setpoint_buffer = self.__setpoint_buffer[-limit:]

    def __points_in_window(self, now_ns: int) -> list[_Setpoint]:
        """Return the stored setpoints inside the window of this instant.

        Args:
            now_ns (int): Query instant in nanoseconds.

        Returns:
            list[_Setpoint]: Stored setpoints inside the closed window,
            oldest first; empty when none falls inside it.
        """
        start_ns, end_ns = self.__window_edges(now_ns=now_ns)
        stamps = [point.t_ns for point in self.__setpoint_buffer]
        first = bisect_left(stamps, start_ns)
        last = bisect_left(stamps, end_ns, lo=first)
        if last < len(self.__setpoint_buffer) and self.__setpoint_buffer[last].t_ns == end_ns:
            last += 1
        return self.__setpoint_buffer[first:last]

    def __window_edges(self, now_ns: int) -> tuple[int, int]:
        """Return the two instants that bound the window.

        Args:
            now_ns (int): Query time in nanoseconds.

        Returns:
            tuple[int, int]: First and last instant in nanoseconds; both are
            included.
        """
        past_steps, future_steps = self.__params.window_steps
        return (now_ns - int(round(past_steps * (self.__latched_step_ns >> 1))),
                now_ns + int(round(future_steps * (self.__latched_step_ns >> 1))) )

    def __warn_clock_backwards(self, now_ns: int) -> None:
        """Warn when the clock went backwards, keeping the stored points.

        A rollback is the node's business; here it is only reported.

        Args:
            now_ns (int): Time of this tick in nanoseconds.
        """
        if self.__last_query_ns and now_ns < self.__last_query_ns:
            self._logger.logw(
                "[chunk.queue/clock_backwards] clock went backwards: "
                f"now_ns={now_ns} is earlier than the last query "
                f"{self.__last_query_ns}, the stored points are kept")
