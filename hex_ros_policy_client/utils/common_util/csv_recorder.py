################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: taigong26 thetaigon@qq.com
# Date  : 2026-11-18
################################################################
"""CSV recorder aligned with hex_policy_bridge.

Directory:
``<recorder_dir>/<timestamp>/<episode_number>/<arm>/``, one file per kind.

``CsvRecorder`` is the facade the node holds: it packs a row into a shared
ring and returns, so the control loop never formats a float, touches a file
or waits for a disk. ``_CsvWorker`` runs in a spawned process, drains the
ring at a fixed rate and keeps the files open.

A row that arrives while the ring is full is dropped and counted, because
stalling the control loop to keep a log line is the worse trade. The count
travels with the row counts of the episode.
"""

from __future__ import annotations

import atexit
import multiprocessing
import struct
import time
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..math_util import time_util
from .csv_worker import (
    run_csv_worker,
    _INTS_PER_SLOT,
    _INT_FIELDS,
    _KIND_AT,
    _MAX_GROUPS,
    _MAX_VALUES,
    _MODE_BYTES,
    _NAME_BYTES,
    _REPLY_TIMEOUT_S,
    _SLOTS,
    _TEXT_PER_SLOT,
)

from ...struct.cmd_struct import ControlIntent
from ...struct.device_struct import ArmObservation, DeviceObservationFrame


class CsvRecorder:
    """Pack rows into a ring that a spawned worker drains."""

    def __init__(
        self,
        directory: str,
        now_ms: Callable[[], int] | None = None,
        logger: Any | None = None,
    ) -> None:
        """Store the root directory and start the worker.

        Args:
            directory (str): Root directory of recordings.
            now_ms (Callable | None): Wall clock in milliseconds, used for
                the first column of every row.
            logger (Any | None): Logger for failures.
        """
        self.__now_ms = (
            (lambda: int(time.time() * 1000)) if now_ms is None else now_ms)
        self.__logger = logger
        self.__root_path = Path(directory)
        self.__directory = self.__create_timestamp_directory(
            base=self.__root_path)
        self.__episode_number = 0
        self.__episode_open = False
        self.__dropped = 0
        self.__chunk_index = 0
        self.__closed = False
        self.__start()
        atexit.register(self.close)

    @property
    def directory(self) -> Path:
        """Return the timestamp directory of this node start.

        Returns:
            Path: Root directory of this node start.
        """
        return self.__directory

    @property
    def episode_directory(self) -> Path | None:
        """Return the current episode directory, or None before an episode.

        Returns:
            Path | None: Directory of the current episode, or ``None`` before
            the first episode was opened.
        """
        if not self.__episode_number:
            return None
        return self.__directory / f"{self.__episode_number:04d}"

    def begin_episode(self) -> None:
        """Ask the worker to open the next numbered episode directory."""
        if self.__episode_open:
            return
        self.__episode_number += 1
        self.__episode_open = True
        self.__push(kind="begin", index=self.__episode_number, blocking=True)

    def end_episode(self) -> dict[str, dict[str, int]]:
        """Close the episode files and return the row count of each.

        Returns:
            dict[str, dict[str, int]]: ``{arm: {kind: rows}}`` of this
            episode, empty when nothing was written. The key ``dropped``
            carries the rows lost because the ring was full.
        """
        if not self.__episode_open:
            return {}
        self.__push(kind="end", blocking=True)
        self.__episode_open = False
        reply = self.__wait_reply()
        if reply is None:
            return {}
        counts = dict(reply.get("counts") or {})
        dropped = int(reply.get("dropped") or 0) + self.__dropped
        self.__dropped = 0
        if dropped:
            counts["dropped"] = {"rows": dropped}
            self.__warn(f"csv recorder dropped {dropped} rows")
        return counts

    def write_arm_state(
        self,
        name: str,
        observation: ArmObservation,
    ) -> None:
        """Pack one live arm sample.

        Args:
            name (str): Arm name, used as the folder of its files.
            observation (ArmObservation): Latest device sample.
        """
        if not self.__episode_open or observation.arm_state is None:
            return
        arm = observation.arm_state
        grip = observation.grip_state
        self.__push(
            kind="arm_state",
            name=name,
            groups=[
                arm.arm_pos, arm.arm_vel, arm.arm_eff,
                self._flatten_pose(pose=arm.ee_base),
                None if grip is None else grip.grip_pos,
                None if grip is None else grip.grip_vel,
                None if grip is None else grip.grip_eff,
            ],
            stamp_ns=int(observation.stamp_ns or 0),
        )

    def write_action(self, chunk: dict) -> None:
        """Pack every waypoint of one decoded policy chunk.

        Every name found in the chunk is recorded, including a name the
        device table does not declare.

        Args:
            chunk (dict): Decoded action chunk from the middleware.
        """
        if not self.__episode_open:
            return
        stamp_ns = int(chunk.get("stamp_ns") or 0)
        step_ms = int(chunk.get("chunk_step_interval_ms") or 0)
        mode = str(chunk.get("action_mode") or "")
        chunk_index = self.__chunk_index
        self.__chunk_index += 1
        arms = chunk.get("arm") or {}
        grips = chunk.get("grip") or {}
        for name in list(arms) + [key for key in grips if key not in arms]:
            arm_rows = np.asarray(arms.get(name, []), dtype=float)
            grip_rows = np.asarray(grips.get(name, []), dtype=float)
            if arm_rows.ndim != 2 or arm_rows.shape[0] == 0:
                continue
            for index in range(arm_rows.shape[0]):
                grip_row = (
                    grip_rows[index]
                    if grip_rows.ndim == 2 and index < grip_rows.shape[0]
                    else None)
                self.__push(
                    kind="action", 
                    name=name,
                    groups=[arm_rows[index], grip_row],
                    stamp_ns=stamp_ns, 
                    index=index, 
                    step_ms=step_ms,
                    mode=mode, 
                    flag=chunk_index)

    def write_weighted(self, stamp_ns: int, target: ControlIntent) -> None:
        """Pack the blended target of one control tick.

        Args:
            stamp_ns (int): Query instant of this target, in nanoseconds.
            target (ControlIntent): Blended arm and gripper commands.
        """
        if not self.__episode_open:
            return
        arms = target.arm
        grips = target.grip
        for name in list(arms) + [key for key in grips if key not in arms]:
            arm = arms.get(name)
            grip = grips.get(name)
            self.__push(
                kind="weighted", name=name,
                groups=[None if arm is None else arm.pos,
                        None if grip is None else grip.pos],
                stamp_ns=int(stamp_ns))

    def write_obs(
        self,
        frame: DeviceObservationFrame,
        inference_enabled: bool,
    ) -> None:
        """Pack the arm observations of one frame, without images.

        Args:
            frame (DeviceObservationFrame): Assembled observation.
            inference_enabled (bool): Whether the node is RUNNING.
        """
        if not self.__episode_open:
            return
        stamp_ns = int(frame.get("stamp_ns") or 0)
        for name, observation in (frame.get("arm") or {}).items():
            if observation is None:
                continue
            arm = observation.arm_state
            grip = observation.grip_state
            self.__push(
                kind="obs", name=name,
                groups=[
                    None if arm is None else arm.arm_pos,
                    None if arm is None else arm.arm_vel,
                    None if arm is None else arm.arm_eff,
                    None if arm is None else self._flatten_pose(pose=arm.ee_base),
                    None if grip is None else grip.grip_pos,
                    None if grip is None else grip.grip_vel,
                    None if grip is None else grip.grip_eff,
                ],
                stamp_ns=stamp_ns,
                flag=int(bool(inference_enabled)),
            )

    def close(self) -> None:
        """Stop the worker and release the ring; idempotent."""
        if self.__closed:
            return
        self.__closed = True
        try:
            if self.__episode_open:
                self.__push(kind="end", blocking=True)
                self.__wait_reply()
                self.__episode_open = False
            self.__push(kind="stop", blocking=True)
        except (BrokenPipeError, OSError, ValueError):
            pass
        try:
            self.__process.join(timeout=2.0)
            if self.__process.is_alive():
                self.__process.terminate()
                self.__process.join(timeout=1.0)
            if self.__process.is_alive():
                self.__process.kill()
                self.__process.join(timeout=1.0)
            self.__process.close()
        except (AssertionError, ValueError):
            pass
        reply = getattr(self, "__reply", None)
        if reply is not None:
            reply.close()
        for name in ("__ints", "__floats", "__text"):
            buffer = getattr(self, name, None)
            if buffer is not None:
                try:
                    buffer.close()
                    buffer.unlink()
                except (FileNotFoundError, BufferError):
                    pass

    def __start(self) -> None:
        """Create the ring, the reply pipe and the worker process."""
        context = multiprocessing.get_context("spawn")
        self.__ints = context.RawArray("b", _SLOTS * _INTS_PER_SLOT * 8)
        self.__floats = context.RawArray("b", _SLOTS * _MAX_VALUES * 8)
        self.__text = context.RawArray("b", _SLOTS * _TEXT_PER_SLOT)
        self.__head = context.RawValue("q", 0)
        self.__tail = context.RawValue("q", 0)
        self.__reply, child_reply = context.Pipe(duplex=True)
        self.__ints_view = np.frombuffer(
            self.__ints, dtype=np.int64).reshape(_SLOTS, _INTS_PER_SLOT)
        self.__floats_view = np.frombuffer(
            self.__floats, dtype=np.float64).reshape(_SLOTS, _MAX_VALUES)
        self.__text_view = np.frombuffer(
            self.__text, dtype=np.uint8).reshape(_SLOTS, _TEXT_PER_SLOT)
        self.__int_bytes = bytearray(_INTS_PER_SLOT * 8)
        self.__int_row = np.frombuffer(self.__int_bytes, dtype=np.int64)
        self.__float_bytes = bytearray(_MAX_VALUES * 8)
        self.__float_row = np.frombuffer(
            self.__float_bytes, dtype=np.float64)
        self.__int_format = f"<{len(_INT_FIELDS)}q"
        self.__width_format = f"<{_MAX_GROUPS}q"
        self.__width_offset = len(_INT_FIELDS) * 8
        self.__text_cache: dict[tuple[str, str], np.ndarray] = {}
        self.__process = context.Process(
            target=run_csv_worker,
            args=(
                self.__ints, 
                self.__floats, 
                self.__text,
                self.__head, 
                self.__tail, 
                child_reply,
                str(self.__directory),
            ),
            daemon=True,
        )
        self.__process.start()
        child_reply.close()

    def __push(
        self,
        kind: str,
        name: str = "",
        groups: list | None = None,
        stamp_ns: int = 0,
        index: int = 0,
        step_ms: int = 0,
        flag: int = 0,
        mode: str = "",
        blocking: bool = False,
    ) -> None:
        """Write one slot of the ring, dropping it when the ring is full.

        The row is packed into a reused byte buffer with one call per block,
        so a row costs two ``pack_into`` and one array assignment instead of
        one numpy call per column.

        Args:
            kind (str): Key of ``_KIND_AT``.
            name (str): Arm name, also the folder of its files.
            groups (list | None): Vectors of the row, in column order; a
                missing vector is None and contributes no column.
            stamp_ns (int): Stamp of the row, in nanoseconds.
            index (int): Waypoint index, or the task number of a begin.
            step_ms (int): Waypoint interval of a chunk.
            flag (int): Small integer the kind gives a meaning to.
            mode (str): Control mode of a chunk.
            blocking (bool): Wait for room instead of dropping the row.
        """
        if self.__closed:
            return
        while True:
            head = self.__head.value
            if head - self.__tail.value < _SLOTS:
                break
            if not blocking:
                self.__dropped += 1
                return
            time.sleep(0.0005)

        widths = [0] * _MAX_GROUPS
        count = 0
        vectors = []
        for step, group in enumerate(groups or []):
            if group is None:
                continue
            vector = (
                group if isinstance(group, np.ndarray)
                else np.asarray(group, dtype=np.float64))
            if vector.dtype != np.float64:
                vector = vector.astype(np.float64, copy=False)
            vector = vector.reshape(-1)
            vectors.append((count, vector))
            widths[step] = vector.size
            count += vector.size
        if count == 0 and kind not in ("begin", "end", "stop"):
            return

        slot = head % _SLOTS
        for offset, vector in vectors:
            self.__float_row[offset:offset + vector.size] = vector
        self.__floats_view[slot, :] = self.__float_row

        text = self.__text_cache.get((name, mode))
        if text is None:
            block = bytearray(_TEXT_PER_SLOT)
            encoded = name.encode("utf-8")[:_NAME_BYTES - 1]
            block[:len(encoded)] = encoded
            encoded_mode = mode.encode("utf-8")[:_MODE_BYTES - 1]
            block[_NAME_BYTES:_NAME_BYTES + len(encoded_mode)] = encoded_mode
            text = np.frombuffer(bytes(block), dtype=np.uint8)
            self.__text_cache[(name, mode)] = text
        self.__text_view[slot, :] = text

        struct.pack_into(
            self.__int_format, self.__int_bytes, 0,
            _KIND_AT[kind], count, len(groups or []), index, step_ms, flag,
            len(mode.encode("utf-8")[:_MODE_BYTES - 1]), self.__now_ms(),
            stamp_ns)
        struct.pack_into(
            self.__width_format, self.__int_bytes, self.__width_offset,
            *widths)
        self.__ints_view[slot, :] = self.__int_row
        self.__head.value = head + 1

    def __wait_reply(self) -> dict | None:
        """Wait for the worker to report the counts of the closed episode.

        Returns:
            dict | None: Reply of the worker, or None when it stayed silent.
        """
        try:
            if not self.__reply.poll(_REPLY_TIMEOUT_S):
                self.__warn("csv recorder gave no reply, counts lost")
                return None
            return self.__reply.recv()
        except (EOFError, OSError) as error:
            self.__warn(f"csv recorder reply failed: {error}")
            return None

    @staticmethod
    def __create_timestamp_directory(base: Path) -> Path:
        """Create and return a unique timestamp directory under the root.

        Args:
            base (Path): Root directory of recordings.

        Returns:
            Path: Newly created timestamp directory.
        """
        stamp = time.strftime("%Y%m%d_%H%M%S")
        suffix = 1
        candidate = base / stamp
        while True:
            try:
                candidate.mkdir(parents=True, exist_ok=False)
                return candidate
            except FileExistsError:
                suffix += 1
                candidate = base / f"{stamp}_{suffix}"

    def __warn(self, message: str) -> None:
        """Log one line when a logger was given.

        Args:
            message (str): Line to log.
        """
        if self.__logger is not None:
            self.__logger.logw(message)

    def _flatten_pose(self, pose: Any) -> list[float] | None:
        """Read one pose as the numbers of the wire order.

        Args:
            pose (Any): Position and orientation of the end effector.

        Returns:
            list[float] | None: ``(x, y, z, qw, qx, qy, qz)``, or None.
        """
        if pose is None:
            return None
        position = pose.position
        orientation = pose.orientation
        return [
            float(position.x), float(position.y), float(position.z),
            float(orientation.w), float(orientation.x),
            float(orientation.y), float(orientation.z),
        ]
