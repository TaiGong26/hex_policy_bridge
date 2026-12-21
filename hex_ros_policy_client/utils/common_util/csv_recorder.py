################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-11-18
################################################################
"""CSV recorder aligned with hex_policy_bridge.

Directory:
``<recorder_dir>/<timestamp>/<segment>/<arm>/``, one file per kind.

``CsvRecorder`` is the facade the node holds: it packs a row into a shared
ring and returns, so the control loop never formats a float, touches a file
or waits for a disk. ``_CsvWorker`` runs in a spawned process, drains the
ring at a fixed rate and keeps the files open.

A row that arrives while the ring is full is dropped and counted, because
stalling the control loop to keep a log line is the worse trade. The count
travels with the row counts of the segment.
"""

from __future__ import annotations

import atexit
import csv
import multiprocessing
import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from hex_util_runtime import HexRate
from ..math_util import time_util

from ...struct.cmd_struct import ControlIntent
from ...struct.device_struct import ArmObservation, DeviceObservationFrame


_NS_PER_MS = time_util.NS_PER_SEC // 1000

# Every row kind, in one place: the ring stores the index of this tuple, so
# adding a kind needs one entry here and one in _LAYOUT.
_ROW_KINDS = ("arm_state", "action", "weighted", "obs", "begin", "end", "stop")
_LAYOUT: dict[str, "_FileSpec"] = {}

# Scalars of one ring slot, in order. The group widths follow them, so the
# offset of every field is derived from this tuple instead of being spelled
# out as a constant.
_INT_FIELDS = (
    "kind", "values", "groups", "index", "step_ms", "flag",
    "mode_len", "wall_ms", "stamp_ns",
)
_INT_AT = {name: index for index, name in enumerate(_INT_FIELDS)}

_SLOTS = 2048
_LOOP_HZ = 50.0
_NAME_BYTES = 16
_MODE_BYTES = 16
_REPLY_TIMEOUT_S = 5.0
# The widest vector set of one row: seven vectors of eight joints each.
_MAX_VALUES = 64
_MAX_GROUPS = 7
_INTS_PER_SLOT = len(_INT_FIELDS) + _MAX_GROUPS
_TEXT_PER_SLOT = _NAME_BYTES + _MODE_BYTES


@dataclass(frozen=True)
class _FileSpec:
    """How one file kind names and flushes its columns.

    Attributes:
        static (tuple[str, ...]): Columns that come before the vectors.
        prefixes (tuple[str, ...]): Prefix of each vector, in data order.
        flush_rows (int): Row interval of the flush.
    """

    static: tuple[str, ...]
    prefixes: tuple[str, ...]
    flush_rows: int = 1


_LAYOUT.update({
    "arm_state": _FileSpec(
        static=("wall_ms", "stamp_secs", "stamp_nsecs"),
        prefixes=("arm_pos", "arm_vel", "arm_eff", "ee_base",
                  "grip_pos", "grip_vel", "grip_eff"),
        flush_rows=100,
    ),
    "obs": _FileSpec(
        static=("wall_ms", "header_secs", "header_nsecs",
                "inference_enabled"),
        prefixes=("arm_pos", "arm_vel", "arm_eff", "ee_base",
                  "grip_pos", "grip_vel", "grip_eff"),
    ),
    "action": _FileSpec(
        static=("wall_ms", "target_ms", "header_secs", "header_nsecs",
                "delta_time_ms", "action_mode", "chunk_index", "index"),
        prefixes=("action_raw", "action_grip"),
    ),
    "weighted": _FileSpec(
        static=("wall_ms", "slot_ms"),
        prefixes=("action_raw", "action_grip"),
    ),
})

_KIND_AT = {name: index for index, name in enumerate(_ROW_KINDS)}


class _CsvFiles:
    """The open files of one task, created when a row first reaches them."""

    def __init__(self, root: str, segment: int) -> None:
        """Store the task directory.

        Args:
            root (str): Timestamp directory of this node start.
            segment (int): Task number, written as the folder name.
        """
        self.__directory = Path(root) / f"{segment:04d}"
        self.__handles: dict[str, dict[str, dict]] = {}

    def write(self, name: str, kind: str, row: dict) -> None:
        """Write one row, opening the file and its header on first use.

        Args:
            name (str): Arm name, also the folder of its files.
            kind (str): File kind, one of the keys of ``_LAYOUT``.
            row (dict): Cells of the row, the vectors already formatted.
        """
        entry = self.__open(name=name, kind=kind)
        cells = self.__cells(kind=kind, row=row)
        if entry["rows"] == 0:
            entry["writer"].writerow(cells[0])
            entry["width"] = len(cells[0])
        width = entry["width"]
        body = cells[1]
        if len(body) < width:
            body = body + [""] * (width - len(body))
        elif len(body) > width:
            body = body[:width]
        entry["writer"].writerow(body)
        entry["rows"] += 1
        if entry["rows"] % entry["flush_rows"] == 0:
            entry["file"].flush()

    def counts(self) -> dict[str, dict[str, int]]:
        """Return the rows written so far.

        Returns:
            dict[str, dict[str, int]]: ``{arm: {kind: rows}}``.
        """
        return {
            name: {kind: entry["rows"] for kind, entry in files.items()}
            for name, files in self.__handles.items()
        }

    def close(self) -> None:
        """Flush and close every open file."""
        for files in self.__handles.values():
            for entry in files.values():
                try:
                    entry["file"].flush()
                    entry["file"].close()
                except OSError:
                    pass
        self.__handles = {}

    def __open(self, name: str, kind: str) -> dict:
        """Return the file of one name and kind, creating it on first use.

        Args:
            name (str): Arm name, also the folder of its files.
            kind (str): File kind.

        Returns:
            dict: Entry holding the handle, the writer and the row counter.
        """
        files = self.__handles.setdefault(name, {})
        entry = files.get(kind)
        if entry is None:
            folder = self.__directory / name
            folder.mkdir(parents=True, exist_ok=True)
            handle = (folder / f"{kind}.csv").open(
                "w", newline="", encoding="utf-8")
            entry = {
                "file": handle,
                "writer": csv.writer(handle),
                "rows": 0,
                "width": 0,
                "flush_rows": _LAYOUT[kind].flush_rows,
            }
            files[kind] = entry
        return entry

    @staticmethod
    def __cells(kind: str, row: dict) -> tuple[list, list]:
        """Return the header and the body of one row.

        Args:
            kind (str): File kind.
            row (dict): Values of the row, as the worker read them.

        Returns:
            tuple[list, list]: Column names and cells, static part first.
        """
        spec = _LAYOUT[kind]
        header = list(spec.static)
        widths = row["widths"]
        for step, width in enumerate(widths):
            prefix = spec.prefixes[min(step, len(spec.prefixes) - 1)]
            header.extend([f"{prefix}_{i}" for i in range(width)])
        stamp_ns = row["stamp_ns"]
        wall_ms = row["wall_ms"]
        if kind == "arm_state":
            body = [str(wall_ms), str(stamp_ns // time_util.NS_PER_SEC),
                    str(stamp_ns % time_util.NS_PER_SEC)]
        elif kind == "obs":
            body = [str(wall_ms), str(stamp_ns // time_util.NS_PER_SEC),
                    str(stamp_ns % time_util.NS_PER_SEC), str(row["flag"])]
        elif kind == "action":
            target_ns = (stamp_ns + row["index"] * row["step_ms"] * _NS_PER_MS)
            body = [str(wall_ms), f"{target_ns / _NS_PER_MS:.3f}",
                    str(stamp_ns // time_util.NS_PER_SEC), str(stamp_ns % time_util.NS_PER_SEC),
                    str(row["step_ms"]), row["mode"], str(row["flag"]),
                    str(row["index"])]
        else:
            body = [str(wall_ms), f"{stamp_ns / _NS_PER_MS:.3f}"]
        body.extend(row["cells"])
        return header, body


class _CsvWorker:
    """Drain the ring and write the files, inside the spawned process."""

    def __init__(
        self,
        ints: Any,
        floats: Any,
        text: Any,
        head: Any,
        tail: Any,
        reply: Any,
        root: str,
    ) -> None:
        """Store the ring and the channels.

        The arrays are handed over raw, so this object stays picklable; the
        typed views over them are built inside ``run``.

        Args:
            ints (Any): Raw array of the int ring.
            floats (Any): Raw array of the float ring.
            text (Any): Raw array of the text ring.
            head (Any): Counter written by the facade.
            tail (Any): Counter written by this worker.
            reply (Any): Pipe end used to answer an end entry.
            root (str): Timestamp directory of this node start.
        """
        self.__ints_raw = ints
        self.__floats_raw = floats
        self.__text_raw = text
        self.__head = head
        self.__tail = tail
        self.__reply = reply
        self.__root = root

    def run(self) -> None:
        """Drain the ring at the loop rate until a stop entry arrives."""
        ints = np.frombuffer(self.__ints_raw, dtype=np.int64)
        floats = np.frombuffer(self.__floats_raw, dtype=np.float64)
        text = np.frombuffer(self.__text_raw, dtype=np.uint8)
        files: _CsvFiles | None = None
        tail = 0
        rate = HexRate(_LOOP_HZ)

        while True:
            while tail != self.__head.value:
                slot = tail % _SLOTS
                base = slot * _INTS_PER_SLOT
                kind = _ROW_KINDS[ints[base + _INT_AT["kind"]]]

                if kind == "stop":
                    if files is not None:
                        files.close()
                    self.__reply.send({"counts": {}, "dropped": 0})
                    return
                if kind == "begin":
                    if files is not None:
                        files.close()
                    segment = ints[base + _INT_AT["index"]]
                    files = _CsvFiles(self.__root, segment)
                    tail += 1
                    self.__tail.value = tail
                    continue
                if kind == "end":
                    counts: dict[str, dict[str, int]] = {}
                    if files is not None:
                        counts = files.counts()
                        files.close()
                        files = None
                    self.__reply.send({"counts": counts, "dropped": 0})
                    tail += 1
                    self.__tail.value = tail
                    continue

                count = ints[base + _INT_AT["values"]]
                if files is not None and count > 0:
                    base_text = slot * _TEXT_PER_SLOT
                    name = text[base_text:base_text + _NAME_BYTES].tobytes()
                    name = name.split(b"\0", 1)[0].decode("utf-8", "replace")
                    off = base_text + _NAME_BYTES
                    mode = text[off:off + _MODE_BYTES].tobytes()
                    mode = mode.split(b"\0", 1)[0].decode("utf-8", "replace")
                    groups = ints[base + _INT_AT["groups"]]
                    self.__write(
                        files=files, kind=kind, name=name, slot=slot,
                        base=base, groups=groups, count=count, mode=mode,
                        ints=ints, floats=floats)
                tail += 1
                self.__tail.value = tail
            rate.sleep()

    @staticmethod
    def __write(
        files: _CsvFiles,
        kind: str,
        name: str,
        slot: int,
        base: int,
        groups: int,
        count: int,
        mode: str,
        ints: Any,
        floats: Any,
    ) -> None:
        """Hand one slot of the ring to the file set.

        Args:
            files (_CsvFiles): Files of the current task.
            kind (str): File kind.
            name (str): Arm name.
            slot (int): Slot the row occupies.
            base (int): First int field of the slot.
            groups (int): Vector count of the row.
            count (int): Number of numbers in the row.
            mode (str): Control mode of a chunk.
            ints (Any): Typed view of the int ring.
            floats (Any): Typed view of the float ring.
        """
        float_base = slot * _MAX_VALUES
        files.write(name=name, kind=kind, row={
            "widths": [
                ints[base + len(_INT_FIELDS) + step]
                for step in range(groups)
            ],
            "cells": [
                repr(float(floats[float_base + step]))
                for step in range(count)
            ],
            "wall_ms": int(ints[base + _INT_AT["wall_ms"]]),
            "stamp_ns": int(ints[base + _INT_AT["stamp_ns"]]),
            "step_ms": int(ints[base + _INT_AT["step_ms"]]),
            "flag": int(ints[base + _INT_AT["flag"]]),
            "index": int(ints[base + _INT_AT["index"]]),
            "mode": mode,
        })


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
        self.__root = Path(directory)
        self.__directory = self.__pick(base=self.__root)
        self.__directory.mkdir(parents=True, exist_ok=True)
        self.__segment = 0
        self.__segment_open = False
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
    def segment(self) -> int:
        """Return how many RUNNING segments have been opened.

        Returns:
            int: Number of opened task segments.
        """
        return self.__segment

    @property
    def segment_directory(self) -> Path | None:
        """Return the current task directory, or None before a segment.

        Returns:
            Path | None: Directory of the current task segment, or ``None``
            before the first segment was opened.
        """
        if not self.__segment:
            return None
        return self.__directory / f"{self.__segment:04d}"

    def begin_segment(self) -> None:
        """Ask the worker to open the next numbered task directory."""
        if self.__segment_open:
            return
        self.__segment += 1
        self.__segment_open = True
        self.__push(kind="begin", index=self.__segment, blocking=True)

    def end_segment(self) -> dict[str, dict[str, int]]:
        """Close the task files and return the row count of each.

        Returns:
            dict[str, dict[str, int]]: ``{arm: {kind: rows}}`` of this task,
            empty when nothing was written. The key ``dropped`` carries the
            rows lost because the ring was full.
        """
        if not self.__segment_open:
            return {}
        self.__push(kind="end", blocking=True)
        self.__segment_open = False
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
        if not self.__segment_open or observation.arm_state is None:
            return
        arm = observation.arm_state
        grip = observation.grip_state
        self.__push(
            kind="arm_state",
            name=name,
            groups=[
                arm.arm_pos, arm.arm_vel, arm.arm_eff,
                _flatten_pose(pose=arm.ee_base),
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
        if not self.__segment_open:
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
                    kind="action", name=name,
                    groups=[arm_rows[index], grip_row],
                    stamp_ns=stamp_ns, index=index, step_ms=step_ms,
                    mode=mode, flag=chunk_index)

    def write_weighted(self, stamp_ns: int, target: ControlIntent) -> None:
        """Pack the blended target of one control tick.

        Args:
            stamp_ns (int): Query instant of this target, in nanoseconds.
            target (ControlIntent): Blended arm and gripper commands.
        """
        if not self.__segment_open:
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
        if not self.__segment_open:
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
                    None if arm is None else _flatten_pose(pose=arm.ee_base),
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
            if self.__segment_open:
                self.__push(kind="end", blocking=True)
                self.__wait_reply()
                self.__segment_open = False
            self.__push(kind="stop", blocking=True)
        except (BrokenPipeError, OSError, ValueError):
            pass
        try:
            self.__process.join(timeout=2.0)
            if self.__process.is_alive():
                self.__process.terminate()
                self.__process.join(timeout=1.0)
        except (AssertionError, ValueError):
            pass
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
        worker = _CsvWorker(
            self.__ints, self.__floats, self.__text,
            self.__head, self.__tail, child_reply, str(self.__directory))
        self.__process = context.Process(target=worker.run, daemon=True)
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
        """Wait for the worker to report the counts of the closed segment.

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
    def __pick(base: Path) -> Path:
        """Return a timestamp directory under the root that is free.

        Args:
            base (Path): Root directory of recordings.

        Returns:
            Path: Directory to write into.
        """
        path = base / time.strftime("%Y%m%d_%H%M%S")
        candidate = path
        suffix = 1
        while candidate.exists():
            suffix += 1
            candidate = path.with_name(f"{path.name}_{suffix}")
        return candidate

    def __warn(self, message: str) -> None:
        """Log one line when a logger was given.

        Args:
            message (str): Line to log.
        """
        if self.__logger is not None:
            self.__logger.logw(message)




def _flatten_pose(pose: Any) -> list[float] | None:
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
