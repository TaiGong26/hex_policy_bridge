################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: taigong26 thetaigon@qq.com
# Date  : 2026-11-18
################################################################
"""CSV writer that runs in the spawned process."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from hex_util_runtime import HexRate
from ..math_util import time_util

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

    def __init__(self, root: str, episode_number: int) -> None:
        """Store the episode directory.

        Args:
            root (str): Timestamp directory of this node start.
            episode_number (int): Episode number, written as folder name.
        """
        self.__directory = Path(root) / f"{episode_number:04d}"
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
            body = [
                str(wall_ms), 
                str(stamp_ns // time_util.NS_PER_SEC),
                str(stamp_ns % time_util.NS_PER_SEC)
            ]
        
        elif kind == "obs":
            body = [
                str(wall_ms), 
                str(stamp_ns // time_util.NS_PER_SEC),
                str(stamp_ns % time_util.NS_PER_SEC), 
                str(row["flag"])
            ]
        elif kind == "action":
            target_ns = (stamp_ns + row["index"] * row["step_ms"] * _NS_PER_MS)
            body = [
                str(wall_ms), f"{target_ns / _NS_PER_MS:.3f}",
                str(stamp_ns // time_util.NS_PER_SEC), 
                str(stamp_ns % time_util.NS_PER_SEC),
                str(row["step_ms"]), 
                row["mode"], 
                str(row["flag"]),
                str(row["index"])
            ]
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
                    episode_number = ints[base + _INT_AT["index"]]
                    files = _CsvFiles(self.__root, episode_number)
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



def run_csv_worker(
        ints: Any,
        floats: Any,
        text: Any,
        head: Any,
        tail: Any,
        reply: Any,
        root: str,
) -> None:
    """Drain the ring in the spawned process.

    Args:
        ints (Any): Raw array of the int ring.
        floats (Any): Raw array of the float ring.
        text (Any): Raw array of the text ring.
        head (Any): Counter written by the facade.
        tail (Any): Counter written by this worker.
        reply (Any): Pipe end used to answer an end entry.
        root (str): Timestamp directory of this node start.
    """
    _CsvWorker(ints, floats, text, head, tail, reply, root).run()
