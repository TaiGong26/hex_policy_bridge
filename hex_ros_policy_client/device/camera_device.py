################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: taigong26 thetaigon@qq.com
# Date  : 2026-11-24
################################################################

from __future__ import annotations

import array
import bisect
from collections import deque
from typing import Any, Callable

import numpy as np
from sensor_msgs.msg import CompressedImage

from ..struct.device_struct import CameraObservation, ImageFrame
from ..utils import time_util
from .ros_device_base import RosDeviceBase

class CameraDevice(RosDeviceBase):
    """One colour camera that forwards compressed frames untouched.

    The endpoints come from the device table: ``color_topic`` is required.
    Depth is not supported and its topic is rejected at init.

    The camera does no image work: the payload of the message is handed on
    untouched, so it matches what the device published and no decode or
    encode runs on the call path.

    Attributes:
        SUBSCRIBER_SPECS (dict): Entry key to message type and handler name.
        PUBLISHER_SPECS (dict): Empty, a camera only listens.
    """

    PUBLISHER_SPECS: dict[str, tuple] = {}
    
    _TOPIC_COLOR = "color_topic"
    _TOPIC_DEPTH = "depth_topic"

    SUBSCRIBER_SPECS = {
        _TOPIC_COLOR: (CompressedImage, "on_color_states"),
        # _TOPIC_DEPTH: (CompressedImage, "on_depth_states"),
    }

    @staticmethod
    def __stamp_ns(stamp: Any) -> int:
        """Turn a ROS stamp into nanoseconds.

        Args:
            stamp (Any): ``builtin_interfaces/Time`` of one message header.

        Returns:
            int: Time in nanoseconds.
        """
        return time_util.stamp_to_ns(stamp)

    def __init__(
        self,
        name: str,
        params: dict,
        create_subscription: Callable,
        create_publisher: Callable,
        logger: Any,
        now_fn: Callable[[], int] | None = None,
    ) -> None:
        """Create the endpoints of one camera.

        Args:
            name (str): Device name taken from the device table.
            params (dict): Entry of the ``cameras`` table.
            create_subscription (Callable): ``(msg_type, topic, callback)``
                returning the handle of the new subscription.
            create_publisher (Callable): ``(msg_type, topic)`` returning the
                handle of the new publisher, unused by a camera.
            logger (Any): Logger object exposing standard logging methods.
            now_fn (Callable[[], int] | None): Clock of the node, returning
                the current time in nanoseconds; ``None`` falls back to the
                wall clock.

        Raises:
            ValueError: If the entry declares a depth topic, which is not
                supported yet, or if the entry itself is rejected by the
                base class.
        """
        ros_cfg = params.get("ros_cfg", {})
        subscribers = ros_cfg.get("subscribers", {})
        depth_topic = subscribers.get(self._TOPIC_DEPTH)
        if depth_topic:
            raise ValueError(
                f"camera {name!r}: depth image not supported yet")
        if self._TOPIC_DEPTH in subscribers:
            subscribers.pop(self._TOPIC_DEPTH)
        self.__queues: dict[str, deque[tuple[int, str, array.array]]] = {}
        self.__cached: tuple[int, CameraObservation] | None = None

        super().__init__(
            name=name,
            params=params,
            create_subscription=create_subscription,
            create_publisher=create_publisher,
            logger=logger,
            now_fn=now_fn,
        )

        self.__queues["color"] = deque(maxlen=30)
        # if self._TOPIC_DEPTH in self.subscribers:
        #     self.__queues["depth"] = deque(maxlen=30)

    def on_color_states(self, states: CompressedImage) -> None:
        """Enqueue one compressed colour image by stamp.

        Args:
            states (CompressedImage): ROS CompressedImage of the colour
            stream.
        """
        self.__enqueue(stream="color", message=states)

    def on_depth_states(self, states: CompressedImage) -> None:
        """Enqueue one compressed depth image by stamp.

        Args:
            states (CompressedImage): ROS CompressedImage of the depth
            stream.

        Raises:
            NotImplementedError: Always; depth is not supported yet.
        """
        # if self._TOPIC_DEPTH not in self.subscribers:
        #     return
        # self.__enqueue(stream="depth", message=states)
        raise NotImplementedError("depth image not supported yet")

    def get_obs(self, drain: bool = True) -> CameraObservation | None:
        """Return the newest queued frame, built once per stamp.

        The buffer of the returned frame is shared between the reads of one
        stamp rather than being a private copy, so a reader must treat
        ``rgb.data`` as read only.

        Args:
            drain (bool): When True, clears the queue after the read;
                otherwise the frame stays for a repeated read.

        Returns:
            CameraObservation | None: Colour frame carrying the compressed
            payload as it arrived, ``None`` before the first message. Width
            and height are 0 because compressed image dimensions are not used
            on the wire yet.
        """
        color_queue = self.__queues["color"]
        if not color_queue:
            return None
        stamp_ns, fmt, raw_data = color_queue[-1]
        if drain:
            color_queue.clear()

        cached = self.__cached
        if cached is not None and cached[0] == stamp_ns:
            return cached[1]

        observation = CameraObservation(
            rgb=ImageFrame(
                ts_ns=stamp_ns,
                encoding=fmt,
                width=0,
                height=0,
                data=np.frombuffer(raw_data, dtype=np.uint8).copy(),
            ),
            depth=None,
        )
        self.__cached = (stamp_ns, observation)
        return observation

    def stop(self) -> None:
        """Drop the queued frames so no payload is held after shutdown."""
        self.__queues.get("color", deque()).clear()
        self.__cached = None

    def __enqueue(self, stream: str, message: CompressedImage) -> None:
        """Insert one compressed image into the queue ordered by stamp.

        The payload is kept as the buffer of the message instead of being
        copied: rclpy deserialises every message into a buffer of its own,
        so the buffer stays valid as long as it is referenced. Enabling
        zero copy transport with intra process communication would let the
        sender reclaim it, and a copy would be needed again.

        Args:
            stream (str): Stream identifier, ``color`` or ``depth``.
            message (CompressedImage): Message to store.
        """
        queue = self.__queues[stream]
        ts_ns = self.__stamp_ns(stamp=message.header.stamp)
        item = (ts_ns, message.format, message.data)
        if not queue or ts_ns >= queue[-1][0]:
            queue.append(item)
            return
        timestamps = [stored[0] for stored in queue]
        index = bisect.bisect_right(timestamps, ts_ns)
        queue.insert(index, item)
