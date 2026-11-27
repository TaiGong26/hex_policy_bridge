################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-11-24
################################################################

from __future__ import annotations

import bisect
from collections import deque
from typing import Any, Callable

import cv2
import numpy as np
from sensor_msgs.msg import CompressedImage

from ..struct.device_struct import CameraObservation, ImageFrame
from .ros_device_base import RosDeviceBase

CROP_MODES = ("cover", "resize")
_KEY_COLOR = "color_topic"


class CameraDevice(RosDeviceBase):
    """One colour camera with an optional depth stream.

    The endpoints come from the device table: ``color_topic`` is required.
    Depth is not supported and its topic is rejected at init.

    Attributes:
        SUBSCRIBER_SPECS (dict): Entry key to message type and handler name.
        PUBLISHER_SPECS (dict): Empty, a camera only listens.
    """

    @staticmethod
    def __copy_camera(
            observation: CameraObservation) -> CameraObservation:
        """Copy one camera observation so no buffer is shared.

        Args:
            observation (CameraObservation): Observation returned earlier.

        Returns:
            CameraObservation: Deep copy of it.
        """
        depth = observation.depth
        return CameraObservation(
            rgb=CameraDevice.__copy_image(image=observation.rgb),
            depth=None if depth is None
            else CameraDevice.__copy_image(image=depth))

    @staticmethod
    def __copy_image(image: ImageFrame) -> ImageFrame:
        """Copy one image frame including its pixel buffer.

        Args:
            image (ImageFrame): Frame to copy.

        Returns:
            ImageFrame: Frame with its own buffer.
        """
        return ImageFrame(
            ts_ns=image.ts_ns,
            encoding=image.encoding,
            width=image.width,
            height=image.height,
            data=image.data.copy())

    SUBSCRIBER_SPECS = {
        _KEY_COLOR: (CompressedImage, "on_color_states"),
        # _KEY_DEPTH: (CompressedImage, "on_depth_states"),
    }
    
    PUBLISHER_SPECS: dict[str, tuple] = {}

    def __init__(
        self,
        name: str,
        params: dict,
        create_subscription: Callable,
        create_publisher: Callable,
        logger: Any,
        now_fn: Callable[[], int] | None = None,
    ) -> None:
        """Read the image settings and create the endpoints.

        The settings are read before the endpoints are created, because a
        message may arrive as soon as a subscription exists and the handler
        reads them.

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
            ValueError: If ``crop_mode`` is not supported, or if the entry
                itself is rejected by the base class.
        """
        crop_mode = str(params.get("crop_mode", CROP_MODES[0]))
        if crop_mode not in CROP_MODES:
            raise ValueError(
                f"camera {name!r}: unsupported crop_mode "
                f"{crop_mode!r}, expected one of {list(CROP_MODES)}")
        
        self.__params: dict[str, Any] = {
            "crop_mode": crop_mode,
            "resize_w": int(params.get("resize_w", 128)),
            "resize_h": int(params.get("resize_h", 128)),
            "jpeg_quality": int(params.get("jpeg_quality", 90)),
        }
        
        ros_cfg = params.get("ros_cfg", {})
        subscribers = ros_cfg.get("subscribers", {})
        depth_topic = subscribers.get("depth_topic")
        if depth_topic:
            raise ValueError(
                f"camera {name!r}: depth image not supported yet")
        if "depth_topic" in subscribers:
            subscribers.pop("depth_topic")
        self.__queues: dict[str, deque[tuple[int, CompressedImage]]] = {}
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
        # if _KEY_DEPTH in self.subscribers:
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
        # if _KEY_DEPTH not in self.subscribers:
        #     return
        # self.__enqueue(stream="depth", message=states)
        raise NotImplementedError("depth image not supported yet")

    def get_obs(self, drain: bool = True) -> CameraObservation | None:
        """Decode and package the latest observation from the queues.

        Args:
            drain (bool): When True, retrieves the latest element and clears
                the queue; otherwise retains queue contents.

        Returns:
            CameraObservation | None: Latest observation constructed from the
            queue, or None if the color queue is empty or decode fails.
        """
        color_queue = self.__queues["color"]
        try:
            if not color_queue:
                return None
            stamp_ns, color_msg = color_queue[-1]
            if drain:
                color_queue.clear()
        except IndexError:
            return None
        cached = self.__cached
        if cached is not None and cached[0] == stamp_ns:
            return self.__copy_camera(observation=cached[1])
        rgb_frame = self.__process_color(message=color_msg)
        if rgb_frame is None:
            return None
        
        # depth_frame: ImageFrame | None = None
        # if _KEY_DEPTH in self.subscribers:
        #     depth_msg: CompressedImage | None = None
        #     depth_queue = self.__queues.get("depth")
        #     if depth_queue:
        #         try:
        #             _, depth_msg = depth_queue[-1]
        #             if drain:
        #                 depth_queue.clear()
        #         except IndexError:
        #             depth_msg = None
        #     if depth_msg is not None:
        #         depth_frame = self.__process_depth(message=depth_msg)
        observation = CameraObservation(rgb=rgb_frame, depth=None)
        self.__cached = (stamp_ns, observation)
        return self.__copy_camera(observation=observation)

    def __enqueue(self, stream: str, message: CompressedImage) -> None:
        """Insert one compressed image into the queue ordered by stamp.

        Args:
            stream (str): Stream identifier, ``color`` or ``depth``.
            message (CompressedImage): Message to store.
        """
        queue = self.__queues[stream]
        ts_ns = _stamp_ns(stamp=message.header.stamp)
        item = (ts_ns, message)
        if not queue or ts_ns >= queue[-1][0]:
            queue.append(item)
            return
        timestamps = [stored[0] for stored in queue]
        index = bisect.bisect_right(timestamps, ts_ns)
        queue.insert(index, item)

    def __process_color(self, message: CompressedImage) -> ImageFrame | None:
        """Decode, resize and re-encode one compressed colour image.

        Args:
            message (CompressedImage): Source compressed colour image.

        Returns:
            ImageFrame | None: Resized JPEG frame with the source ``format``
            as its encoding, or None on failure.
        """
        try:
            raw = np.frombuffer(bytes(message.data), dtype=np.uint8)
            image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
            if image is None:
                raise ValueError("jpeg decode returned None")
            prepared = self.__apply_geometry(image=image, nearest=False)
            payload = self.__encode_jpeg(
                image=prepared,
                quality=self.__params["jpeg_quality"],
            )
        except (ValueError, cv2.error) as error:
            self._logger.logw(
                f"[camera.{self._name}/decode_failed] colour frame "
                f"dropped: {error}")
            return None
        return ImageFrame(
            ts_ns=_stamp_ns(stamp=message.header.stamp),
            encoding=message.format,
            width=prepared.shape[1],
            height=prepared.shape[0],
            data=payload.copy(),
        )

    def __process_depth(self, message: CompressedImage) -> ImageFrame | None:
        """Decode and resize one compressed depth image.

        Args:
            message (CompressedImage): Source compressed depth image.

        Returns:
            ImageFrame | None: Resized depth frame with the source ``format``
            as its encoding, or None on failure.

        Raises:
            NotImplementedError: Always; depth is not supported yet.
        """
        # try:
        #     raw = np.frombuffer(bytes(message.data), dtype=np.uint8)
        #     image = cv2.imdecode(raw, cv2.IMREAD_UNCHANGED)
        #     if image is None:
        #         raise ValueError("jpeg decode returned None")
        #     prepared = self.__apply_geometry(image=image, nearest=True)
        # except (ValueError, cv2.error) as error:
        #     self._logger.logw(
        #         f"[camera.{self._name}/decode_failed] depth frame "
        #         f"dropped: {error}")
        #     return None
        # depth_bytes = np.frombuffer(prepared.tobytes(), dtype=np.uint8)
        # return ImageFrame(
        #     ts_ns=_stamp_ns(stamp=message.header.stamp),
        #     encoding=message.format,
        #     width=prepared.shape[1],
        #     height=prepared.shape[0],
        #     data=depth_bytes.copy(),
        # )
        raise NotImplementedError("depth image not supported yet")

    def __apply_geometry(
        self, 
        image: np.ndarray,
        nearest: bool
    ) -> np.ndarray:
        """Apply crop or resize according to configured crop_mode.

        Args:
            image (np.ndarray): Source image array.
            nearest (bool): Whether to force nearest neighbour interpolation.

        Returns:
            np.ndarray: Image resized or cropped to target size.
        """
        mode = self.__params["crop_mode"]
        resize_w = self.__params["resize_w"]
        resize_h = self.__params["resize_h"]
        height, width = image.shape[:2]
        interpolation = cv2.INTER_NEAREST if nearest else cv2.INTER_AREA
        
        if mode == "resize":
            return cv2.resize(
                image, 
                (resize_w, resize_h),
                interpolation=interpolation
            )
        
        scale = min(width / resize_w, height / resize_h)
        scaled_w = max(int(round(width / scale)), resize_w)
        scaled_h = max(int(round(height / scale)), resize_h)
        scaled = cv2.resize(image, (scaled_w, scaled_h),
                            interpolation=interpolation)
        left = (scaled_w - resize_w) // 2
        top = (scaled_h - resize_h) // 2
        return scaled[top:top + resize_h, left:left + resize_w]

    @staticmethod
    def __encode_jpeg(image: np.ndarray, quality: int) -> np.ndarray:
        """Encode a colour image as JPEG bytes.

        Args:
            image (np.ndarray): Colour image array.
            quality (int): JPEG quality parameter.

        Returns:
            np.ndarray: Encoded uint8 byte array.

        Raises:
            ValueError: If JPEG encoding fails.
        """
        bgr = image
        if image.ndim == 3 and image.shape[2] == 4:
            bgr = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
        ok, buffer = cv2.imencode(
            ".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
        if not ok:
            raise ValueError("jpeg encoding failed")
        return np.frombuffer(buffer.tobytes(), dtype=np.uint8)

def _stamp_ns(stamp: Any) -> int:
    """Turn a ROS stamp into nanoseconds.

    Args:
        stamp: ``builtin_interfaces/Time`` of one message header.

    Returns:
        int: Time in nanoseconds.
    """
    return stamp.sec * 1_000_000_000 + stamp.nanosec
