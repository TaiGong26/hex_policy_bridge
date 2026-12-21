#!/usr/bin/env python3
# -*- coding:utf-8 -*-
################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-11-18
################################################################

import os
import threading

import rclpy
import rclpy.node
from builtin_interfaces.msg import Time
from hex_ros_msgs.msg import HexRosTeleopKeyboardStateStamped
from hex_util_msg.dataclass.dataclass_teleop import HexDcTeleopKeyboardState
from ..math_util import time_util


from .interface_base import InterfaceBase
from rclpy.logging import LoggingSeverity
_LETTERS = [chr(c) for c in range(ord('a'), ord('z') + 1)]

# Log level requested at start-up. The hot loop logs one line per tick at
# debug, so the level is what decides whether that cost is paid. The name is
# read from HEX_LOG_LEVEL and an unknown name aborts the start-up rather than
# silently falling back.



class DataInterface(InterfaceBase):
    """ROS 2 transport, clock and logger wrapper used by the node."""

    _DEFAULT_QOS_DEPTH = 10
    
    _LOG_LEVEL_ENV = "HEX_LOG_LEVEL"
    _LOG_LEVEL_TABLE = {
        "debug": LoggingSeverity.DEBUG,
        "info": LoggingSeverity.INFO,
        "warn": LoggingSeverity.WARN,
        "error": LoggingSeverity.ERROR,
        "fatal": LoggingSeverity.FATAL,
    }

    def __init__(self, name: str = "unknown"):
        """Create the ROS node and start its spin thread.

        Args:
            name (str): ROS node name.

        Raises:
            ValueError: If ``HEX_LOG_LEVEL`` is not one of the supported
                severity names.
        """
        super(DataInterface, self).__init__(name=name)

        ### ros node
        rclpy.init()
        self.__node = rclpy.node.Node(name)
        self.__logger = self.__node.get_logger()
        level_name = os.environ.get(self._LOG_LEVEL_ENV, "info").strip().lower()
        if level_name not in self._LOG_LEVEL_TABLE:
            raise ValueError(
                f"{self._LOG_LEVEL_ENV}={level_name!r} is not one of "
                f"{sorted(self._LOG_LEVEL_TABLE)}")
        self.__logger.set_level(self._LOG_LEVEL_TABLE[level_name])
        ### parameters
        self.__node.declare_parameter('rate_ros', 1000.0)
        self.__node.declare_parameter('rate_obs_pub', 30.0)
        self.__node.declare_parameter('rate_keyboard', 100.0)
        self.__node.declare_parameter('rate_rtc', 100.0)
        self.__node.declare_parameter('rate_csv_write', 0.0)
        self.__node.declare_parameter('stable_duration_s', 2.0)
        self.__node.declare_parameter('arrive_threshold', 0.05)
        self.__node.declare_parameter('init_timeout_s', 5.0)
        self.__node.declare_parameter('max_episode_s', 120.0)
        self.__node.declare_parameter('max_sample_age_ms', 40.0)
        self.__node.declare_parameter('camera_sync_tolerance_ms', 40.0)
        self.__node.declare_parameter('state_match_tolerance', 100.0)
        self.__node.declare_parameter('observation_topic',
                                      'policy/observation')
        self.__node.declare_parameter('inference_topic',
                                      'policy/inference')
        self.__node.declare_parameter('action_topic', 'policy/action')
        self.__node.declare_parameter('key_return_stable', 'r')
        self.__node.declare_parameter('key_start', 'b')
        self.__node.declare_parameter('key_exit', 'q')
        self.__node.declare_parameter('recorder_enable', False)
        self.__node.declare_parameter('recorder_dir', "")
        self.__node.declare_parameter('device_path', "")

        self._client_param = {
            "rate_ros":
            self.__node.get_parameter('rate_ros').value,
            "rate_obs_pub":
            self.__node.get_parameter('rate_obs_pub').value,
            "rate_keyboard":
            self.__node.get_parameter('rate_keyboard').value,
            "rate_rtc":
            self.__node.get_parameter('rate_rtc').value,
            "rate_csv_write":
            self.__node.get_parameter('rate_csv_write').value,
            "stable_duration_s":
            self.__node.get_parameter('stable_duration_s').value,
            "arrive_threshold":
            self.__node.get_parameter('arrive_threshold').value,
            "init_timeout_s":
            self.__node.get_parameter('init_timeout_s').value,
            "max_episode_s":
            self.__node.get_parameter('max_episode_s').value,
            "max_sample_age_ms":
            self.__node.get_parameter('max_sample_age_ms').value,
            "camera_sync_tolerance_ms":
            self.__node.get_parameter('camera_sync_tolerance_ms').value,
            "state_match_tolerance":
            self.__node.get_parameter('state_match_tolerance').value,
            "observation_topic":
            self.__node.get_parameter('observation_topic').value,
            "inference_topic":
            self.__node.get_parameter('inference_topic').value,
            "action_topic":
            self.__node.get_parameter('action_topic').value,
            "key_return_stable":
            self.__node.get_parameter('key_return_stable').value,
            "key_start": self.__node.get_parameter('key_start').value,
            "key_exit": self.__node.get_parameter('key_exit').value,
            "recorder_enable":
            self.__node.get_parameter('recorder_enable').value,
            "recorder_dir":
            self.__node.get_parameter('recorder_dir').value,
            "device_path":
            self.__node.get_parameter('device_path').value,
        }
        self.__rate = self.__node.create_rate(self._client_param["rate_ros"])

        ### subscriber
        self.__keyboard_sub = self.__node.create_subscription(
            HexRosTeleopKeyboardStateStamped,
            'teleop_keyboard_state',
            self.__keyboard_callback,
            self._DEFAULT_QOS_DEPTH,
        )

        ### spin thread
        self.__shutting_down = False
        self.__spin_thread = threading.Thread(target=self.__spin)
        self.__spin_thread.start()


    def __spin(self):
        """Spin the node until the executor is shut down."""
        try:
            rclpy.spin(self.__node)
        except rclpy.executors.ExternalShutdownException:
            pass

    def ok(self):
        """Report whether the ROS context is still running.

        Returns:
            bool: ``True`` while ``rclpy`` is active.
        """
        return rclpy.ok()

    def shutdown(self):
        """Destroy the node, shut down ROS and join the spin thread."""
        if self.__shutting_down:
            return
        self.__shutting_down = True
        try:
            self.__node.destroy_node()
        except Exception:
            pass
        try:
            rclpy.shutdown()
        except Exception:
            pass
        self.__spin_thread.join()

    def sleep(self):
        """Sleep until the next control tick of the ROS rate."""
        try:
            self.__rate.sleep()
        except rclpy.exceptions.ROSInterruptException:
            pass

    ####################
    ### clock
    ####################
    def get_nowstamp(self) -> Time:
        """Return the node clock as a message header stamp.

        Returns:
            Time: Current time as ``builtin_interfaces/Time``.
        """
        return self.__node.get_clock().now().to_msg()

    def get_nowstamp_ns(self) -> int:
        """Return the current clock of the node.

        Returns:
            int: Current time in nanoseconds.
        """
        stamp = self.get_nowstamp()
        return time_util.stamp_to_ns(stamp)

    ####################
    ### endpoints
    ####################
    def create_subscription(self, msg_type, topic, callback):
        """Create one subscription.

        Args:
            msg_type (Any): Message type the subscription receives.
            topic (str): Full topic name.
            callback (Any): Function called with every message.

        Returns:
            Any: Handle of the new subscription.
        """
        return self.__node.create_subscription(msg_type, topic, callback,
                                               self._DEFAULT_QOS_DEPTH)

    def create_publisher(self, msg_type, topic):
        """Create one publisher.

        Args:
            msg_type (Any): Message type the publisher sends.
            topic (str): Full topic name.

        Returns:
            Any: Handle of the new publisher.
        """
        return self.__node.create_publisher(msg_type, topic,
                                            self._DEFAULT_QOS_DEPTH)

    ####################
    ### subscribers
    ####################
    def __keyboard_callback(self, msg: HexRosTeleopKeyboardStateStamped):
        """Convert one keyboard message and append it to the queue.

        Args:
            msg (HexRosTeleopKeyboardStateStamped): Message from the keyboard
                topic.
        """
        self._keyboard_deque.append(self.__keyboard_msg_to_dc(msg))

    @staticmethod
    def __keyboard_msg_to_dc(
            msg: HexRosTeleopKeyboardStateStamped) -> HexDcTeleopKeyboardState:
        """Convert one ROS keyboard message to its data-class form.

        Args:
            msg (HexRosTeleopKeyboardStateStamped): Message with one boolean
                field per letter ``key_a`` .. ``key_z``.

        Returns:
            HexDcTeleopKeyboardState: Keyboard state with the same fields.
        """
        kb = msg.keyboard_state
        kwargs = {
            f"key_{letter}": bool(getattr(kb, f"key_{letter}"))
            for letter in _LETTERS
        }
        return HexDcTeleopKeyboardState(**kwargs)

    ####################
    ### logging
    ####################
    def getlogger(self):
        """Return a logger named like the log methods of this interface.

        Returns:
            _LoggerAdapter: Logger exposing ``logd`` .. ``logf``.
        """
        return _LoggerAdapter(self.__logger)

    def logd(self, msg, *args, **kwargs):
        """Log one debug message.

        Args:
            msg (Any): Message format string.
            args (Any): Format arguments.
            kwargs (Any): Format keyword arguments.
        """
        self.__logger.debug(msg, *args, **kwargs)

    def logi(self, msg, *args, **kwargs):
        """Log one info message.

        Args:
            msg (Any): Message format string.
            args (Any): Format arguments.
            kwargs (Any): Format keyword arguments.
        """
        self.__logger.info(msg, *args, **kwargs)

    def logw(self, msg, *args, **kwargs):
        """Log one warning message.

        Args:
            msg (Any): Message format string.
            args (Any): Format arguments.
            kwargs (Any): Format keyword arguments.
        """
        self.__logger.warning(msg, *args, **kwargs)

    def loge(self, msg, *args, **kwargs):
        """Log one error message.

        Args:
            msg (Any): Message format string.
            args (Any): Format arguments.
            kwargs (Any): Format keyword arguments.
        """
        self.__logger.error(msg, *args, **kwargs)

    def logf(self, msg, *args, **kwargs):
        """Log one fatal message.

        Args:
            msg (Any): Message format string.
            args (Any): Format arguments.
            kwargs (Any): Format keyword arguments.
        """
        self.__logger.fatal(msg, *args, **kwargs)


class _LoggerAdapter:
    """Forward the interface log levels to an ``rclpy`` logger."""

    def __init__(self, logger):
        """Store the wrapped logger.

        Args:
            logger (Any): ``rclpy`` logger to forward to.
        """
        self.__logger = logger

    def logd(self, msg, *args, **kwargs):
        """Log one debug message.

        Args:
            msg (Any): Message format string.
            args (Any): Format arguments.
            kwargs (Any): Format keyword arguments.
        """
        self.__logger.debug(msg, *args, **kwargs)

    def logi(self, msg, *args, **kwargs):
        """Log one info message.

        Args:
            msg (Any): Message format string.
            args (Any): Format arguments.
            kwargs (Any): Format keyword arguments.
        """
        self.__logger.info(msg, *args, **kwargs)

    def logw(self, msg, *args, **kwargs):
        """Log one warning message.

        Args:
            msg (Any): Message format string.
            args (Any): Format arguments.
            kwargs (Any): Format keyword arguments.
        """
        self.__logger.warning(msg, *args, **kwargs)

    def loge(self, msg, *args, **kwargs):
        """Log one error message.

        Args:
            msg (Any): Message format string.
            args (Any): Format arguments.
            kwargs (Any): Format keyword arguments.
        """
        self.__logger.error(msg, *args, **kwargs)

    def logf(self, msg, *args, **kwargs):
        """Log one fatal message.

        Args:
            msg (Any): Message format string.
            args (Any): Format arguments.
            kwargs (Any): Format keyword arguments.
        """
        self.__logger.fatal(msg, *args, **kwargs)