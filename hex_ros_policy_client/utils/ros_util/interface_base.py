#!/usr/bin/env python3
# -*- coding:utf-8 -*-
################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-11-18
################################################################

from collections import deque
from typing import Any, Optional
from abc import ABC, abstractmethod

from hex_util_msg.dataclass.dataclass_teleop import HexDcTeleopKeyboardState


class InterfaceBase(ABC):
    """Abstract transport and logging interface used by the node."""

    def __init__(self, name: str = "unknown"):
        """Initialize the shared parameter and keyboard buffers.

        Args:
            name (str): Interface name used in the start-up log line.
        """
        ### ros parameters
        self._client_param = {}

        ### rx msg queues
        self._keyboard_deque = deque(maxlen=100)

        ### name
        self._name = name
        print(f"#### InterfaceBase init: {self._name} ####", flush=True)

    def __del__(self):
        """Release the interface when the object is destroyed."""
        try:
            self.shutdown()
        except Exception:
            pass

    @abstractmethod
    def ok(self) -> bool:
        """Report whether the interface is still running.

        Returns:
            bool: ``True`` while the transport can be used.
        """
        raise NotImplementedError("InterfaceBase.ok")

    @abstractmethod
    def shutdown(self):
        """Release every resource owned by the interface."""
        raise NotImplementedError("InterfaceBase.shutdown")

    @abstractmethod
    def sleep(self):
        """Sleep until the next control tick of the interface."""
        raise NotImplementedError("InterfaceBase.sleep")

    @abstractmethod
    def get_nowstamp(self):
        """Return the current clock as a ROS message stamp."""
        raise NotImplementedError("InterfaceBase.get_nowstamp")

    @abstractmethod
    def get_nowstamp_ns(self) -> int:
        """Return the current clock in nanoseconds.

        Returns:
            int: Current time in nanoseconds.
        """
        raise NotImplementedError("InterfaceBase.get_nowstamp_ns")

    ####################
    ### logging
    ####################
    @abstractmethod
    def getlogger(self):
        """Return a logger exposing the log methods of this interface."""
        raise NotImplementedError("getlogger")

    @abstractmethod
    def logd(self, msg, *args, **kwargs):
        """Log one debug message.

        Args:
            msg (Any): Message format string.
            args (Any): Format arguments.
            kwargs (Any): Format keyword arguments.
        """
        raise NotImplementedError("logd")

    @abstractmethod
    def logi(self, msg, *args, **kwargs):
        """Log one info message.

        Args:
            msg (Any): Message format string.
            args (Any): Format arguments.
            kwargs (Any): Format keyword arguments.
        """
        raise NotImplementedError("logi")

    @abstractmethod
    def logw(self, msg, *args, **kwargs):
        """Log one warning message.

        Args:
            msg (Any): Message format string.
            args (Any): Format arguments.
            kwargs (Any): Format keyword arguments.
        """
        raise NotImplementedError("logw")

    @abstractmethod
    def loge(self, msg, *args, **kwargs):
        """Log one error message.

        Args:
            msg (Any): Message format string.
            args (Any): Format arguments.
            kwargs (Any): Format keyword arguments.
        """
        raise NotImplementedError("loge")

    @abstractmethod
    def logf(self, msg, *args, **kwargs):
        """Log one fatal message.

        Args:
            msg (Any): Message format string.
            args (Any): Format arguments.
            kwargs (Any): Format keyword arguments.
        """
        raise NotImplementedError("logf")

    ####################
    ### parameters
    ####################
    def get_client_param(self) -> dict:
        """Return the parameter table read at start-up.

        Returns:
            dict: Parameter name to value.
        """
        return self._client_param

    ####################
    ### subscribers
    ####################
    @staticmethod
    def deque_helper(dq: deque, latest: bool = False) -> Optional[Any]:
        """Pop one message from a receive queue.

        Args:
            dq (deque): Queue holding received messages.
            latest (bool): When ``True``, pop the newest message and clear the
                queue; when ``False``, pop the oldest message.

        Returns:
            Optional[Any]: Popped message, or ``None`` when the queue is empty.
        """
        if not latest:
            if dq:
                return dq.popleft()
            else:
                return None
        else:
            if dq:
                ret = dq[-1]
                dq.clear()
                return ret
            else:
                return None

    # keyboard state
    def get_keyboard_state(
        self,
        latest: bool = False,
    ) -> Optional[HexDcTeleopKeyboardState]:
        """Return one keyboard state message from the receive queue.

        Args:
            latest (bool): When ``True``, return the newest message and clear
                the queue; when ``False``, return the oldest message.

        Returns:
            Optional[HexDcTeleopKeyboardState]: Keyboard state, or ``None``
            when the queue is empty.
        """
        return self.deque_helper(self._keyboard_deque, latest)
