"""Time and timestamp utilities for the policy client."""

from __future__ import annotations

from typing import Any

# Constants
NS_PER_MS = 1_000_000
NS_PER_SEC = 1_000_000_000


def stamp_to_ns(stamp: Any) -> int:
    """Convert a ROS Time or a stamp-like object to nanoseconds.

    Args:
        stamp (Any): Object with integer ``sec`` and ``nanosec`` attributes.

    Returns:
        int: Time in nanoseconds.
    """
    return int(stamp.sec) * NS_PER_SEC + int(stamp.nanosec)


def ns_to_sec(ns: float) -> float:
    """Convert nanoseconds to seconds.

    Args:
        ns (float): Duration in nanoseconds.

    Returns:
        float: Duration in seconds.
    """
    return ns / NS_PER_SEC


def ns_to_ms(ns: float) -> float:
    """Convert nanoseconds to milliseconds.

    Args:
        ns (float): Duration in nanoseconds.

    Returns:
        float: Duration in milliseconds.
    """
    return ns / NS_PER_MS
