################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-11-18
################################################################

from __future__ import annotations

from typing import Union

import numpy as np

# Defaults of the reference implementation, so a task calibrated on the old
# package behaves the same here.
DEFAULT_DECAY = 0.0


def weight_recency(
        samples: Union[np.ndarray, list[list[float]]],
        weight: float = DEFAULT_DECAY) -> np.ndarray:
    """Weight a queue of candidates by index and return their merged target.

    Args:
        samples (Union[np.ndarray, list[list[float]]]): Candidates as a nested
            array of shape ``(M, D)``, oldest first.
        weight (float): Exponent per index step, finite; positive favours the
            newest candidate, negative the oldest, zero weights all equally.

    Returns:
        np.ndarray: Merged target of shape ``(D,)``, a convex combination of
        the candidates.

    Raises:
        ValueError: If ``samples`` is not a nested array of shape ``(M, D)``,
            if a sample or ``weight`` is not finite.
    """
    queue = np.asarray(samples, dtype=np.float64)
    if queue.ndim != 2 or 0 in queue.shape:
        raise ValueError(
            f"samples must be a nested array of shape (M, D), "
            f"got {queue.shape}")
    if not np.isfinite(queue).all():
        raise ValueError("samples must be finite")
    if not np.isfinite(weight):
        raise ValueError(f"weight must be finite, got {weight!r}")
    exponents = weight * np.arange(queue.shape[0], dtype=np.float64)
    weights = np.exp(exponents - exponents.max())
    return weights @ queue / weights.sum()
