# SPDX-License-Identifier: Apache-2.0
"""Scheduling priority for the threads that run MLX."""

import ctypes
import logging
import os
import sys

logger = logging.getLogger(__name__)

_QOS_CLASS_USER_INITIATED = 0x19


def prioritize_mlx_thread() -> None:
    """Give the calling thread the user-initiated QoS class on macOS.

    The class is above compilers and backups, which can keep the thread waiting
    while the GPU has no work, and below the threads that draw the UI.
    """
    if sys.platform != "darwin":
        return
    error = ctypes.CDLL(None).pthread_set_qos_class_self_np(
        _QOS_CLASS_USER_INITIATED, 0
    )
    if error:
        logger.warning(
            "Cannot raise the priority of the engine thread: %s. "
            "Decode can slow down while other programs load the CPU.",
            os.strerror(error),
        )
