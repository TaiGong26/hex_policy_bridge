################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-11-18
################################################################

from __future__ import annotations

from ...pipeline.action.action_window import (
    ActionWindow,
    ActionWindowParam,
)
from ...pipeline.observation.primary_assembler import (
    PrimaryAssembler,
    PrimaryAssemblerParam,
)
from ...utils import DataInterface, time_util
from .dual_manip_policy_client import DualManipPolicyClient


def main() -> int:
    """Run the node until it reaches the terminal state.

    Returns:
        int: Process exit code, ``0`` on normal exit.
    """
    ros_interface = DataInterface(name="dual_manip_policy_client")
    params = ros_interface.get_client_param()
    logger = ros_interface.getlogger()

    observation = PrimaryAssembler(
        params=PrimaryAssemblerParam(
            now_fn=ros_interface.get_nowstamp_ns,
            logger=logger,
            primary_camera="overhead",
            camera_sync_tolerance_ns=int(
                params["camera_sync_tolerance_ms"] * time_util.NS_PER_MS),
        ))
    action = ActionWindow(
        params=ActionWindowParam(
            now_fn=ros_interface.get_nowstamp_ns,
            state_match_tolerance_ns=int(
                params["state_match_tolerance"] * time_util.NS_PER_MS),
            logger=logger,
        ))
    client = DualManipPolicyClient(
        ros_interface=ros_interface,
        observation=observation,
        action=action,
    )

    try:
        client.start()
        client.run()
    except KeyboardInterrupt:
        pass
    finally:
        client.shutdown()

    return 0
