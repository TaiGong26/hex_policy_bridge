################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: taigong26 thetaigon@qq.com
# Date  : 2026-11-24
################################################################

from __future__ import annotations

import array
from typing import Any, Callable

import numpy as np
from hex_ros_msgs.msg import (
    HexRosRoboArmCtrl,
    HexRosRoboGripCtrl,
    HexRosRoboManipCtrlStamped,
    HexRosRoboManipStateStamped,
)

from ..struct.cmd_struct import (
    ARM_CTRL_MODES,
    GRIP_CTRL_MODES,
    ArmCommand,
    GripCommand,
)
from ..struct.device_struct import ArmObservation, ArmState, GripState
from ..struct.geom_struct import Pose, Quaternion, Vector3
from ..utils import pos_lim, time_util
from .ros_device_base import RosDeviceBase

DEFAULT_QUEUE_CAPACITY = 30


class HexArmDevice(RosDeviceBase):
    """Arm and gripper device connected to ROS manipulation topics.

    Subscribes to ``manip_state`` and publishes to ``manip_ctrl``. Maintains
    an internal monotonic queue of states and translates joint or Cartesian
    end-effector control commands into ROS manipulation control messages.

    Attributes:
        SUBSCRIBER_SPECS (dict): Entry key to message type and handler name.
        PUBLISHER_SPECS (dict): Entry key to message type.
        REQUIRED_KEYS (tuple): Required top-level table keys.
    """

    _KEY_STATE = "state_topic"
    _KEY_CTRL = "ctrl_topic"
    
    _DEFAULT_ARM_ERR_LIMIT = 0.1
    _DEFAULT_ARM_LIM_VEL = 0.5
    _DEFAULT_ARM_LIM_ACC = 50.0
    _DEFAULT_GRAV = (0.0, 0.0, -9.81)
    _DEFAULT_GRIP_LIM_POS = (0.0, 1.0)
    _DEFAULT_GRIP_LIM_VEL = 1.0
    _DEFAULT_GRIP_LIM_EFF = 1.0
    _DEFAULT_GRIP_STABLE = 0.5
    _GRIP_NORM_RANGE = (-1.0, 1.0)

    REQUIRED_KEYS = ("ros_cfg", "arm_cfg", "grip_cfg")
    # State is taken by ArmTopicBridge, not a Python subscription callback.
    SUBSCRIBER_SPECS = {}
    PUBLISHER_SPECS = {
        _KEY_CTRL: (HexRosRoboManipCtrlStamped,),
    }

    _ARM_MODE_TABLE = {
        ARM_CTRL_MODES[0]: HexRosRoboArmCtrl.CTRL_MODE_JNT,
        ARM_CTRL_MODES[1]: HexRosRoboArmCtrl.CTRL_MODE_EE,
        ARM_CTRL_MODES[2]: HexRosRoboArmCtrl.CTRL_MODE_MIT,
    }
    _GRIP_MODE_TABLE = {
        GRIP_CTRL_MODES[0]: HexRosRoboGripCtrl.CTRL_MODE_JNT,
        GRIP_CTRL_MODES[1]: HexRosRoboGripCtrl.CTRL_MODE_TAU,
    }

    def __init__(
        self,
        name: str,
        params: dict,
        create_subscription: Callable,
        create_publisher: Callable,
        logger: Any,
        now_fn: Callable[[], int] | None = None,
    ) -> None:
        """Read arm parameters and initialise endpoint subscriptions.

        Args:
            name (str): Device name taken from the device table.
            params (dict): Entry of the ``arms`` table.
            create_subscription (Callable): ``(msg_type, topic, callback)``
                creating and returning subscription handle.
            create_publisher (Callable): ``(msg_type, topic)`` creating and
                returning publisher handle.
            logger (Any): Logger object exposing standard logging methods.
            now_fn (Callable[[], int] | None): Function returning current time
                in nanoseconds; defaults to ``time.time_ns``.

        Raises:
            ValueError: If ``ctrl_mod`` is not ``mit`` or ``jnt``, or if the
                base class rejects the device entry.
        """
        arm_cfg = params.get("arm_cfg", {})
        grip_cfg = params.get("grip_cfg", {})

        raw_grip_lim = grip_cfg.get("lim_pos", self._DEFAULT_GRIP_LIM_POS)
        lim_pos = (float(raw_grip_lim[0]), float(raw_grip_lim[1]))
        grip_stable = float(
            grip_cfg.get("stable", self._DEFAULT_GRIP_STABLE))
        grav_vals = arm_cfg.get("grav", self._DEFAULT_GRAV)
        grav = (float(grav_vals[0]), float(grav_vals[1]), float(grav_vals[2]))
        stable_pos_raw = arm_cfg.get("stable_position")
        stable_position = (
            [float(val) for val in stable_pos_raw]
            if stable_pos_raw is not None else None
        )
        kp_raw = arm_cfg.get("kp")
        kp = (
            [float(val) for val in kp_raw]
            if kp_raw is not None else None
        )
        kd_raw = arm_cfg.get("kd")
        kd = (
            [float(val) for val in kd_raw]
            if kd_raw is not None else None
        )

        ctrl_mod = arm_cfg.get("ctrl_mod", "mit")
        if ctrl_mod not in ("mit", "jnt"):
            raise ValueError(
                f"arm {name!r}: ctrl_mod must be one of "
                f"('mit', 'jnt'), got {ctrl_mod!r}")

        self.__params: dict[str, Any] = {
            "arm": {
                "lim_vel": float(
                    arm_cfg.get("lim_vel", self._DEFAULT_ARM_LIM_VEL)),
                "lim_acc": float(
                    arm_cfg.get("lim_acc", self._DEFAULT_ARM_LIM_ACC)),
                "err_limit": float(
                    arm_cfg.get("err_limit", self._DEFAULT_ARM_ERR_LIMIT)),
                "grav": grav,
                "stable_position": stable_position,
                "kp": kp,
                "kd": kd,
                "ctrl_mod": ctrl_mod,
            },
            "grip": {
                "lim_pos": lim_pos,
                "lim_vel": float(
                    grip_cfg.get("lim_vel", self._DEFAULT_GRIP_LIM_VEL)),
                "lim_eff": float(
                    grip_cfg.get("lim_eff", self._DEFAULT_GRIP_LIM_EFF)),
                "stable": grip_stable,
            },
        }
        self.__last_states: ArmObservation | None = None
        # Separate bridge instance. Topic wiring is not done in this step.
        self.__state_bridge: Any | None = None
        self.__stable_deadline_ns: int | None = None
        self.__ctrl_msg: HexRosRoboManipCtrlStamped | None = None

        super().__init__(
            name=name,
            params=params,
            create_subscription=create_subscription,
            create_publisher=create_publisher,
            logger=logger,
            now_fn=now_fn,
        )
        self.__publisher = self.publishers[self._KEY_CTRL]


    def get_obs(self, drain: bool = True) -> ArmObservation | None:
        """Decode and package the latest arm and gripper observation.

        Args:
            drain (bool): Kept for the caller. The bridge keeps one frame,
                so there is no queue to clear.

        Returns:
            ArmObservation | None: Latest observation, or None before the
            first state message.
        """
        states = self.__get_last_states()
        if states is None:
            self.__last_states = None
            return None
        stamp_ns, frame = states
        if (self.__last_states is None
                or self.__last_states.stamp_ns != stamp_ns):
            self.__last_states = self.__to_arm_observation(
                frame=frame, stamp_ns=stamp_ns)
        return self.__last_states

    def stop(self) -> None:
        """Release resources owned by this device.

        Drops the state queue, the cached observation and the current state
        reference, so no ROS message buffer or numpy array is held after
        shutdown.
        """
        self.__last_states = None
        bridge = self.__state_bridge
        if bridge is not None:
            bridge.stop()
            self.__state_bridge = None
        self.__stable_deadline_ns = None
        self.__ctrl_msg = None

    def send_ctrl(
        self,
        arm_command: ArmCommand,
        grip_command: GripCommand | None = None,
        target_time_ns: int | None = None,
    ) -> None:
        """Publish combined arm and gripper commands in a single message.

        Resolves the control modes of the arm and gripper commands and
        publishes one ``HexRosRoboManipCtrlStamped`` message.

        Args:
            arm_command (ArmCommand): Arm joint or Cartesian target; must not
                be ``None``.
            grip_command (GripCommand | None): Gripper position or effort;
                ``None`` sends an idle gripper.
            target_time_ns (int | None): Target time in nanoseconds; ``None``
                sends a zero header stamp.

        Raises:
            ValueError: If ``arm_command`` is None.
        """
        if arm_command is None:
            raise ValueError(
                f"arm {self._name!r}: arm_command cannot be None")

        if self.__last_states is None:
            self._logger.logw(
                f"[arm.{self._name}/send_ctrl] arm command dropped: "
                "no state to ramp from")
            return None

        ### Perf: reuse the message instead of rebuilding it each tick
        msg = self.__ctrl_msg
        if msg is None:
            msg = HexRosRoboManipCtrlStamped()
            self.__ctrl_msg = msg
        arm_cmd = self.__resolve_arm_ctrl(
            command=arm_command,
            target_time_ns=target_time_ns,
        )
        if arm_cmd is None:
            return
        grip_cmd = self.__resolve_grip_ctrl(command=grip_command)
        self.__publish_ctrl(
            msg=msg,
            arm_command=arm_cmd,
            grip_command=grip_cmd,
            target_time_ns=target_time_ns,
        )

    def move_to_stable(
        self,
        duration_ns: int,
        arrive_threshold: float,
    ) -> bool:
        """Send the stable pose as a ramp of the given duration.

        The first call fixes a deadline ``now + duration_ns`` and every call
        re-sends the stable pose towards it; the deadline is cleared once the
        arm arrives.

        Args:
            duration_ns (int): Length of the ramp, in nanoseconds.
            arrive_threshold (float): Joint-space Euclidean distance to the
                stable pose below which the arm counts as arrived, in
                radians.

        Returns:
            bool: ``True`` when the joint-space distance is below
            ``arrive_threshold``.
        """
        goal_pos = self.__stable_pos()
        if goal_pos is None:
            return True
        measured = self.__curr_pos()
        if measured is None:
            return False
        if len(measured) != len(goal_pos):
            self._logger.logw(
                f"[arm.{self._name}/stable_shape] stable pose skipped: "
                f"arm reports {len(measured)} joints but stable_position "
                f"has {len(goal_pos)}")
            return False

        if self.__stable_deadline_ns == None:
            now_ns = self._now_fn()
            self.__stable_deadline_ns = now_ns + duration_ns
        
        self.send_ctrl(
            arm_command=ArmCommand(ctrl_mode=ARM_CTRL_MODES[0], pos=goal_pos),
            grip_command=GripCommand(
                ctrl_mode=GRIP_CTRL_MODES[0],
                pos=[self.__params["grip"]["stable"]],
            ),
            target_time_ns=self.__stable_deadline_ns,
        )
        
        arrived = float(np.linalg.norm(measured - goal_pos)) < arrive_threshold
        if arrived:
            self.__stable_deadline_ns = None                  
        
        return arrived

    def hold_position(self) -> None:
        """Re-send the stable pose without a target time."""
        self.__stable_deadline_ns = None        
        goal_pos = self.__stable_pos()
        if goal_pos is None:
            return
        self.send_ctrl(
            arm_command=ArmCommand(ctrl_mode=ARM_CTRL_MODES[0], pos=goal_pos))

    def __resolve_arm_ctrl(
        self,
        command: ArmCommand | None,
        target_time_ns: int | None = None,
    ) -> ArmCommand | None:
        """Resolve one arm command without writing a ROS message.

        Args:
            command (ArmCommand | None): Arm command from the caller.
            target_time_ns (int | None): Target time in nanoseconds, passed
                to the local position cap.

        Returns:
            ArmCommand | None: Command to publish, or ``None`` when it is
            dropped.

        Raises:
            ValueError: If the command asks for EE or MIT mode.
        """
        if command is None:
            return None
        mode = self._ARM_MODE_TABLE.get(command.ctrl_mode)
        if mode is None:
            self._logger.logw(
                f"[arm.{self._name}/unsupported_mode] arm command dropped: "
                f"ctrl_mode={command.ctrl_mode!r} not in _ARM_MODE_TABLE")
            return None
        arm_params = self.__params["arm"]

        if mode == HexRosRoboArmCtrl.CTRL_MODE_JNT:
            # original pos handling, kept for reference
            if arm_params["ctrl_mod"] == "jnt":
                pos = None
                if command.pos is not None:
                    pos = np.asarray(command.pos, dtype=float).ravel()
                return ArmCommand(ctrl_mode=ARM_CTRL_MODES[0], pos=pos)

            # pos mode uses MIT interpolation locally instead of sending
            # the raw target and letting the driver ramp
            if arm_params["ctrl_mod"] == "mit":
                pos = None
                dof = 0
                if command.pos is not None:
                    pos = self.__interpolate_mit_pos(
                        command_pos=np.asarray(
                            command.pos, dtype=float).ravel(),
                        target_time_ns=target_time_ns,
                    )
                    if pos is None:
                        self._logger.logw(
                            f"[arm.{self._name}"
                            "/mit_no_start] arm command dropped: "
                            "no measured state to ramp from")
                        return None
                    dof = len(pos)
                vel = (
                    np.asarray(command.vel, dtype=float).ravel()
                    if command.vel is not None
                    else np.zeros(dof, dtype=float) if dof > 0 else None)
                eff = (
                    np.asarray(command.eff, dtype=float).ravel()
                    if command.eff is not None
                    else np.zeros(dof, dtype=float) if dof > 0 else None)
                kp = (
                    np.asarray(command.kp, dtype=float).ravel()
                    if command.kp is not None else arm_params["kp"])
                kd = (
                    np.asarray(command.kd, dtype=float).ravel()
                    if command.kd is not None else arm_params["kd"])
                return ArmCommand(
                    ctrl_mode=ARM_CTRL_MODES[2],
                    pos=pos,
                    vel=vel,
                    eff=eff,
                    kp=kp,
                    kd=kd,
                )
            return ArmCommand(ctrl_mode=ARM_CTRL_MODES[0])

        if mode == HexRosRoboArmCtrl.CTRL_MODE_EE:
            raise ValueError(
                f"arm ctrl_mode={command.ctrl_mode!r} is not supported")
        raise ValueError(
            f"arm ctrl_mode={command.ctrl_mode!r} is not supported")

    def __resolve_grip_ctrl(
        self,
        command: GripCommand | None,
    ) -> GripCommand | None:
        """Resolve one gripper command without writing a ROS message.

        Args:
            command (GripCommand | None): Gripper command from the caller.

        Returns:
            GripCommand | None: Command to publish, or ``None`` for an idle
            gripper.

        Raises:
            ValueError: If the command asks for effort mode.
        """
        if command is None:
            return None
        if command.ctrl_mode == GRIP_CTRL_MODES[1]:
            raise ValueError(
                f"grip ctrl_mode={command.ctrl_mode!r} is not supported")
        mode = self._GRIP_MODE_TABLE.get(command.ctrl_mode)
        if mode is None:
            self._logger.logw(
                f"[grip.{self._name}/unsupported_mode] grip command dropped: "
                f"ctrl_mode={command.ctrl_mode!r} not in _GRIP_MODE_TABLE")
            return None
        if mode == HexRosRoboGripCtrl.CTRL_MODE_TAU:
            raise ValueError(
                f"grip ctrl_mode={command.ctrl_mode!r} is not supported")
        pos = None
        if command.pos is not None:
            pos = np.asarray([
                self.__denormalize_grip_position(normalized_position=val)
                for val in np.asarray(command.pos, dtype=float).ravel()
            ], dtype=float)
        return GripCommand(ctrl_mode=GRIP_CTRL_MODES[0], pos=pos)

    def __publish_ctrl(
        self,
        msg: HexRosRoboManipCtrlStamped,
        arm_command: ArmCommand,
        grip_command: GripCommand | None,
        target_time_ns: int | None,
    ) -> None:
        """Write resolved commands into the ROS message and publish it.

        Limits and gravity come from the device table, not from the command.

        Args:
            msg (HexRosRoboManipCtrlStamped): Message reused across ticks.
            arm_command (ArmCommand): Resolved arm command.
            grip_command (GripCommand | None): Resolved gripper command, or
                ``None`` for an idle gripper.
            target_time_ns (int | None): Header stamp in nanoseconds.
        """
        if target_time_ns is not None:
            msg.header.stamp.sec = int(target_time_ns // time_util.NS_PER_SEC)
            msg.header.stamp.nanosec = int(
                target_time_ns % time_util.NS_PER_SEC)
        else:
            msg.header.stamp.sec = 0
            msg.header.stamp.nanosec = 0
        arm_params = self.__params["arm"]
        msg_arm_ctrl = msg.manip_ctrl.arm_ctrl
        msg_arm_ctrl.ctrl_mode = self._ARM_MODE_TABLE[arm_command.ctrl_mode]
        msg_arm_ctrl.jnt.lim_vel = array.array("d", [arm_params["lim_vel"]])
        msg_arm_ctrl.jnt.lim_acc = array.array("d", [arm_params["lim_acc"]])
        msg_arm_ctrl.jnt.pos = self.__as_array(arm_command.pos)
        msg_arm_ctrl.jnt.vel = self.__as_array(arm_command.vel)
        msg_arm_ctrl.jnt.eff = self.__as_array(arm_command.eff)
        msg_arm_ctrl.jnt.kp = self.__as_array(arm_command.kp)
        msg_arm_ctrl.jnt.kd = self.__as_array(arm_command.kd)
        msg_arm_ctrl.pose.position.x = 0.0
        msg_arm_ctrl.pose.position.y = 0.0
        msg_arm_ctrl.pose.position.z = 0.0
        msg_arm_ctrl.pose.orientation.w = 1.0
        msg_arm_ctrl.pose.orientation.x = 0.0
        msg_arm_ctrl.pose.orientation.y = 0.0
        msg_arm_ctrl.pose.orientation.z = 0.0
        grav = arm_params["grav"]
        msg_arm_ctrl.grav.x = float(grav[0])
        msg_arm_ctrl.grav.y = float(grav[1])
        msg_arm_ctrl.grav.z = float(grav[2])

        msg_grip_ctrl = msg.manip_ctrl.grip_ctrl
        msg_grip_ctrl.jnt.pos = array.array("d")
        msg_grip_ctrl.jnt.eff = array.array("d")
        msg_grip_ctrl.jnt.lim_vel = array.array("d")
        if grip_command is None:
            msg_grip_ctrl.ctrl_mode = HexRosRoboGripCtrl.CTRL_MODE_NONE
        else:
            grip_params = self.__params["grip"]
            msg_grip_ctrl.ctrl_mode = self._GRIP_MODE_TABLE[
                grip_command.ctrl_mode]
            msg_grip_ctrl.jnt.lim_vel = array.array(
                "d", [grip_params["lim_vel"]])
            msg_grip_ctrl.jnt.eff = array.array("d", [grip_params["lim_eff"]])
            msg_grip_ctrl.jnt.pos = self.__as_array(grip_command.pos)
        self.__publisher.publish(msg)

    @staticmethod
    def __as_array(values) -> array.array:
        """Return one ROS numeric field, empty when the value is absent.

        Args:
            values: Numbers to publish, or ``None``.

        Returns:
            array.array: Double array for a ROS numeric field.
        """
        if values is None:
            return array.array("d")
        return array.array(
            "d", np.asarray(values, dtype=float).ravel().tolist())

    def __interpolate_mit_pos(
        self,
        command_pos: np.ndarray,
        target_time_ns: int | None,
    ) -> list[float] | None:
        """Cap the command against the measured position of this tick.

        The increment is limited by ``__limit_mit_pos`` to ``err_limit``, so
        the command never leads the arm by more than that cap allows.

        Args:
            command_pos (np.ndarray): Target position of this step.
            target_time_ns (int | None): Target time in nanoseconds, unused
                by the cap and kept for the signature of the caller.

        Returns:
            list[float] | None: Position to publish, or ``None`` when no
            measured state is known, which drops the command.
        """
        measured = self.__curr_pos()
        if measured is None:
            return None
        limited = self.__limit_mit_pos(
            blended=command_pos,
            measured_pos=measured,
        )

        return limited.ravel().tolist()

    def __limit_mit_pos(
        self,
        blended: np.ndarray,
        measured_pos: np.ndarray,
    ) -> np.ndarray:
        """Cap how far a command may sit from the measured position.

        The allowed increment is the arm parameter ``err_limit``; a larger
        distance is scaled down to that limit.

        Args:
            blended (np.ndarray): Position the blend asks for.
            measured_pos (np.ndarray): Newest measured joint positions.

        Returns:
            np.ndarray: Position to send, at most ``err_limit`` away from
            ``measured_pos``.
        """
        
        return pos_lim(
            target=blended,
            curr=measured_pos,
            threshold=self.__params["arm"]["err_limit"],
        )

    def __to_arm_observation(
        self,
        frame: Any,
        stamp_ns: int,
    ) -> ArmObservation:
        """Convert one decoded bridge frame into an ArmObservation.

        Args:
            frame (Any): Latest frame from ``ArmTopicBridge``. Arrays are
                already detached from the ROS message.
            stamp_ns (int): Stamp of that frame.

        Returns:
            ArmObservation: Data layer observation.
        """

        arm_state = ArmState(
            arm_pos=frame.arm_pos,
            arm_vel=frame.arm_vel,
            arm_eff=frame.arm_eff,
            ee_base=frame.ee_base,
        )
        grip_state = GripState(
            grip_pos=frame.grip_pos,
            grip_vel=frame.grip_vel,
            grip_eff=frame.grip_eff,
        )
        return ArmObservation(
            stamp_ns=stamp_ns,
            arm_state=arm_state,
            grip_state=grip_state,
        )

    def __denormalize_grip_position(
        self,
        normalized_position: float,
    ) -> float:
        """Denormalise a [-1.0, 1.0] gripper target to physical joint position.

        A normalized value of 1.0 denotes fully closed, corresponding to the
        upper limit of ``lim_pos`` (``lim_pos[1]``), while -1.0 denotes fully
        open at the lower limit (``lim_pos[0]``).

        Args:
            normalized_position (float): Target value in ``[-1.0, 1.0]``.

        Returns:
            float: Physical position within ``lim_pos``.
        """
        low, high = self.__params["grip"]["lim_pos"]
        clipped = min(
            max(normalized_position, self._GRIP_NORM_RANGE[0]),
            self._GRIP_NORM_RANGE[1],
        )
        span = (
            clipped - self._GRIP_NORM_RANGE[0]
                ) / (
            self._GRIP_NORM_RANGE[1] - self._GRIP_NORM_RANGE[0]
        )
        return low + span * (high - low)

    def __stable_pos(self) -> np.ndarray | None:
        """Return the configured stable pose of this arm.

        Returns:
            np.ndarray | None: Joint positions in radians, ``None`` when the
            device table declares no stable pose.
        """
        goal = self.__params["arm"]["stable_position"]
        if goal is None:
            self._logger.logw(
                f"[arm.{self._name}/stable_not_ready] stable pose skipped: "
                "stable_position is missing from the device table")
            return None
        return np.asarray(goal, dtype=np.float64).ravel()

    def __curr_pos(self) -> np.ndarray | None:
        """Return the joint position used as the current state.

        Returns:
            np.ndarray | None: Joint positions in radians, ``None`` before the
            first state message.
        """
        states = self.__last_states
        if states is None or states.arm_state is None:
            return None
        return states.arm_state.arm_pos.copy()

    def __get_last_states(self) -> tuple[int, Any] | None:
        """Return the newest bridge sample as ``(stamp_ns, frame)``.

        The pair matches the old queue item. One call copies one frame; the
        caller keeps that pair in a local so later reads in the same call do
        not observe a newer message.

        Returns:
            tuple[int, Any] | None: Stamp and decoded frame, or None before
            the first message or before the bridge exists.
        """
        bridge = self.__state_bridge
        if bridge is None:
            return None
        return bridge.get_last_states()

    @staticmethod
    def __stamp_ns(stamp: Any) -> int:
        """Turn a ROS header stamp into integer nanoseconds.

        Args:
            stamp (Any): ``builtin_interfaces/Time`` structure.

        Returns:
            int: Time in nanoseconds.
        """
        return time_util.stamp_to_ns(stamp)


