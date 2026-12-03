################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-11-24
################################################################
"""Hex arm device communicating via ROS manipulation topics."""

from __future__ import annotations

import array
import bisect
from collections import deque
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
from ..utils.math_util.interpolation import pos_lim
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
    SUBSCRIBER_SPECS = {
        _KEY_STATE: (HexRosRoboManipStateStamped, "on_states"),
    }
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

    @staticmethod
    def __copy_arm(
            observation: ArmObservation) -> ArmObservation:
        """Copy one arm observation so no array is shared with the cache.

        Args:
            observation (ArmObservation): Observation returned earlier.

        Returns:
            ArmObservation: Copy carrying its own arrays.
        """
        arm = observation.arm_state
        grip = observation.grip_state
        return ArmObservation(
            stamp_ns=observation.stamp_ns,
            arm_state=None if arm is None else ArmState(
                arm_pos=arm.arm_pos.copy(),
                arm_vel=arm.arm_vel.copy(),
                arm_eff=arm.arm_eff.copy(),
                ee_base=arm.ee_base),
            grip_state=None if grip is None else GripState(
                grip_pos=grip.grip_pos.copy(),
                grip_vel=grip.grip_vel.copy(),
                grip_eff=grip.grip_eff.copy()))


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
            ValueError: If required base configuration is invalid.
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
        self.__queue: deque[tuple[int, HexRosRoboManipStateStamped]] = (
            deque(maxlen=DEFAULT_QUEUE_CAPACITY)
        )
        self.__cached: tuple[int, ArmObservation] | None = None
        self.__last_target: tuple[int, np.ndarray] | None = None
        self.__current_states: HexRosRoboManipStateStamped | None = None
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

    def on_states(self, message: HexRosRoboManipStateStamped) -> None:
        """Enqueue one raw state message maintaining monotonic timestamp order.

        Args:
            message (HexRosRoboManipStateStamped): State message from robot.
        """
        ts_ns = self.__stamp_ns(stamp=message.header.stamp)
        item = (ts_ns, message)
        self.__current_states = item

        if not self.__queue or ts_ns >= self.__queue[-1][0]:
            self.__queue.append(item)
            return
        timestamps = [stored[0] for stored in self.__queue]
        index = bisect.bisect_right(timestamps, ts_ns)
        self.__queue.insert(index, item)

    def get_obs(self, drain: bool = True) -> ArmObservation | None:
        """Decode and package the latest arm and gripper observation.

        Args:
            drain (bool): When True, retrieves the latest state and clears
                the internal queue; otherwise retains queue contents.

        Returns:
            ArmObservation | None: Latest observation with isolated array
            clones, or None if the queue is empty.
        """
        try:
            if not self.__queue:
                return None
            stamp_ns, message = self.__queue[-1]
            if drain:
                self.__queue.clear()
        except IndexError:
            return None
        cached = self.__cached
        if cached is not None and cached[0] == stamp_ns:
            return self.__copy_arm(observation=cached[1])
        observation = self.__to_arm_observation(message=message)
        self.__cached = (stamp_ns, observation)
        return self.__copy_arm(observation=observation)

    def stop(self) -> None:
        """Release resources owned by this device.

        Drops the state queue, the cached observation, the last MIT target
        and the current state reference, so no ROS message buffer or numpy
        array is held after shutdown.
        """
        self.__queue.clear()
        self.__cached = None
        self.__last_target = None
        self.__current_states = None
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
            arm_command (ArmCommand): Arm joint or Cartesian target.
            grip_command (GripCommand | None): Gripper position or effort.
            target_time_ns (int | None): Target time in nanoseconds.

        Raises:
            ValueError: If ``arm_command`` is None.
        """
        if arm_command is None:
            raise ValueError(
                f"arm {self._name!r}: arm_command cannot be None")

        # update last
        target = np.asarray(arm_command.pos, dtype=float).ravel()
        
        if self.__last_target is None:
            if not self.__current_states:
                self._logger.logw(
                    f"[arm.{self._name}/send_ctrl] arm command dropped: "
                    "no state to ramp from")
                return None
            stamp_ns, message = self.__current_states
            self.__last_target = (
                stamp_ns,
                np.asarray(
                    message.manip_state.arm_state.jnt.position,
                    dtype=float
                ).ravel()
            )
            
        if (float(np.linalg.norm(np.abs(target - self.__last_target[1]))) < 0.05):
            self.__last_target = (self._now_fn(), target.copy())
            
        # every command is written into one message held by this device, so
        # a tick does not allocate a message tree; the publisher copies the
        # content out inside publish, so writing it again is safe
        msg = self.__ctrl_msg
        if msg is None:
            msg = HexRosRoboManipCtrlStamped()
            self.__ctrl_msg = msg
        if target_time_ns is not None:
            msg.header.stamp.sec = int(target_time_ns // 1_000_000_000)
            msg.header.stamp.nanosec = int(target_time_ns % 1_000_000_000)
        else:
            msg.header.stamp.sec = 0
            msg.header.stamp.nanosec = 0
        if not self.__build_arm_ctrl(
                command=arm_command,
                target_time_ns=target_time_ns,
        ):
            return
        self.__build_grip_ctrl(command=grip_command)
        self.__publisher.publish(msg)

    def move_to_stable(
        self,
        duration_ns: int,
        arrive_threshold: float,
    ) -> bool:
        """Send the stable pose as a ramp of the given duration.

        The pose is re-sent on every call with a horizon that starts now, so
        the driver keeps ramping towards one fixed goal and this device keeps
        no per segment state.

        Args:
            duration_ns (int): Length of the ramp, in nanoseconds.
            arrive_threshold (float): Largest per joint distance to the stable
                pose that still counts as arrived, in radians.

        Returns:
            bool: ``True`` when every joint is within ``arrive_threshold``.
        """
        goal_pos = self.__stable_pos()
        if goal_pos is None:
            return True
        measured = self.__measured_pos()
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
            self.__last_target = (now_ns, measured.copy())
        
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

    def __build_arm_ctrl(
        self,
        command: ArmCommand | None,
        target_time_ns: int | None = None,
    ) -> bool:
        """Write the arm part of the command into the held message.

        The fields of a command depend on its mode, and the message is kept
        between ticks, so every field a mode may set is cleared first; a
        value left from the previous tick would otherwise travel again.

        Args:
            command (ArmCommand | None): Arm command to write.
            target_time_ns (int | None): Target time in nanoseconds for MIT.

        Returns:
            bool: ``True`` when the arm part was written, ``False`` when the
            command was dropped.
        """
        if command is None:
            return False
        mode = self._ARM_MODE_TABLE.get(command.ctrl_mode)
        if mode is None:
            self._logger.logw(
                f"[arm.{self._name}/unsupported_mode] arm command dropped: "
                f"ctrl_mode={command.ctrl_mode!r} not in _ARM_MODE_TABLE")
            return False
        arm_params = self.__params["arm"]

        msg_arm_ctrl = self.__ctrl_msg.manip_ctrl.arm_ctrl
        msg_arm_ctrl.ctrl_mode = mode
        msg_arm_ctrl.jnt.lim_vel = array.array("d", [arm_params["lim_vel"]])
        msg_arm_ctrl.jnt.lim_acc = array.array("d", [arm_params["lim_acc"]])
        msg_arm_ctrl.jnt.pos = array.array("d")
        msg_arm_ctrl.jnt.vel = array.array("d")
        msg_arm_ctrl.jnt.eff = array.array("d")
        msg_arm_ctrl.jnt.kp = array.array("d")
        msg_arm_ctrl.jnt.kd = array.array("d")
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

        if mode == HexRosRoboArmCtrl.CTRL_MODE_JNT:
            # # original pos handling, kept for reference
            # if command.pos is not None:
            #     msg_arm_ctrl.jnt.pos = np.asarray(
            #         command.pos, dtype=float).ravel().tolist()

            # pos mode uses MIT interpolation locally instead of sending
            # the raw target and letting the driver ramp
            msg_arm_ctrl.ctrl_mode = HexRosRoboArmCtrl.CTRL_MODE_MIT
            dof = 0
            if command.pos is not None:
                pos_arr = np.asarray(command.pos, dtype=float).ravel()
                pos = self.__interpolate_mit_pos(
                    command_pos=pos_arr,
                    target_time_ns=target_time_ns,
                )
                if pos is None:
                    self._logger.logw(
                        f"[arm.{self._name}/mit_no_start] arm command dropped: "
                        "no measured state to ramp from")
                    return False

                msg_arm_ctrl.jnt.pos = array.array("d", pos)
                dof = len(pos)
            if command.vel is not None:
                msg_arm_ctrl.jnt.vel = array.array(
                    "d", np.asarray(command.vel, dtype=float).ravel().tolist())
            elif dof > 0:
                msg_arm_ctrl.jnt.vel = array.array("d", [0.0] * dof)
            if command.eff is not None:
                msg_arm_ctrl.jnt.eff = array.array(
                    "d", np.asarray(command.eff, dtype=float).ravel().tolist())
            elif dof > 0:
                msg_arm_ctrl.jnt.eff = array.array("d", [0.0] * dof)
            kp = (
                np.asarray(command.kp, dtype=float).ravel().tolist()
                if command.kp is not None else arm_params["kp"]
            )
            kd = (
                np.asarray(command.kd, dtype=float).ravel().tolist()
                if command.kd is not None else arm_params["kd"]
            )
            if kp is not None:
                msg_arm_ctrl.jnt.kp = array.array("d", kp)
            if kd is not None:
                msg_arm_ctrl.jnt.kd = array.array("d", kd)

        elif mode == HexRosRoboArmCtrl.CTRL_MODE_EE:
            if command.pose is not None:
                pose = command.pose
                msg_arm_ctrl.pose.position.x = float(pose.position.x)
                msg_arm_ctrl.pose.position.y = float(pose.position.y)
                msg_arm_ctrl.pose.position.z = float(pose.position.z)
                msg_arm_ctrl.pose.orientation.w = float(pose.orientation.w)
                msg_arm_ctrl.pose.orientation.x = float(pose.orientation.x)
                msg_arm_ctrl.pose.orientation.y = float(pose.orientation.y)
                msg_arm_ctrl.pose.orientation.z = float(pose.orientation.z)
        elif mode == HexRosRoboArmCtrl.CTRL_MODE_MIT:
            dof = 0
            if command.pos is not None:
                pos_arr = np.asarray(command.pos, dtype=float).ravel()
                pos = self.__interpolate_mit_pos(
                    command_pos=pos_arr,
                    target_time_ns=target_time_ns,
                )
                if pos is None:
                    self._logger.logw(
                        f"[arm.{self._name}/mit_no_start] arm command dropped: "
                        "no measured state to ramp from")
                    return False

                msg_arm_ctrl.jnt.pos = array.array("d", pos)
                dof = len(pos)
            if command.vel is not None:
                msg_arm_ctrl.jnt.vel = array.array(
                    "d", np.asarray(command.vel, dtype=float).ravel().tolist())
            elif dof > 0:
                msg_arm_ctrl.jnt.vel = array.array("d", [0.0] * dof)
            if command.eff is not None:
                msg_arm_ctrl.jnt.eff = array.array(
                    "d", np.asarray(command.eff, dtype=float).ravel().tolist())
            elif dof > 0:
                msg_arm_ctrl.jnt.eff = array.array("d", [0.0] * dof)
            kp = (
                np.asarray(command.kp, dtype=float).ravel().tolist()
                if command.kp is not None else arm_params["kp"]
            )
            kd = (
                np.asarray(command.kd, dtype=float).ravel().tolist()
                if command.kd is not None else arm_params["kd"]
            )
            if kp is not None:
                msg_arm_ctrl.jnt.kp = array.array("d", kp)
            if kd is not None:
                msg_arm_ctrl.jnt.kd = array.array("d", kd)

        return True

    def __interpolate_mit_pos(
        self,
        command_pos: np.ndarray,
        target_time_ns: int | None,
    ) -> list[float] | None:
        """Cap the command against the measured position of this tick.

        The increment is limited to ``err_limit``, relaxed by ``lim_vel``
        once the measurement is old enough that a larger step is
        legitimate, so the command never leads the arm by more than the arm
        can follow.

        Args:
            command_pos (np.ndarray): Target position of this step.
            target_time_ns (int | None): Target time in nanoseconds, unused
                by the cap and kept for the signature of the caller.

        Returns:
            list[float] | None: Position to publish, or ``None`` when no
            measured state is known, which drops the command.
        """
        measured = self.__current_states
        if measured is None:
            return None
        measured_stamp_ns, measured_message = measured
        limited = self.__limit_mit_pos(
            blended=command_pos,
            measured_pos=np.asarray(
                measured_message.manip_state.arm_state.jnt.position,
                dtype=float).ravel(),
            travel_ns=self._now_fn() - measured_stamp_ns,
        )

        return limited.ravel().tolist()

    def __limit_mit_pos(
        self,
        blended: np.ndarray,
        measured_pos: np.ndarray,
        travel_ns: int,
    ) -> np.ndarray:
        """Cap how far a command may sit from the measured position.

        The cap is the validated constant, relaxed by ``lim_vel`` once the
        measurement is old enough that a larger step is legitimate. It never
        drops below the constant, so the stiffness of MIT mode is kept.

        Args:
            blended (np.ndarray): Position the blend asks for.
            measured_pos (np.ndarray): Newest measured joint positions.
            travel_ns (int): Time since that measurement, in nanoseconds.

        Returns:
            np.ndarray: Position to send, at most ``err_limit`` away from
            ``measured_pos``.
        """
        err_limit = max(
            self.__params["arm"]["err_limit"],
            self.__params["arm"]["lim_vel"]
            * max(travel_ns, 0) / 1_000_000_000,
        )
        return pos_lim(
            target=blended,
            curr=measured_pos,
            threshold=err_limit,
        )

    def __build_grip_ctrl(
        self,
        command: GripCommand | None,
    ) -> None:
        """Write the gripper part of the command into the held message.

        The fields depend on the mode of the command, and the message is kept
        between ticks, so every field is cleared first; a position left from
        the previous tick would otherwise stay in a command that only asks for
        an effort.

        Args:
            command (GripCommand | None): Gripper command to write, ``None``
                to publish an idle gripper.
        """
        msg_grip_ctrl = self.__ctrl_msg.manip_ctrl.grip_ctrl
        msg_grip_ctrl.jnt.pos = array.array("d")
        msg_grip_ctrl.jnt.eff = array.array("d")
        msg_grip_ctrl.jnt.lim_vel = array.array("d")
        if command is None:
            msg_grip_ctrl.ctrl_mode = HexRosRoboGripCtrl.CTRL_MODE_NONE
            return
        mode = self._GRIP_MODE_TABLE.get(command.ctrl_mode)
        if mode is None:
            self._logger.logw(
                f"[grip.{self._name}/unsupported_mode] grip command dropped: "
                f"ctrl_mode={command.ctrl_mode!r} not in _GRIP_MODE_TABLE")
            msg_grip_ctrl.ctrl_mode = HexRosRoboGripCtrl.CTRL_MODE_NONE
            return
        grip_params = self.__params["grip"]
        msg_grip_ctrl.ctrl_mode = mode
        msg_grip_ctrl.jnt.lim_vel = array.array("d", [grip_params["lim_vel"]])
        if mode == HexRosRoboGripCtrl.CTRL_MODE_JNT:
            msg_grip_ctrl.jnt.eff = array.array("d", [grip_params["lim_eff"]])
            if command.pos is not None:
                msg_grip_ctrl.jnt.pos = array.array("d", [
                    self.__denormalize_grip_position(normalized_position=val)
                    for val in np.asarray(command.pos, dtype=float).ravel()
                ])
        elif mode == HexRosRoboGripCtrl.CTRL_MODE_TAU:
            if command.eff is not None:
                msg_grip_ctrl.jnt.eff = array.array(
                    "d", np.asarray(command.eff, dtype=float).ravel().tolist())

    def __to_arm_observation(
        self,
        message: HexRosRoboManipStateStamped,
    ) -> ArmObservation:
        """Convert a ROS manipulation state message into an ArmObservation.

        Args:
            message (HexRosRoboManipStateStamped): Incoming ROS state message.

        Returns:
            ArmObservation: Data layer observation with cloned arrays.
        """
        manip_state = message.manip_state
        arm_state_msg = manip_state.arm_state
        grip_state_msg = manip_state.grip_state

        arm_jnt = arm_state_msg.jnt
        arm_pose = arm_state_msg.pose

        arm_state = ArmState(
            arm_pos=np.array(arm_jnt.position, dtype=np.float64, copy=True),
            arm_vel=np.array(arm_jnt.velocity, dtype=np.float64, copy=True),
            arm_eff=np.array(arm_jnt.effort, dtype=np.float64, copy=True),
            ee_base=Pose(
                position=Vector3(
                    x=float(arm_pose.position.x),
                    y=float(arm_pose.position.y),
                    z=float(arm_pose.position.z),
                ),
                orientation=Quaternion(
                    w=float(arm_pose.orientation.w),
                    x=float(arm_pose.orientation.x),
                    y=float(arm_pose.orientation.y),
                    z=float(arm_pose.orientation.z),
                ),
            ),
        )

        grip_jnt = grip_state_msg.jnt
        grip_state = GripState(
            grip_pos=np.array(grip_jnt.position, dtype=np.float64, copy=True),
            grip_vel=np.array(grip_jnt.velocity, dtype=np.float64, copy=True),
            grip_eff=np.array(grip_jnt.effort, dtype=np.float64, copy=True),
        )

        return ArmObservation(
            stamp_ns=self.__stamp_ns(stamp=message.header.stamp),
            arm_state=arm_state,
            grip_state=grip_state,
        )

    def __denormalize_grip_position(
        self,
        normalized_position: float,
    ) -> float:
        """Denormalise a [-1.0, 1.0] gripper target to physical joint position.

        A normalized value of 1.0 denotes fully closed, corresponding to the
        upper limit of ``grip_limit`` (grip_limit[1]), while -1.0 denotes
        fully open at the lower limit (grip_limit[0]).

        Args:
            normalized_position (float): Target value in ``[-1.0, 1.0]``.

        Returns:
            float: Physical position within ``grip_limit``.
        """
        low, high = self.__params["grip"]["lim_pos"]
        clipped = min(
            max(normalized_position, self._GRIP_NORM_RANGE[0]),
            self._GRIP_NORM_RANGE[1],
        )
        span = (clipped - self._GRIP_NORM_RANGE[0]) / (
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

    def __measured_pos(self) -> np.ndarray | None:
        """Return the newest measured joint positions.

        Returns:
            np.ndarray | None: Joint positions in radians, ``None`` before the
            first state message.
        """
        if self.__current_states is None:
            return None
        return np.asarray(
            self.__current_states[1].manip_state.arm_state.jnt.position,
            dtype=np.float64).ravel().copy()

    @staticmethod
    def __stamp_ns(stamp: Any) -> int:
        """Turn a ROS header stamp into integer nanoseconds.

        Args:
            stamp: ``builtin_interfaces/Time`` structure.

        Returns:
            int: Time in nanoseconds.
        """
        return int(stamp.sec) * 1_000_000_000 + int(stamp.nanosec)


