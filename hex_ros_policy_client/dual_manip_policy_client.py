################################################################
# Copyright 2026 Dong Zhaorui. All rights reserved.
# Author: Dong Zhaorui 847235539@qq.com
# Date  : 2026-11-18
################################################################

from __future__ import annotations

import threading
from typing import Any

from .core.dual_manip_robot import DualManipRobot
from .core.state_machine import StateMachine
from .process.action.action_window_query import (
    ActionWindowQuery,
    WindowQueryParam,
)
from .process.observation.primary_observation_assembly import (
    PrimaryAssemblyParam,
    PrimaryObservationAssembly,
)
from .protocol.policy_middleware import PolicyMiddleware
from .protocol.proto_helper import (
    build_inference_frame,
    build_observation_frame,
    decode_action_chunk,
)
from .utils import DataInterface
from .utils.common_util.csv_recorder import CsvRecorder

class DualManipPolicyClient:
    """Policy client for dual manipulator robots with cameras.

    The node owns the main loop and a state machine. Every other object is a
    collaborator built on start: the robot, the observation assembler, the
    action process and the transport. Nothing below the node knows about
    states.
    """

    # Constants
    __NS_PER_MS = 1_000_000
    __NS_PER_S = 1_000_000_000

    __STATE_INIT = "INIT"
    __STATE_RETURN_TO_STABLE = "RETURN_TO_STABLE"
    __STATE_WAITING = "WAITING"
    __STATE_RUNNING = "RUNNING"
    __STATE_EXIT = "EXIT"

    __REASON_EXIT = "exit"
    __REASON_INIT_TIMEOUT = "init_timeout"
    __REASON_KEYBOARD_EXIT = "keyboard_exit"

    __KEY_ROLES = ("return_stable", "start", "exit")
    __DEVICE_STALE_FACTOR = 5

    __MIDDLEWARE_QUEUE_MAX = 100

    __STATE_NAMES = (
        __STATE_INIT,
        __STATE_RETURN_TO_STABLE,
        __STATE_WAITING,
        __STATE_RUNNING,
        __STATE_EXIT,
    )

    __TRANSITIONS = (
        (__STATE_INIT, __STATE_RETURN_TO_STABLE),
        (__STATE_INIT, __STATE_EXIT),
        (__STATE_RETURN_TO_STABLE, __STATE_WAITING),
        (__STATE_RETURN_TO_STABLE, __STATE_EXIT),
        (__STATE_WAITING, __STATE_RUNNING),
        (__STATE_WAITING, __STATE_EXIT),
        (__STATE_RUNNING, __STATE_RETURN_TO_STABLE),
        (__STATE_RUNNING, __STATE_EXIT),
    )

    def __init__(self) -> None:
        """Build collaborators that do not need the device table.

        The two assemblers are built on start instead, because they need the
        device names the table declares. A failure here propagates, so nothing
        is left half built.

        Raises:
            ValueError: If a keyboard key is not one lowercase letter, or if
                two keys share the same letter.
        """
        self.__ros_interface = DataInterface(name="dual_manip_policy_client")
        self.__logger = self.__ros_interface.getlogger()
        self.__params = self.__ros_interface.get_client_param()

        self.__state_machine = StateMachine(
            initial_state=self.__STATE_INIT,
            logger=self.__logger,
        )
        self.__policy_middleware = PolicyMiddleware(
            observation_topic=self.__params["observation_topic"],
            action_topic=self.__params["action_topic"],
            inference_topic=self.__params["inference_topic"],
            capacity=self.__MIDDLEWARE_QUEUE_MAX,
            logger=self.__logger,
        )
        self.__robot = DualManipRobot(
            device_path=self.__params["device_path"],
            logger=self.__logger,
            create_subscription=self.__ros_interface.create_subscription,
            create_publisher=self.__ros_interface.create_publisher,
            now_fn=self.get_now_timestamp,
        )

        self.__observation: PrimaryObservationAssembly | None = None
        self.__action_process: ActionWindowQuery | None = None
        self.__recorder: CsvRecorder | None = None

        # current device samples, protected by __obs_lock
        self.__current_obs: dict = {"camera": {}, "arm": {}}
        self.__obs_lock = threading.Lock()

        # keyboard events of this tick, protected by __key_lock
        self.__key_events: dict[str, bool] = {
            role: False for role in self.__KEY_ROLES
        }
        self.__key_state: dict[str, bool] = {}
        self.__keyboard_seen = False
        self.__key_lock = threading.Lock()

        # state timing, protected by __state_lock
        self.__state_since_ns = 0
        self.__current_timestamp = 0
        self.__last_state = self.__STATE_INIT
        self.__return_stable_requested = False
        self.__stale_source_warned = False
        self.__ready_prompted = False
        self.__last_target = None
        self.__state_lock = threading.Lock()

        self.__shutdown_done = False
        self.__exit_reason = ""
        self.__read_scalars()

    def start(self) -> None:
        """Start the robot, build the assemblers and register the states.

        A failure inside the block releases what was already started and
        leaves the node unstarted, so the loop never runs over half built
        collaborators. The call is idempotent: a second call returns when
        the assemblers were already built.

        Raises:
            ValueError: If the device table declares no camera.
        """
        if self.__observation is not None:
            return

        try:
            self.__robot.start()

            arm_names = self.__robot.get_arm_name()
            camera_names = self.__robot.get_camera_name()

            if not camera_names:
                raise ValueError(
                    "device table declares no camera, "
                    "so no frame can be anchored")

            camera_skew_ns = int(
                self.__params["camera_skew_ms"] * self.__NS_PER_MS)
            anchor_tolerance_ns = int(
                self.__params["anchor_tolerance_ms"] * self.__NS_PER_MS)

            self.__observation = PrimaryObservationAssembly(
                params=PrimaryAssemblyParam(
                    now_fn=lambda: self.__current_timestamp,
                    logger=self.__logger,
                    primary_camera=camera_names[0],
                    camera_skew_ns=camera_skew_ns,
                ))

            self.__action_process = ActionWindowQuery(
                params=WindowQueryParam(
                    arm_names=arm_names,
                    now_fn=lambda: self.__current_timestamp,
                    anchor_tolerance_ns=anchor_tolerance_ns,
                    logger=self.__logger,
                ))
            self.__recorder = self.__build_recorder()

            for name in self.__STATE_NAMES:
                callback = getattr(self, f"_DualManipPolicyClient__{name.lower()}_behavior")
                self.__state_machine.register_state(
                    name=name, callback=callback)

            for source, target in self.__TRANSITIONS:
                self.__state_machine.register_transition(
                    source=source, target=target)

            self.__policy_middleware.start()

            with self.__state_lock:
                self.__state_since_ns = self.get_now_timestamp()
                self.__last_state = self.__state_machine.state

            self.__logger.logi(
                f"components built, collecting sources "
                f"in state {self.__state_machine.state}")

        except Exception as error:  # noqa: BLE001
            self.__logger.logw(
                f"node cannot start: collaborator assembly failed: {error}")
            self.__exit_reason = self.__REASON_EXIT
            self.shutdown()

    def run(self) -> None:
        """Drive the loop until the node reaches EXIT.

        Returns:
            None: This method blocks until the state machine reaches EXIT.
        """
        while self.__ros_interface.ok():
            self.__step()
            self.__state_machine.step()

            if self.__state_machine.state == self.__STATE_EXIT:
                break

            self.__ros_interface.sleep()

    def request_exit(self, reason: str) -> None:
        """Ask for the terminal state without releasing anything.

        Only records the reason and leaves a deferred transition, so this is
        safe to call from a callback thread.

        Args:
            reason (str): Reason kept for the log line of the exit.
        """
        self.__exit_reason = reason
        if self.__state_machine.state == self.__STATE_EXIT:
            return

        self.__state_machine.transition_to(self.__STATE_EXIT)

    def shutdown(self) -> None:
        """Release every resource once.

        The order is fixed: robot first, then transport, then interface.
        Each step is isolated so a failure in one does not skip the others.
        """
        if self.__shutdown_done:
            return
        self.__shutdown_done = True

        self.__end_recording()
        try:
            self.__robot.stop()
        except Exception as error:  # noqa: BLE001
            self.__logger.logw(f"robot shutdown failed: {error}")

        try:
            self.__policy_middleware.close()
        except Exception as error:  # noqa: BLE001
            self.__logger.logw(f"middleware shutdown failed: {error}")

        try:
            self.__ros_interface.shutdown()
        except Exception as error:  # noqa: BLE001
            self.__logger.logw(f"interface shutdown failed: {error}")

    def get_now_timestamp(self) -> int:
        """Return the current clock of the node.

        Returns:
            int: Current time in nanoseconds.
        """
        stamp = self.__ros_interface.get_nowstamp()
        return int(stamp.sec) * self.__NS_PER_S + int(stamp.nanosec)

    def __read_scalars(self) -> None:
        """Convert time limits and decimation once, at construction.

        Raises:
            ValueError: If a keyboard key is not one lowercase letter, or if
                two keys share the same letter.
        """
        self.__init_timeout_ns = int(
            self.__params["init_timeout_s"] * self.__NS_PER_S)
        self.__stable_duration_ns = int(
            self.__params["stable_duration_s"] * self.__NS_PER_S)
        self.__arrive_threshold = float(self.__params["arrive_threshold"])
        self.__episode_ns = int(self.__params["max_episode_s"] * self.__NS_PER_S)
        self.__freshness_ns = int(
            self.__params["data_freshness_ms"] * self.__NS_PER_MS)

        rate = float(self.__params["rate_obs_pub"])
        control_rate = float(self.__params["rate_ros"])
        keyboard_rate = float(self.__params["rate_keyboard"])
        rtc_rate = float(self.__params["rate_rtc"])
        write_rate = float(self.__params["rate_csv_write"])
        obs_decim = max(1, int(round(control_rate / rate)))
        self.__rate_param = {
            "obs": {"cnt": 0, "decim": obs_decim},
            "keyboard": {
                "cnt": 0,
                "decim": max(1, int(round(control_rate / keyboard_rate)))},
            "rtc": {
                "cnt": 0,
                "decim": max(1, int(round(control_rate / rtc_rate)))},
            "csv": {
                "cnt": 0,
                "decim": (
                    0 if write_rate <= 0
                    else max(1, int(round(control_rate / write_rate))))},
        }

        keys = {}
        for role in self.__KEY_ROLES:
            letter = str(self.__params[f"key_{role}"])
            if (len(letter) != 1 or not letter.isascii()
                    or not letter.isalpha() or not letter.islower()):
                raise ValueError(
                    f"key_{role} must be one lowercase letter, "
                    f"got {letter!r}")
            keys[role] = f"key_{letter}"

        if len(set(keys.values())) != len(keys):
            raise ValueError(
                f"the keyboard keys must differ, "
                f"got {sorted(keys.values())}")

        self.__keys = keys

    def __init_behavior(self) -> None:
        """Wait for every device, then for the operator to accept the robot.

        The timeout covers device arrival only. Once devices reported, the
        node waits for the return_stable key without a deadline.
        """
        self.__note_state_entry()

        # keep the request if the operator pressed before devices were ready
        if self.__key_events.get("return_stable"):
            self.__return_stable_requested = True

        # wait until every device and the keyboard reported
        if not (self.__devices_ready() and self.__keyboard_seen):
            if self.__elapsed_ns() >= self.__init_timeout_ns:
                self.__logger.logw(
                    f"sources did not report within "
                    f"{self.__params['init_timeout_s']}s, "
                    f"devices_ready={self.__devices_ready()}, "
                    f"keyboard_ready={self.__keyboard_seen}")
                self.request_exit(reason=self.__REASON_INIT_TIMEOUT)

            return

        # prompt once
        if not self.__ready_prompted:
            self.__ready_prompted = True
            self.__logger.logi(
                f"sources ready, press "
                f"{self.__keys['return_stable']} to accept the robot")

        # execute the deferred request
        if self.__return_stable_requested:
            self.__return_stable_requested = False
            self.__state_machine.transition_to(self.__STATE_RETURN_TO_STABLE)

            self.__logger.logi(
                f"robot accepted: "
                f"key {self.__keys['return_stable']} went down")

    def __return_to_stable_behavior(self) -> None:
        """Ramp every arm to its stable pose and wait for the arrival."""
        self.__note_state_entry()

        arrived = self.__robot.move_to_stable(
            duration_ns=self.__stable_duration_ns,
            arrive_threshold=self.__arrive_threshold,
        )

        if arrived or self.__elapsed_ns() >= self.__stable_duration_ns:
            self.__state_machine.transition_to(self.__STATE_WAITING)

    def __waiting_behavior(self) -> None:
        """Hold the stable pose until the operator starts the task."""
        self.__note_state_entry()

        self.__robot.hold_position()

        if self.__key_events.get("start"):
            self.__begin_recording()
            self.__state_machine.transition_to(self.__STATE_RUNNING)

            self.__logger.logi(
                f"task started: "
                f"key {self.__keys['start']} went down")

    def __running_behavior(self) -> None:
        """Drain chunks, check safety, and dispatch targets to the robot."""
        self.__note_state_entry()

        # drain queued action chunks to the action process
        self.__drain_chunks()

        # check return_stable key: operator ends the task
        if self.__key_events.get("return_stable"):
            self.__clear_episode()
            self.__state_machine.transition_to(self.__STATE_RETURN_TO_STABLE)

            self.__logger.logi(
                f"back to stable: "
                f"key {self.__keys['return_stable']} went down")
            return

        # check device staleness: a source stopped delivering
        now_ns = self.__current_timestamp
        source_limit_ns = self.__freshness_ns * self.__DEVICE_STALE_FACTOR
        stale_name, stale_age_ns = self.__stale_source(now_ns=now_ns)

        if stale_age_ns > source_limit_ns:
            if not self.__stale_source_warned:
                self.__stale_source_warned = True
                self.__logger.logw(
                    f"Timestamp expired : {stale_name} has no sample for "
                    f"{stale_age_ns / self.__NS_PER_MS:.1f}ms, limit "
                    f"{source_limit_ns / self.__NS_PER_MS:.1f}ms")

            # self.__clear_episode()
            # self.__state_machine.transition_to(STATE_RETURN_TO_STABLE)
            return

        self.__stale_source_warned = False

        # get target and dispatch
        action_process = self.__action_process
        if action_process is None:
            return

        # the target advances at the rtc rate, the command repeats every tick
        if self.__rate_due("rtc"):
            target = action_process.get_target()
            if target is not None:
                self.__last_target = target
                recorder = self.__recorder
                if recorder is not None:
                    recorder.write_weighted(
                        stamp_ns=self.__current_timestamp, target=target)

        target = self.__last_target
        if target is None:
            return

        self.__robot.send_ctrl(target=target)

        # check episode timeout: 0 means disabled
        if (self.__episode_ns > 0
                and self.__elapsed_ns() >= self.__episode_ns):
            self.__clear_episode()
            self.__state_machine.transition_to(self.__STATE_RETURN_TO_STABLE)

            self.__logger.logw(
                f"back to stable: "
                f"task ran {self.__params['max_episode_s']}s")

    def __exit_behavior(self) -> None:
        """Release every resource once the terminal state is entered."""
        self.__note_state_entry()
        self.__clear_episode()
        self.shutdown()

    def __clear_episode(self) -> None:
        """Drop what an episode accumulated so the next one starts clean."""
        self.__end_recording()
        if self.__action_process is not None:
            self.__action_process.reset()
        if self.__observation is not None:
            self.__observation.reset()

        with self.__state_lock:
            self.__stale_source_warned = False

        self.__last_target = None
        self.__policy_middleware.clear_chunk()

    def __drain_chunks(self) -> None:
        """Take every queued chunk and hand the valid ones to the action
        process.

        The whole queue is handed over on every tick, not just the newest
        frame: the chunks of one link overlap in time, so the action window
        blends across them and dropping the older ones would lose that
        overlap. Chunks arriving before the first observation is published
        are held back, because the action process needs an anchor and none
        exists yet.
        """
        frames = self.__policy_middleware.request_chunk()
        if not frames:
            return

        action_process = self.__action_process
        if action_process is None:
            return

        for frame in frames:
            try:
                chunk = decode_action_chunk(frame=frame)
            except ValueError as error:
                self.__logger.logw(
                    f"chunk skipped: decode failed: {error}")
                continue

            if action_process.push_chunk(chunk=chunk):
                self.__write_action(chunk=chunk)

    def __publish_observation(self) -> None:
        """Push the newest observation and publish the assembled frame."""
        observation = self.__observation
        action_process = self.__action_process
        if observation is None or action_process is None:
            return

        with self.__obs_lock:
            current_obs = self.__current_obs

        observation.push_obs(observation=current_obs)
        frame = observation.get_obs()
        if frame is None:
            self.__logger.logw(
                "frame skipped: assembly returned no frame")
            return

        wire = build_observation_frame(observation=frame)
        if self.__policy_middleware.pub_obs(frame=wire):
            action_process.push_obs(observation=frame)
            recorder = self.__recorder
            if recorder is not None:
                recorder.write_obs(
                    frame=frame,
                    inference_enabled=(
                        self.__state_machine.state == self.__STATE_RUNNING),
                )

    def __stale_source(self, now_ns: int) -> tuple[str, int]:
        """Return the stalest device and the age of its newest sample.

        Args:
            now_ns (int): Time of this tick, in nanoseconds.

        Returns:
            tuple[str, int]: Device name and age in nanoseconds;
            ``("", 0)`` when nothing is known.
        """
        worst_name = ""
        worst_age_ns = 0

        with self.__obs_lock:
            current_obs = self.__current_obs

        for samples in current_obs.values():
            for name, sample in (samples or {}).items():
                stamp_ns = self.__sample_stamp(sample=sample)
                if stamp_ns is None:
                    continue

                age_ns = now_ns - stamp_ns
                if age_ns > worst_age_ns:
                    worst_name = name
                    worst_age_ns = age_ns

        return worst_name, worst_age_ns

    @staticmethod
    def __sample_stamp(sample: Any) -> int | None:
        """Return the stamp of one device sample.

        Camera samples carry it on the colour frame, arm samples on the
        observation itself.

        Args:
            sample (Any): One entry of ``read_obs()``.

        Returns:
            int | None: Stamp in nanoseconds, ``None`` when absent.
        """
        if sample is None:
            return None

        rgb = getattr(sample, "rgb", None)
        return (
            getattr(rgb, "ts_ns", None)
            or getattr(sample, "stamp_ns", None)
        )

    def __devices_ready(self) -> bool:
        """Whether every declared device reported at least once.

        Returns:
            bool: ``True`` when no declared source is still missing.
        """
        declared = set()
        declared.update(self.__robot.get_arm_name())
        declared.update(self.__robot.get_camera_name())

        present = set()

        with self.__obs_lock:
            current_obs = self.__current_obs

        for samples in current_obs.values():
            for name, sample in (samples or {}).items():
                if sample is not None:
                    present.add(name)

        return declared <= present

    def __build_recorder(self) -> CsvRecorder | None:
        """Build the CSV recorder when recording is enabled.

        Returns:
            CsvRecorder | None: Recorder, or None when disabled.
        """
        enabled = bool(self.__params.get("recorder_enable"))
        directory = str(self.__params.get("recorder_dir") or "").strip()
        if not enabled or not directory:
            return None
        recorder = CsvRecorder(
            directory=directory,
            logger=self.__logger,
        )
        self.__logger.logi(f"csv recorder root: {recorder.directory}")
        return recorder

    def __begin_recording(self) -> None:
        """Open a numbered task folder when entering RUNNING."""
        recorder = self.__recorder
        if recorder is None:
            return
        recorder.begin_segment()
        self.__logger.logi(
            f"csv recorder started: {recorder.segment_directory}")

    def __end_recording(self) -> None:
        """Close the current task folder when leaving RUNNING."""
        recorder = self.__recorder
        if recorder is None:
            return
        counts = recorder.end_segment()
        if not counts:
            return
        self.__logger.logi(
            f"csv recorder stopped: {recorder.segment_directory} {counts}")

    def __note_state_entry(self) -> None:
        """Record the instant the current state was entered.

        The state machine runs the task of a new state inside the same step
        that migrates, so without this check the first task call would
        measure the elapsed time of the state it came from.
        """
        state = self.__state_machine.state

        with self.__state_lock:
            if state == self.__last_state:
                return

            self.__last_state = state
            self.__state_since_ns = self.__current_timestamp

        self.__logger.logi(f"entering state {state}")

    def __elapsed_ns(self) -> int:
        """Return how long the current state has been running.

        Returns:
            int: Elapsed time in nanoseconds.
        """
        with self.__state_lock:
            return self.__current_timestamp - self.__state_since_ns

    def __tick_rates(self) -> None:
        """Advance every decimated task once per control tick."""
        for param in self.__rate_param.values():
            if param["decim"] == 0:
                continue
            param["cnt"] += 1
            if param["cnt"] >= param["decim"]:
                param["cnt"] = 0

    def __rate_due(self, name: str) -> bool:
        """Report whether one decimated task is due on this tick."""
        param = self.__rate_param[name]
        return param["decim"] == 0 or param["cnt"] == 0

    def __step(self) -> None:
        """Gather the data of this tick and publish the observation.

        Called once per loop iteration before the state machine step, so
        the observation of a task leaves before the dispatch of the same
        tick decides what to send. The clock is read once here and kept in
        ``__current_timestamp``, because reading it per use costs more than
        the rest of the tick.
        """
        self.__tick_rates()
        now_ns = self.get_now_timestamp()
        with self.__state_lock:
            self.__current_timestamp = now_ns

        if self.__rate_due("keyboard"):
            self.__read_keys()

        if self.__key_events.get("exit"):
            self.__logger.logi(
                f"stop and exit: "
                f"key {self.__keys['exit']} went down")
            self.request_exit(reason=self.__REASON_KEYBOARD_EXIT)

        with self.__obs_lock:
            self.__current_obs = self.__robot.read_obs()

        if self.__rate_due("csv"):
            self.__write_arm_state(obs=self.__current_obs)

        if self.__state_machine.state == self.__STATE_RUNNING:
            if self.__rate_due("obs"):
                self.__publish_observation()

        if (self.__state_machine.state != self.__STATE_RUNNING
                and self.__rate_due("rtc")):
            self.__policy_middleware.clear_chunk()

        if self.__rate_due("obs"):
            enabled = self.__state_machine.state == self.__STATE_RUNNING
            self.__policy_middleware.pub_inference_state(
                frame=build_inference_frame(enabled=enabled))

    def __write_action(self, chunk: dict) -> None:
        """Record one decoded chunk when recording is on.

        Args:
            chunk (dict): Decoded action chunk of the middleware.
        """
        recorder = self.__recorder
        if recorder is not None:
            recorder.write_action(chunk=chunk)

    def __write_arm_state(self, obs: dict) -> None:
        """Record the arm samples of this tick when recording is on.

        Args:
            obs (dict): Output of ``Robot.read_obs()`` of this tick.
        """
        recorder = self.__recorder
        if recorder is None:
            return
        for name, sample in (obs.get("arm") or {}).items():
            if sample is not None:
                recorder.write_arm_state(name=name, observation=sample)

    def __read_keys(self) -> None:
        """Read the keyboard once and keep only the edges of this tick.

        A key fires only when it went down since the last message, so holding
        it does not repeat the action.
        """
        keyboard = self.__ros_interface.get_keyboard_state(latest=True)

        with self.__key_lock:
            self.__key_events = {role: False for role in self.__KEY_ROLES}

            if keyboard is None:
                return

            self.__keyboard_seen = True

            for role, field in self.__keys.items():
                pressed = bool(getattr(keyboard, field, False))
                self.__key_events[role] = (
                    pressed
                    and not self.__key_state.get(field, False)
                )
                self.__key_state[field] = pressed


def main() -> int:
    """Run the node until it reaches the terminal state.

    Returns:
        int: Process exit code, ``0`` on normal exit.
    """
    client = DualManipPolicyClient()

    try:
        client.start()
        client.run()
    except KeyboardInterrupt:
        pass
    finally:
        client.shutdown()

    return 0
