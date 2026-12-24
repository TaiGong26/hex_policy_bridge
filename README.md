# hex_ros_policy_client

[中文](README_cn.md) | **English**

## Table of Contents

- [1. Overview](#1-overview)
- [2. Quick Start](#2-quick-start)
  - [2.1 Installation](#21-installation)
  - [2.2 Launch Test Node / Launch Node](#22-launch-test-node--launch-node)
  - [2.3 Usage Flow](#23-usage-flow)
  - [2.4 State Machine and Keyboard Controls](#24-state-machine-and-keyboard-controls)
- [3. Project Structure](#3-project-structure)
- [4. Policy Communication](#4-policy-communication)
  - [Communication Example](#communication-example)
- [5. Topic Interface](#5-topic-interface)
- [6. Parameter Reference](#6-parameter-reference)
- [7. Troubleshooting Guide](#7-troubleshooting-guide)

---

## 1. Overview

`hex_ros_policy_client` is an imitation-learning policy deployment client for dual-arm robots, **currently supporting dual-arm configurations only**. Its core idea is to decouple robot ROS device topics from Zenoh communication with the policy server, so that the policy client handles device access, observation assembly, action execution and state management, while the policy server only deals with observation frames and the action chunk protocol. Main features:

1. **Dual-arm policy deployment**: Supports device access and control dispatch for both left and right arms; currently only dual-arm configurations are accepted; arm state and control ROS topic I/O is handled by the C++ pybind11 module `arm_topic_bridge`.
2. **Observation publishing**: Assembles observations from external camera JPEG compressed topics and dual-arm states, and publishes them to the policy server over Zenoh. Cameras are sampled, processed and output as compressed images by an external pipeline; this package only forwards them and does not perform camera driver work or re-encoding.
3. **Action chunk execution**: Receives action chunks from the policy server, splits them into target points by timestamp, blends them with weights inside a time window, and converts them into dual-arm control commands.
4. **State machine and safe return-to-stable**: Uses the stable pose as the safe resting pose and manages device readiness, return-to-stable, waiting, running and exit; clears queues and returns to the stable pose when a task ends.
5. **Device table and replay test**: Declares both arms, cameras, topics and limits in a YAML device table, so changing robots usually requires no code changes; includes a fixed-trajectory replay test node for verifying the observation and action chunk chain.
6. **Two launch files**:
    - `dual_manip_policy_bringup.launch.py` starts the left/right arm drivers, the keyboard node and the policy client in one command; with `test:=true` it also starts the replay test node; it does not start cameras.
    - `dual_manip_policy_client.launch.py` starts only the policy client node, for scenarios where device nodes are already started separately or only policy server integration is needed.

The overall design separates ROS device access, observation assembly, action execution and Zenoh transport. The policy server only needs to send and receive observations and action chunks according to the protocol, without worrying about robot drivers or ROS topic details. This package supports **ROS 2 Humble**.

This package runs smoothly at a 500 Hz control rate; a 1 kHz control rate depends on CPU performance and load. Check the actual rate by inspecting the publish frequency of the arm control topic `<arm_namespace>>/manip_ctrl`.

---

## 2. Quick Start

### 2.1 Installation

#### Python packages

```shell
pip3 install \
    numpy==2.2.6 \
    PyYAML==5.4.1 \
    msgpack==1.2.4 \
    eclipse-zenoh==1.10.2 \
    hex_util_zenoh \
    'hex_util_ros>=0.0.1a6' \
    'hex_util_msg>=0.1.0a4'
```

#### Clone packages

```shell
mkdir -p <your_ws>/src
cd <your_ws>/src
git clone https://github.com/hexfellow/hex_ros_msgs.git
git clone https://github.com/hexfellow/hex_ros_policy_client.git
git clone https://github.com/hexfellow/hex_ros_robot_arm.git
git clone https://github.com/hexfellow/hex_ros_teleop_keyboard.git
```

#### Build

```shell
source /opt/ros/humble/setup.bash
cd <your_ws>
colcon build
source install/setup.bash
```

This branch is built with `ament_cmake` + `ament_cmake_python` and compiles the `arm_topic_bridge` C++ extension with `pybind11`; the build requires `rclcpp`, `pybind11_vendor`, and `hex_ros_msgs` in the workspace. `colcon build` installs both the Python package and the C++ extension.

### 2.2 Launch Test Node / Launch Node

1. **Start the camera node and publish the topic**:
    - Start your camera node; the external pipeline performs sampling, processing and JPEG compression.
    - Publish `sensor_msgs/msg/CompressedImage`.
    - Point the `color_topic` of the camera entry in the device table to that topic; see [Device Table](#device-table).
2. **Start policy_bringup**:

   ```shell
   ros2 launch hex_ros_policy_client dual_manip_policy_bringup.launch.py \
       robot_type:=firefly \
       left_robot_host:=<left_robot_ip> left_robot_port:=8439 \
       right_robot_host:=<right_robot_ip> right_robot_port:=9439 \
       test:=false
   ```
   - Use `test:=false` for normal inference tasks.
   - Use `test:=true` for replay tests; bringup will also start the replay test node. See [Parameter Reference](#6-parameter-reference) for launch arguments.
3. **Start the policy server**: Start the policy server for normal operation.
    - If replay is enabled (step 2 used `test:=true`, or a replay test node was started separately), do not start the policy server as well, to avoid two peers sending action chunks to `action_topic` at the same time.
    - For details on how the policy client and policy server communicate over Zenoh, and how to integrate your own policy server, see [4. Policy Communication](#4-policy-communication).

After a successful launch, follow [2.3 Usage Flow](#23-usage-flow) to accept the robot and start a task.

### 2.3 Usage Flow

The following flow applies after bringup has started (including the replay test node started with `test:=true`).

1. **Wait for inputs to become ready**
    - The node waits for the declared dual arms, cameras and keyboard to report data.
    - Once all sources are ready, the log prompts you to press `r` (`key_return_stable`) to accept the robot.
2. **Accept the robot and return to stable**
    - After pressing `r`, both arms interpolate to the stable pose over `stable_duration_s`.
    - After arrival or timeout, the node enters `WAITING`; if devices do not report within `init_timeout_s`, or the stable pose configuration is invalid, it enters `EXIT`.
3. **Start a task**
    - In `WAITING`, press `b` (`key_start`) to enter `RUNNING`.
    - The client publishes observations at `rate_obs_pub` and publishes `inference_enabled=true` on `inference_topic`; in other states this switch is `false`.
4. **Receive action chunks**
    - The policy server (or replay test node) sends an action chunk over `action_topic`, containing the observation frame `header`, step interval `chunk_step_interval_ms`, action mode, and left/right arm and gripper action sequences.
    - The action chunk must carry back the `header` of the observation that triggered inference unchanged; the observation `header` is determined by the observation-processing class strategy (see `pipeline/observation/`; the current strategy uses the primary camera timestamp), not the client's current time.
    - Gripper actions are normalized values, not physical opening amounts.
    - The client restores absolute targets according to the action mode (`abs` is used directly; `delta` / `diff` are restored using observation anchors), then splits them into timestamped target points by the step interval; currently only `arm_ctrl_mode="pos"` is accepted.
5. **Update and dispatch targets**
    - The client takes target points in the time window around the current time at `rate_rtc`, and computes the current target by recency-weighted averaging.
    - The client sends targets to the left and right `<arm>/manip_ctrl` at `rate_ros`.
    - When multiple action chunks overlap in time, they are blended by weight in the overlap interval, so new inference results join smoothly without waiting for the old trajectory to finish.
6. **End the task**
    - In `RUNNING`, pressing `r` or reaching `max_episode_s` makes the client clear the current task's action chunks, targets and observation history.
    - Both arms return to the stable pose and wait for the next task.
7. **Exit**
    - Press `q` (`key_exit`) in any state to request exit and release resources.
    - See [2.4 State Machine and Keyboard Controls](#24-state-machine-and-keyboard-controls) for details.

### 2.4 State Machine and Keyboard Controls

#### State Machine

| State | Meaning | Exit condition |
|---|---|---|
| `INIT` | Waits for the first sample from each device and the keyboard, then waits for the accept key | Press `key_return_stable`; bounded by `init_timeout_s` while devices are incomplete |
| `RETURN_TO_STABLE` | Moves toward the stable pose | Arrival, `stable_duration_s` timeout, or invalid stable pose configuration |
| `WAITING` | Holds the stable pose and waits for a task | Press `key_start` |
| `RUNNING` | Publishes observations and executes action chunks | Press `key_return_stable`, or `max_episode_s` |
| `EXIT` | Terminal state; resources are released once | — |

- All terminations end in `EXIT`, releasing resources in the order: CSV recorder, devices, Zenoh session, ROS interface.
- Malformed action chunks, expired observations and keyboard emergency stops do not throw exceptions; they only log and continue the loop.
- A device timeout during `INIT`, pressing `key_exit`, or an invalid stable pose configuration all request transition to `EXIT`.

#### Keyboard Controls

The node subscribes to `teleop_keyboard_state` and responds to **press edges**; holding a key does not trigger repeatedly. The key letters for the three actions are specified by ROS parameters `key_return_stable`, `key_start` and `key_exit`, defaulting to `r`, `b` and `q`; the node reads the `key_<letter>` field from the message accordingly:

| Key | Active state | Action |
|---|---|---|
| `r` | `INIT` | Accept the robot and move toward the stable pose |
| `b` | `WAITING` | Start the task and enter `RUNNING` |
| `r` | `RUNNING` | End the task and return to the stable pose |
| `q` | Any | Request exit and release the node, without additional homing motion |

- `init_timeout_s` only constrains the arrival of device and keyboard samples. After they are ready, waiting for the accept key has no time limit.
- Ending a task clears everything accumulated in that episode: the action window, the locked step interval, anchor observations, and action chunks sent by the policy server while no task was active.

---

## 3. Project Structure

This package consists of the node entry point, device endpoints, observation/action pipelines, policy middleware and utility modules.

### Macro Software Block Diagram

```mermaid
flowchart TD
  ROS["ROS 2 topics"] --> DEV["Device layer"]
  KBD["Keyboard"] --> CLIENT["Main loop + state machine"]
  DEV --> OBS["Observation assembly"] --> MW["PolicyMiddleware"]
  CLIENT -->|inference| MW
  MW <-->|Zenoh| PEER["policy server / replay"]
  MW -->|action chunk| ACT["ActionWindow"] --> CLIENT
  CLIENT --> ROBOT["DualManipRobot"] --> DEV
  DEV <-->|arm topics| BRIDGE["ArmTopicBridge (C++)"]
  BRIDGE <--> ROS
```

`ArmTopicBridge` owns the arm topics in its own `rclcpp` context, node and thread; camera and keyboard topics and the rest of the logic stay in Python. The policy server and the replay test node are alternatives over the same Zenoh keys.

### Architecture and Module Responsibilities

The package has only one ROS node, `dual_manip_policy_bringup`, scheduled by `DualManipPolicyClient`: on each tick it reads the left/right arm states and camera frames from `DualManipRobot`; in `RUNNING`, `PrimaryAssembler` assembles observations that are published through `PolicyMiddleware`; it also takes action chunks returned by the policy server, passes them to `ActionWindow` to compute control targets, and dispatches them to the arm control topics through `DualManipRobot`.

1. **Startup entry** `core/dual_manip/dual_manip_policy_bringup.py`
   - Creates `DataInterface`, `PrimaryAssembler`, `ActionWindow` and `DualManipPolicyClient`.
   - Runs the main loop until the state machine enters `EXIT`.
2. **Main loop and state machine** `core/dual_manip/dual_manip_policy_client.py`
   - Samples devices, publishes observations, receives action chunks and dispatches control commands at the control tick.
   - The state machine handles transitions between `INIT`, `RETURN_TO_STABLE`, `WAITING`, `RUNNING` and `EXIT`.
3. **Device management** `core/dual_manip/dual_manip_robot.py`
   - Reads the device table and creates device objects from `cameras` and `arms`.
   - Aggregates device states and routes control targets to the corresponding arms.
4. **ROS device endpoints and C++ topic bridge** `device/`, `include/hex_ros_policy_client/`, `src/`
   - `arm_device.py`: Arm and gripper device endpoints; obtains the newest arm state and publishes control commands through `ArmTopicBridge`.
   - `camera_device.py`: Subscribes to and forwards the JPEG compressed image topic without image processing.
   - `include/hex_ros_policy_client/arm_topic_bridge.hpp`, `src/arm_topic_bridge.cpp`: Export the `hex_ros_policy_client.arm_topic_bridge` module through pybind11; the bridge uses its own `rclcpp` context, node and thread to subscribe `<arm_namespace>/manip_state` and publish `<arm_namespace>/manip_ctrl`, and only copies state and publishes messages. Mode checks, MIT position cap and gripper denormalization remain on the Python side.
   - `HexArmDevice` creates `ArmTopicBridge` from the device table's `ros_cfg` and limits and calls `get_last_states()`, `publish()` and `stop()`; camera and keyboard topics remain on the Python side.
5. **Observation assembly** `pipeline/observation/`
   - Stores camera and arm history samples.
   - Aligns and interpolates by the primary camera timestamp to generate one observation frame for the policy server.
6. **Action execution** `pipeline/action/`
   - Restores action chunks to absolute targets and splits them into target points by timestamp.
   - Computes the current control target by recency-weighted averaging inside a time window.
7. **Policy communication** `protocol/`
   - `policy_middleware.py`: Manages the Zenoh session, the three policy keys and the action chunk queue.
   - `proto_helper.py`: Converts between internal data and protocol frames.
8. **Common utilities** `utils/common_util/`
   - `csv_recorder.py`: CSV recording facade.
   - `csv_worker.py`: Background disk-writing process.
   - See the directory tree below for the other directories.

### Directory

```text
hex_ros_policy_client/
├── config/
│   └── ros2/
│       ├── dual_manip_devices.yaml          # Arms, cameras, topics, limits
│       └── dual_manip_policy_client.yaml    # Rates, time limits, Zenoh keys
├── include/
│   └── hex_ros_policy_client/
│       └── arm_topic_bridge.hpp             # C++ arm topic bridge header
├── src/
│   └── arm_topic_bridge.cpp                 # C++ pybind11 arm topic bridge implementation
├── scripts/
│   └── dual_manip_policy_bringup            # Node entry wrapper
├── hex_ros_policy_client/
│   ├── core/
│   │   ├── dual_manip/
│   │   │   ├── dual_manip_policy_bringup.py # Node entry point
│   │   │   ├── dual_manip_policy_client.py  # Main loop, state machine
│   │   │   └── dual_manip_robot.py          # Device composition, reading and dispatch
│   │   └── state_machine.py                 # States, transitions, per-tick callbacks
│   ├── device/
│   │   ├── ros_device_base.py               # Endpoint creation, timestamp parsing
│   │   ├── arm_device.py                    # Arm and gripper endpoints
│   │   └── camera_device.py                 # JPEG compressed image topic forwarding endpoint
│   ├── pipeline/
│   │   ├── action/
│   │   │   ├── action_base.py               # Reference state and action interface
│   │   │   ├── action_resolver.py           # Incremental-to-absolute restoration
│   │   │   └── action_window.py             # Time window, blending, command construction
│   │   └── observation/
│   │       ├── frame_assembler.py           # History, bracketing, blending
│   │       ├── primary_assembler.py         # Primary-camera-based frame assembly
│   │       └── bias_assembler.py            # Fixed-bias frame assembly
│   ├── protocol/
│   │   ├── policy_middleware.py             # Zenoh session, three keys, chunk queue
│   │   └── proto_helper.py                  # Frame build and decode
│   ├── struct/
│   │   ├── cmd_struct.py                    # Control modes and command types
│   │   ├── device_struct.py                 # Observation types
│   │   └── geom_struct.py                   # Vectors, quaternions, poses
│   └── utils/
│       ├── common_util/
│       │   ├── csv_recorder.py              # CSV recording facade
│       │   └── csv_worker.py                # Background disk-writing process
│       ├── math_util/
│       │   ├── interpolation.py             # Linear interpolation, position limits
│       │   ├── weighting.py                 # Recency weighting, exponential average
│       │   └── time_util.py                 # Time unit conversion
│       └── ros_util/
│           ├── interface_base.py            # Queue helpers
│           └── ros2_interface.py            # Node, parameters, publishers, rate
├── launch/
│   └── ros2/
│       ├── dual_manip_policy_bringup.launch.py
│       └── dual_manip_policy_client.launch.py
├── test/
│   └── test_dual_manip_fold_towel.py        # Replay test node
├── traj/
│   └── traj_daul_manip_fold_towel.json      # Replay test trajectory
├── CMakeLists.txt
├── package.xml
├── setup.py
├── README.md
└── README_cn.md
```

---

## 4. Policy Communication

The policy client communicates with the policy server over three Zenoh keys using `HexZenohNode` from [hex_util_zenoh](https://github.com/hexfellow/hex_util_zenoh). For frame structures, field semantics, and usage of `pack` / `unpack` / `check_frame`, refer to `docs/policy_protocol.md` in the [hex_util_zenoh](https://github.com/hexfellow/hex_util_zenoh) repository. This chapter only describes the communication behavior of this package and how to integrate a policy server.

#### Communication Keys

| Direction | Parameter | Default key | Frame type | Publish/receive rule |
|---|---|---|---|---|
| Published | `observation_topic` | `policy/dual/observation` | `ObservationFrame` | Published at `rate_obs_pub` only in `RUNNING` |
| Published | `inference_topic` | `policy/dual/inference` | `InferenceFrame` | Published at `rate_obs_pub`; `inference_enabled=true` only in `RUNNING` |
| Subscribed | `action_topic` | `policy/dual/action` | `DualArmActionManipFrame` | Receives policy server action chunks; clears the queue at `rate_rtc` outside `RUNNING` |

- The three keys are configured in `config/ros2/dual_manip_policy_client.yaml`; the policy server must use the same key names.
- The observation frame `camera` keys are the device names under `cameras` in the device table (the current default table uses `overhead`, `left_wrist`, and `right_wrist`), and its `arm` keys are the device names under `arms` (default `left`, `right`); the action chunk `arm` / `grip` keys must match the device names under `arms`.
- The observation frame `header` is determined by the observation-processing class strategy (see `pipeline/observation/`; the current strategy uses the primary camera timestamp), not the client's current time; the action chunk must carry back the `header` of the observation that triggered inference unchanged and must not regenerate the timestamp.
- The image `width` / `height` fields in observation frames are currently unused; the client always sends `0`. The policy server should not rely on these fields and should parse them from the JPEG header if needed.
- When `inference_enabled=false`, the client does not publish observations; action chunks received outside `RUNNING` are periodically cleared.

#### Action Chunk Receiving Rules

- Currently only `arm_ctrl_mode="pos"` is accepted.
    - `action_mode` supports `abs`, `delta` and `diff`.
    - In incremental modes (`delta` / `diff`), the time difference between the `header` sent by the policy server and the locally cached published observation history must not exceed `state_match_tolerance`; otherwise the action chunk is dropped. Absolute modes do not use this tolerance.
- The `arm` / `grip` keys in an action chunk must match the device names under `arms` in the device table; on mismatch, `abs` chunks are dropped during routing (`[ctrl.route/unknown_device]`), and `delta` / `diff` chunks are also dropped because no observation anchor is found (`[chunk.push/invalid]`).
- `chunk_step_interval_ms` is the time interval [ms] between adjacent actions in a single action chunk, computed as `round(1000 / control frequency)` (for example, 33 ms at 30 Hz); the first valid action chunk of each episode locks this value, and later changes have no effect.
- Gripper actions are normalized values, not physical opening amounts; `grip_cfg.lim_pos` in the device table maps `[-1, 1]` to physical positions, and `0` is not the stable `0.5` in the device table.
- The action chunk queue holds at most 100 frames; when multiple action chunks overlap in time, the action window splits and blends them by recency weight, so new chunks do not need to wait for old chunks to finish.
- Leaving `RUNNING` or ending a task clears the action chunk queue, action window, locked step interval and observation anchors.

#### Integrating a Policy Server

1. Assemble and parse frames according to `docs/policy_protocol.md` in the [hex_util_zenoh](https://github.com/hexfellow/hex_util_zenoh) repository; encode and decode with `pack` / `unpack`, and validate required fields with `check_frame`.
2. Start a session with `HexZenohNode()`, subscribe to `observation_topic` and `inference_topic`, and call `create_pub` for `action_topic`.
3. When a new observation arrives with `inference_enabled=true`, trigger inference; copy the observation frame `header` into the action chunk `header` unchanged, assemble `DualArmActionManipFrame`, then call `node.pub("policy/dual/action", pack(frame))`.
4. Fill `chunk_step_interval_ms` according to the current episode's control frequency, and keep action chunks covering time continuously to avoid gaps in the action window.

#### Communication Example

`run_replay()` and `encode_proto_action()` in `test/test_dual_manip_fold_towel.py` use the same send/receive and frame-building logic; `encode_proto_action()` demonstrates how to split a `(T, D)` action array into per-arm and per-gripper `(steps, dof)` matrices. Below is a minimal self-contained example (policy server outputs are replaced with placeholder matrices):

```python
from hex_util_zenoh import HexZenohNode
from hex_util_zenoh.proto_util import (
    DualArmActionManipFrame,
    InferenceFrame,
    ObservationFrame,
    check_frame,
    pack,
    unpack,
)

OBS_KEY = "policy/dual/observation"
INFERENCE_KEY = "policy/dual/inference"
ACTION_KEY = "policy/dual/action"

node = HexZenohNode()
node.start()
node.create_pub(ACTION_KEY)
inference_enabled = False


def on_inference(payload: bytes) -> None:
    global inference_enabled
    frame = unpack(payload)
    check_frame(frame, InferenceFrame)
    inference_enabled = bool(frame["inference_enabled"])


def publish_action(header: dict, arm_steps: dict, grip_steps: dict) -> None:
    action = {
        "header": {"secs": int(header["secs"]), "nsecs": int(header["nsecs"])},
        "chunk_step_interval_ms": 33,  # interval [ms] between adjacent actions in one action chunk (33 ms at 30 Hz)
        "action_mode": "abs",
        "arm_ctrl_mode": "pos",
        "arm": arm_steps,
        "grip": grip_steps,
    }
    check_frame(action, DualArmActionManipFrame)
    node.pub(ACTION_KEY, pack(action))


def on_observation(payload: bytes) -> None:
    if not inference_enabled:
        return
    obs = unpack(payload)
    check_frame(obs, ObservationFrame)
    # Replace these sample matrices with policy server outputs; shape is (steps, dof); 8 steps is an example chunk length
    arm_steps = {
        "left": [[0.0, -1.5, 3.0, 0.0, 0.0, 0.0] for _ in range(8)],
        "right": [[0.0, -1.5, 3.0, 0.0, 0.0, 0.0] for _ in range(8)],
    }
    grip_steps = {
        "left": [[0.5] for _ in range(8)],
        "right": [[0.5] for _ in range(8)],
    }
    publish_action(obs["header"], arm_steps, grip_steps)


node.create_sub(OBS_KEY, on_observation)
node.create_sub(INFERENCE_KEY, on_inference)
```

- The 8 steps in the example are an example action chunk length; 33 ms corresponds to the interval between adjacent actions in a single action chunk at a 30 Hz control frequency (`chunk_step_interval_ms = round(1000 / control frequency)`).
- Gripper actions are normalized values, not physical opening amounts; `0.5` in the example is the stable position in the device table, and `0` is not the stable `0.5`.
- The step interval of the first chunk in each episode is locked; changing it in later chunks has no effect. The action chunk `header` must use `obs["header"]` unchanged (determined by the observation processing strategy, currently the primary camera timestamp).
- When `inference_enabled=false`, `on_observation()` does not publish action chunks; call `node.close()` on exit.

#### Replay Test Node

The replay test node is started by bringup launch with `test:=true`; `test` defaults to `false`:

```shell
ros2 launch hex_ros_policy_client dual_manip_policy_bringup.launch.py \
    robot_type:=firefly \
    left_robot_host:=<left_robot_ip> left_robot_port:=8439 \
    right_robot_host:=<right_robot_ip> right_robot_port:=9439 \
    test:=true
```

Bringup passes in the packaged trajectory; the replay node uses fixed `BLOCK_LEN=8`, `STRIDE=1`, `OBS_TIMEOUT=1800.0`, `PROTO_ACTION_MODE=abs` and `PROTO_ARM_CTRL_MODE=pos`, and publishes one action chunk for each new observation when `inference_enabled=true`; `rclpy` only handles the `traj_json` parameter, logging and lifecycle.

#### Custom Observation Processing and Action Chunks

This is an advanced customization path that requires editing the package source and rebuilding/reinstalling it. Normal use only needs the default `PrimaryAssembler` and `ActionWindow` together with the device table and parameter YAML. `core/dual_manip/dual_manip_policy_bringup.py` is the composition entry point: it creates the observation processor and action chunk processor and passes them to `DualManipPolicyClient`.

1. **Observation processing**
    - Subclass `hex_ros_policy_client.pipeline.observation.BaseAssembler` and implement `get_obs() -> DeviceObservationFrame | None`, returning a frame with `stamp_ns`, `camera`, and `arm`.
    - Use the base-class methods `push_camera()`, `push_arm()`, `reset()`, `arrived_names()`, and `sample_ages()`, plus helpers such as `_camera_at()` and `_arm_at()`.
    - See the existing `PrimaryAssembler` and `BiasAssembler` as references.
    - Replace `PrimaryAssembler(...)` in `dual_manip_policy_bringup.py` with your custom class.
2. **Primary camera name**
    - The default `PrimaryAssembler` has `primary_camera="overhead"` hardcoded in `dual_manip_policy_bringup.py`; there is currently no ROS parameter or launch argument for it.
    - If the device table renames the `overhead` camera key, update this argument to the new key.
    - For a different alignment strategy, use a custom observation processor.
3. **Action chunk processing**
    - Subclass `hex_ros_policy_client.pipeline.action.ActionBase` and implement `push_chunk(chunk: dict) -> bool` and `get_target(query_offset_ns: int | None = None) -> ControlIntent | None`.
    - Use the base-class methods `push_obs()`, `_match_reference_state()`, and `reset()` for observation anchor storage.
    - Device names in the returned `ControlIntent` `arm` / `grip` fields must match the device names under `arms` in the device table.
    - Replace `ActionWindow(...)` in `dual_manip_policy_bringup.py` with your custom class.
    - If only time-window parameters need tuning, modify `ActionWindowParam` fields `window_steps`, `queue_capacity`, `decay`, and `state_match_tolerance_ns`; the default `ActionWindow` currently accepts only `arm_ctrl_mode="pos"`.
4. **Interface and protocol constraints**
    - Observation processing must keep the interfaces called by the client: `push_camera()`, `push_arm()`, `get_obs()`, `sample_ages()`, `arrived_names()`, and `reset()`.
    - Action chunk processing must keep the interfaces called by the client: `push_chunk()`, `push_obs()`, `get_target()`, and `reset()`.
    - If the custom observation `header` strategy or action chunk protocol semantics change, the policy server and action chunk sender must follow the same strategy.

---

## 5. Topic Interface

| Direction | Topic | Type | Description |
|---|---|---|---|
| Subscribed | `<arm_namespace>/manip_state` | `hex_ros_msgs/msg/HexRosRoboManipStateStamped` | Joint and gripper state of one arm |
| Subscribed | `<camera_namespace>/image_color_raw/compressed` | `sensor_msgs/msg/CompressedImage` | Color image topic processed and JPEG-compressed externally; this package only forwards it |
| Subscribed | `teleop_keyboard_state` | `hex_ros_msgs/msg/HexRosTeleopKeyboardStateStamped` | Keyboard state, used for operation keys |
| Published | `<arm_namespace>/manip_ctrl` | `hex_ros_msgs/msg/HexRosRoboManipCtrlStamped` | Joint command of one arm |

- `<arm_namespace>` and `<camera_namespace>` come from the `namespace` field of each device in the device table.
- Arm `<arm_namespace>/manip_state` and `<arm_namespace>/manip_ctrl` are handled by the C++ `arm_topic_bridge`; camera and keyboard topics remain on the Python side.
- The camera topic is provided by an external camera pipeline and must contain color images that have already been processed and JPEG-compressed; `policy_client` only forwards the topic internally and is not responsible for camera drivers or image encoding, and does not support depth topics.
- Declaring a depth topic in the device table causes startup rejection.
- Policy communication uses Zenoh key names rather than ROS topics; see [Policy Communication](#4-policy-communication).

---

## 6. Parameter Reference

### Policy Node Parameters

All values live in `config/ros2/dual_manip_policy_client.yaml`. Every entry is declared at startup; a missing entry prevents the node from starting. The table below is a quick reference only; for detailed parameter meanings, effective conditions and timeout behavior, refer to the comments in that YAML file.

| Parameter | Default | Description |
|---|---|---|
| `rate_ros` | `1000.0` | Control loop rate [Hz] |
| `rate_obs_pub` | `33.0` | Observation publish rate [Hz], decimated by a counter |
| `rate_rtc` | `100.0` | Action target update, camera sampling and action chunk clearing rate [Hz] |
| `rate_keyboard` | `100.0` | Keyboard read rate [Hz], decimated by a counter |
| `rate_csv_write` | `100.0` | Maximum CSV write rate [Hz], decimated from `rate_ros`; `0` or a value >= `rate_ros` writes on every control tick |
| `stable_duration_s` | `3.0` | Duration of interpolation to the stable pose [s] |
| `arrive_threshold` | `0.05` | Arrival criterion, joint norm threshold per arm [rad] |
| `init_timeout_s` | `5.0` | Time limit for collecting the first sample from each device and the keyboard [s] |
| `max_episode_s` | `0.0` | Maximum duration of one task [s]; `0` means unlimited |
| `max_sample_age_ms` | `100.0` | Base age limit [ms] for observation samples; during `RUNNING`, if the newest sample of any arm or camera is older than 5x this value, the node logs a warning and suspends command dispatch; see config comments |
| `camera_sync_tolerance_ms` | `40.0` | Maximum time error [ms] allowed between the primary camera and other cameras under the current observation alignment strategy (primary-camera based, currently `overhead`); see config comments |
| `state_match_tolerance` | `40.0` | Maximum time error [ms] between the `header` sent by the policy server in incremental modes (`delta`/`diff`) and the locally cached published observation history, used to restore absolute control commands; see config comments |
| `observation_topic` | `policy/dual/observation` | Zenoh key name of the observation link |
| `inference_topic` | `policy/dual/inference` | Zenoh key name of the inference-enable link |
| `action_topic` | `policy/dual/action` | Zenoh key name of the action chunk link |
| `key_return_stable` | `r` | Accept the robot or end the task and return to the stable pose |
| `key_start` | `b` | Start the task, transitioning `WAITING` to `RUNNING` |
| `key_exit` | `q` | Exit the node without additional homing motion |
| `recorder_enable` | `false` | Whether to enable CSV recording |
| `recorder_dir` | `""` | Root directory for CSV recording; defaults to empty, which disables recording; set it to a writable local directory when recording is enabled |
| `device_path` | `""` | Device table path; launch dynamically resolves the packaged default device table and passes it in |

### Launch Parameters

The arguments of `dual_manip_policy_bringup.launch.py` are as follows.

| Parameter | Default | Description |
|---|---|---|
| `robot_type` | `firefly` | `archer` or `firefly`; selects which arm driver to use |
| `left_robot_host` / `left_robot_port` | See launch | Left arm controller address and WebSocket port |
| `right_robot_host` / `right_robot_port` | See launch | Right arm controller address and WebSocket port |
| `left_robot_grip_type` / `right_robot_grip_type` | `gr100` | `gp100`, `gp80`, `gr100` or `empty` |
| `device_path` | Resolved dynamically by launch | Defaults to the packaged `config/ros2/dual_manip_devices.yaml`; usually no need to specify manually |
| `test` | `false` | Whether to also start the replay test node |

### Device Table

`config/ros2/dual_manip_devices.yaml` declares two sections, `cameras` and `arms`. Device names inside each section are also the field names used by the policy server: names under `cameras` key the observation frame `camera` dict, and names under `arms` key the observation frame `arm` dict and the action chunk `arm` / `grip` dicts; action chunk `arm` / `grip` keys must match the names under `arms`.

```yaml
cameras:
  overhead:
    ros_cfg:
      namespace: overhead
      subscribers:
        color_topic: image_color_raw/compressed

arms:
  left:
    ros_cfg:
      namespace: left
      subscribers:
        state_topic: manip_state
      publishers:
        ctrl_topic: manip_ctrl

    arm_cfg:
      ctrl_mod: "mit"            # mit or jnt
      lim_vel: 0.5               # [jnt] joint velocity limit [rad/s]
      lim_acc: 50.0              # [jnt] joint acceleration limit [rad/s^2]
      # DANGEROUS: MIT per-step position cap [rad]; a large value may cause violent motion or equipment damage
      err_limit: 0.1
      grav: [0.0, 0.0, -9.81]    # [mit/jnt] gravity vector [m/s^2]
      stable_position: [0.0, -1.5, 3.0, 0.0, 0.0, 0.0]  # [mit/jnt] stable pose [rad]
      # DANGEROUS: MIT joint stiffness/damping gains; incorrect kp or kd may cause violent motion or equipment damage
      kp: [50.0, 50.0, 50.0, 50.0, 20.0, 20.0]
      kd: [2.5, 2.5, 2.5, 2.5, 1.0, 1.0]

    grip_cfg:
      lim_pos: [0.0, 0.70]       # [pos] physical range for normalized [-1, 1] targets
      lim_vel: 1.0               # [pos] gripper velocity limit
      lim_eff: 1.0               # [pos] feed-forward effort written to gripper jnt.eff
      stable: 0.5                # [pos] stable gripper target, normalized
```

- `ctrl_mod` takes `mit` or `jnt`.
- `mit` mode uses `err_limit`, `kp` and `kd`.
- `jnt` mode uses `lim_vel` and `lim_acc`.
- `grav` and `stable_position` are written to the control message in both modes.
- The gripper currently supports `pos` mode only; `lim_pos` maps `[-1, 1]` normalized targets to physical positions, and `lim_eff` is written to `jnt.eff`.
- `stable_position` must be configured, and its joint count must match the joint count reported by the arm.
- The camera entry points to a color image topic already processed and JPEG-compressed externally; this package only forwards it and does not support depth topics yet.

---

## 7. Troubleshooting Guide

### Client-Only Integration Test

```shell
ros2 launch hex_ros_policy_client dual_manip_policy_client.launch.py
```

- Use `ros2 topic list/echo/hz` to verify `<arm>/manip_state`, `<camera>/image_color_raw/compressed`, `teleop_keyboard_state` and `<arm>/manip_ctrl` are working normally.
- The policy server uses `HexZenohNode()` to subscribe to `policy/dual/observation` and `policy/dual/inference`, and publish `policy/dual/action`; key names are configured by `observation_topic`, `inference_topic` and `action_topic`.
- `inference_enabled` is `true` only in `RUNNING`; state changes are shown by the log `entering state <STATE>`.

### CSV Recording

`recorder_enable` defaults to `false` and `recorder_dir` defaults to `""`. Set `recorder_enable` to `true` in `config/ros2/dual_manip_policy_client.yaml` and change `recorder_dir` to a writable directory on the local machine; recording is disabled when `recorder_dir` is empty. Log keywords: `csv recorder root:`, `csv recorder started:`, `csv recorder stopped:`.

### Troubleshooting

| Symptom | Log keyword | Cause / parameter |
|---|---|---|
| Stuck in `INIT` state | `sources did not report within`, `sources ready, press ...` | First samples from devices/keyboard are incomplete; check `device_path` and `init_timeout_s`; or wait for the `key_return_stable` rising edge |
| Stuck in `WAITING` state | `entering state WAITING` | Waiting for the `key_start` rising edge |
| Exits during return-to-stable | `[arm.<name>/stable_shape]`, `[arm.<name>/stable_not_ready]`, `entering state EXIT` | The `stable_position` length does not match the arm's reported joint count, or `stable_position` is missing from the device table; the node logs a warning and requests exit |
| No control output | `Timestamp expired : ...`, `[chunk.target/queue_empty] ...`, `[arm.<name>/send_ctrl] ...`, `[ctrl.route/unknown_device] ...` | Sample timeout `max_sample_age_ms x 5`; no target points in the time window (requires `HEX_LOG_LEVEL=debug`); no arm state; action chunk device name is not under `arms` in the device table; check `device_path` and `arms` keys |
| Action chunk dropped | `[frame.schema/schema_invalid]`, `[chunk.queue/full]`, `chunk skipped: decode failed`, `[chunk.push/invalid]`, `[chunk.push/step_*]`, `[chunk.anchor/*]` | Check `arm_ctrl_mode=pos`, `action_mode`, `dof`, step interval, `state_match_tolerance`, queue capacity 100 |
| Observation frame dropped | `[obs.assemble/source_missing]`, `[obs.assemble/camera_sync]`, `frame skipped: observation assembly strategy rejected frame generation` | Check camera/arm topics; camera time skew `camera_sync_tolerance_ms` |
| `inference_enabled` stays `false` | `entering state ...`, `task started: ...` | Only `true` in `RUNNING`; check `key_start` rising edge, `inference_topic` |
| No CSV generated | No `csv recorder root:` | Check `recorder_enable` and `recorder_dir`; recording is disabled when `recorder_dir` is empty |
