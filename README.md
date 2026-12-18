# hex_ros_policy_client — Policy Client for Imitation-Learning Deployment

[中文](README_cn.md) | **English**

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Installation](#installation)
- [Topics](#topics)
- [Parameters](#parameters)
- [Device Table](#device-table)
- [Policy Link](#policy-link)
- [States](#states)
- [Keyboard Controls](#keyboard-controls)
- [Project Structure](#project-structure)
- [Tests](#tests)
- [Extension Points](#extension-points)
- [Relation to `hex_policy_bridge`](#relation-to-hex_policy_bridge)

## Overview

`hex_ros_policy_client` deploys an imitation-learning policy on a dual-arm
robot. It turns ROS devices into topics, forwards assembled observations to the
model side over Zenoh and executes the action chunks the model returns.

It provides:

- one observation frame per policy tick, assembled from every declared camera
  and arm;
- windowed execution of overlapping action chunks with configurable blending;
- a five-state machine with the stable pose as the safe resting state;
- a device table that declares arms, cameras and their topics in YAML, so a new
  robot needs no code change.

The node is a single ROS 2 process. The model side is an external peer that
speaks the frames described in [Policy Link](#policy-link).

This package supports **ROS 2 Humble** on Python 3.10.

## Quick Start

> Complete [Installation](#installation) first. The device side must run before
> this node: `hex_ros_robot_arm` provides `<arm>/manip_state` and consumes
> `<arm>/manip_ctrl`, `hex_ros_camera` provides `<camera>/image_color_raw`, and
> `hex_ros_teleop_keyboard` provides `teleop_keyboard_state`.

### 1. Check the two YAML files

| File | Holds |
|---|---|
| `config/ros2/dual_manip_policy_client.yaml` | Loop rates, time limits, policy link keys |
| `config/ros2/dual_manip_devices.yaml` | Arms, cameras, their topics and physical limits |

The node refuses to start when a parameter or a device entry is missing, so a
typo stops it at once instead of silently using a fallback.

### 2. Launch

Everything at once - both arm drivers, the keyboard node and the client:

```shell
ros2 launch hex_ros_policy_client dual_manip_policy_bringup.launch.py \
    robot_type:=firefly \
    left_robot_host:=172.25.0.81 left_robot_port:=8439 \
    right_robot_host:=172.25.0.81 right_robot_port:=9439
```

| Argument | Default | Description |
|---|---|---|
| `robot_type` | `firefly` | `archer` or `firefly`, selects the arm driver |
| `left_robot_host` / `left_robot_port` | `172.25.0.81` / `8439` | Left controller address and WebSocket port |
| `right_robot_host` / `right_robot_port` | `172.25.0.81` / `9439` | Right controller address and WebSocket port |
| `left_robot_grip_type` / `right_robot_grip_type` | `empty` | `gp100`, `gp80`, `gr100` or `empty` |
| `device_path` | `<share>/config/ros2/dual_manip_devices.yaml` | Device table path |
| `recorder_dir` | `""` | Directory of recorder files, empty disables it |

Each driver is pushed into its own namespace, so the driver topics become
`/left/manip_state`, `/left/manip_ctrl` and the same on the right, which is what
the device table expects.

Cameras are **not** started by this launch: a RealSense driver publishes the
colour stream beside it. Point the camera entry of the device table at that
stream, and the client waits for it in `INIT` like for every other source.

The client alone can be started with `dual_manip_policy_client.launch.py`, which takes
`device_path` and `recorder_dir` only.

### 3. Start a task

The node reaches `WAITING` once every device reported and the arms hold the
stable pose. The model side then sends one action chunk to move the node to
`RUNNING`; see [Policy Link](#policy-link).

## Installation

### Prerequisites

- **ROS 2 Humble** with `colcon`, plus the message packages this node consumes.
- Python 3.10 with `pip3`.
- A reachable model side that speaks the frames of [Policy Link](#policy-link).

### 1. Install Python Dependencies

Versions below are the ones this package was verified with:

```shell
pip3 install \
    numpy==2.2.6 \
    PyYAML==5.4.1 \
    opencv-python==4.12.0.88 \
    msgpack==1.2.4 \
    eclipse-zenoh==1.10.2
```

For the test suite, add:

```shell
pip3 install pytest==6.2.5
```

`numpy`, `PyYAML` and `opencv-python` are also available as ROS packages
(`python3-numpy`, `python3-yaml`, `python3-opencv`); installing them through
`apt` is equivalent as long as the versions stay compatible. `eclipse-zenoh`
and `msgpack` have no apt counterpart and must come from `pip3`.

### 2. Create and Enter the Workspace

```shell
mkdir -p <your_ws>/src
cd <your_ws>/src
```

### 3. Clone ROS Packages

```shell
git clone https://github.com/hexfellow/hex_ros_msgs.git
git clone https://github.com/hexfellow/hex_ros_policy_client.git
git clone https://github.com/hexfellow/hex_ros_robot_arm.git
git clone https://github.com/hexfellow/hex_ros_camera.git
git clone https://github.com/hexfellow/hex_ros_teleop_keyboard.git
```

The three util packages `hex_util_msg`, `hex_util_ros` and `hex_util_zenoh` are
provided as `pkg/<name>` in the same workspace and must be built with it.

### 4. Build

```shell
source /opt/ros/humble/setup.bash
cd <your_ws>
colcon build --symlink-install
source install/setup.bash
```

## Topics

| Direction | Topic | Type | Description |
|---|---|---|---|
| Subscribed | `<arm>/manip_state` | `hex_ros_msgs/msg/HexRosRoboManipStateStamped` | Joint and gripper state of one arm |
| Subscribed | `<camera>/image_color_raw` | `sensor_msgs/msg/Image` | Colour image of one camera |
| Subscribed | `teleop_keyboard_state` | `hex_ros_msgs/msg/HexRosTeleopKeyboardStateStamped` | Keyboard state, used for the stop key |
| Published | `<arm>/manip_ctrl` | `hex_ros_msgs/msg/HexRosRoboManipCtrlStamped` | Joint command of one arm |

`<arm>` and `<camera>` come from the `namespace` of each device in the device
table. The policy link uses Zenoh keys, not ROS topics; see
[Policy Link](#policy-link).

## Parameters

All values live in `config/ros2/dual_manip_policy_client.yaml`. Every entry is
declared at start up and a missing one stops the node.

| Parameter | Default | Description |
|---|---|---|
| `rate_ros` | `1000.0` | Control loop rate [Hz] |
| `observation_rate_hz` | `30.0` | Observation publish rate [Hz], decimated by a counter |
| `stable_duration_s` | `2.0` | Duration of the interpolation towards the stable pose [s] |
| `arrive_threshold` | `0.05` | Arrival criterion, joint norm per arm [rad] |
| `init_timeout_s` | `5.0` | Time allowed to collect the first sample of every device [s] |
| `max_episode_s` | `120.0` | Maximum task duration [s]; `0` disables the timeout |
| `data_freshness_ms` | `40.0` | Age above which an observation counts as stale [ms] |
| `observation_topic` | `policy/observation` | Zenoh key of the observation link |
| `inference_topic` | `policy/inference` | Zenoh key of the inference enable link |
| `action_topic` | `policy/action` | Zenoh key of the action chunk link |
| `key_online` | `s` | Key that accepts the robot once every device fed back |
| `key_start` | `b` | Key that starts a task, `WAITING` to `RUNNING` |
| `key_end` | `e` | Key that finishes a task and returns to the stable pose |
| `key_exit` | `q` | Key that releases the node, without a return motion |
| `recorder_dir` | `""` | Directory of recorder files; declared, not consumed yet |
| `device_path` | `""` | Device table path; the launch file sets it |

## Device Table

`config/ros2/dual_manip_devices.yaml` declares two sections. Section names and
device names are free; a device name is also the model field name used on the
policy link.

```yaml
arms:
  left:
    ros_cfg:
      namespace: left
      subscribers: {state_topic: manip_state}
      publishers: {ctrl_topic: manip_ctrl}
    arm_cfg:
      lim_vel: 0.5              # joint velocity limit [rad/s]
      lim_acc: 50.0             # joint acceleration limit [rad/s^2]
      grav: [0.0, 0.0, -9.81]   # gravity vector [m/s^2]
      stable_position: [0.0, -1.5, 3.0, 0.0, 0.0, 0.0]   # [rad]
      kp: [50.0, 50.0, 50.0, 50.0, 20.0, 20.0]
      kd: [2.5, 2.5, 2.5, 2.5, 1.0, 1.0]
    grip_cfg:
      lim_pos: [0.0, 0.70]      # gripper travel, normalised
      lim_vel: 1.0
      lim_eff: 1.0

cameras:
  overhead:
    ros_cfg:
      namespace: overhead
      subscribers: {color_topic: image_color_raw, depth_topic: null}
    crop_mode: cover            # cover or resize
    resize_w: 128               # pixels
    resize_h: 128               # pixels
    jpeg_quality: 90
```

`stable_position` must have as many joints as the arm reports; a mismatch is
reported and the stable pose is skipped, so the node leaves `RETURN_TO_STABLE`
on the duration instead of on arrival.

## Policy Link

Three Zenoh keys carry the policy traffic. Frames are encoded with `msgpack`;
their shape lives in `hex_util_zenoh.proto_util.policy_proto_schema`.

### Observation, `<observation_topic>`

| Field | Type | Description |
|---|---|---|
| `header` | `{secs, nsecs}` | Instant the frame describes |
| `camera` | `{name: {rgb, depth}}` | `rgb` is `{encoding, width, height, data}`; `depth` may be `null` |
| `arm` | `{name: {pos, vel, eff, pose, grip_pos, grip_vel, grip_eff}}` | Joint vectors plus the end-effector pose |

`encoding` is `jpeg` for colour and `mono16` for depth. The frame is assembled at
the instant of the primary camera, so cameras must publish often enough for
their stamps to fall inside the tolerance.

### Inference enable, `<inference_topic>`

| Field | Type | Description |
|---|---|---|
| `inference_enabled` | `bool` | `true` only while the node is `RUNNING` |

### Action chunk, `<action_topic>`

| Field | Type | Description |
|---|---|---|
| `header` | `{secs, nsecs}` | Reference time of the chunk |
| `chunk_step_interval_ms` | `int` | Duration of one step [ms] |
| `action_mode` | `str` | `abs`, `delta` or `diff` |
| `arm_ctrl_mode` | `str` | `pos` or `ee`; `mit` is not accepted for a chunk |
| `arm` | `{name: [[float]]}` | Matrix of shape `(steps, dof)` |
| `grip` | `{name: [[float]]}` | Matrix of shape `(steps, 1)` |

Accepted mode pairs: `(pos, abs)`, `(pos, delta)`, `(pos, diff)`, `(ee, abs)`,
`(ee, delta)`. `dof` must equal the joint count of the device table, and
`chunk_step_interval_ms` is latched on the first chunk of an episode, so a later
chunk declaring another interval is dropped.

A chunk covers `(steps - 1) * interval`. To keep the window filled, publish at
least every `(steps + 1) * interval`; a gap longer than that makes the node drop
the command as stale.

## States

| State | Meaning | Leaves on |
|---|---|---|
| `INIT` | Waiting for the first sample of every device, then for the online key | the online key, or `init_timeout_s` while a device is still missing |
| `RETURN_TO_STABLE` | Moving towards the stable pose | arrival or `stable_duration_s` |
| `WAITING` | Holding the stable pose, ready for a task | the start key |
| `RUNNING` | Publishing observations, executing chunks | the end key or `max_episode_s` |
| `EXIT` | Terminal state, resources released once | — |

Every ending converges on `EXIT`, where the devices, the Zenoh session and the
ROS node are released in that order. A malformed chunk, a stale observation and
a keyboard stop never raise: they are logged and the loop continues, except for
the reasons below, which move the node to `EXIT`. The process exit code is `0`
for a clean end in every case; the reason appears in the log line of the exit.

| Reason | Cause |
|---|---|
| `exit` | `RUNNING` finished an episode, or `SIGINT` |
| `init_timeout` | Not every device reported within `init_timeout_s` |
| `keyboard_exit` | The exit key went down, in any state |

## Keyboard Controls

The node listens to `teleop_keyboard_state` and reacts to the **press edge** of
each key, so holding one does not fire twice. The letters are configured by
`key_online`, `key_start`, `key_end` and `key_exit`; the defaults are:

| Key | State | Action |
|---|---|---|
| `s` | `INIT` | Accept the robot and move to the stable pose |
| `b` | `WAITING` | Start the task |
| `e` | `RUNNING` | Finish the task and return to the stable pose |
| `q` | any | Release the node without a return motion |

`init_timeout_s` covers the arrival of the device samples only. Once they are in,
the node waits for the online key without a deadline.

Finishing a task clears everything the episode accumulated - the action window,
its latched step, the anchor observation and the chunks the model sent while no
task was running - so the next task starts from the stable pose, not from the
tail of the previous one.

## Project Structure

```text
hex_ros_policy_client/
├── config/
│   └── ros2/
│       ├── dual_manip_devices.yaml          # arms, cameras, topics, limits
│       └── dual_manip_policy_client.yaml    # rates, time limits, Zenoh keys
├── hex_ros_policy_client/
│   ├── core/
│   │   ├── dual_manip_robot.py              # device composition, read and command
│   │   └── state_machine.py                 # states, transitions, per-tick callbacks
│   ├── device/
│   │   ├── ros_device_base.py               # endpoint creation, stamp resolution
│   │   ├── arm_device.py                    # arm and gripper endpoints
│   │   └── camera_device.py                 # colour and depth endpoints
│   ├── pipeline/
│   │   ├── action/
│   │   │   ├── action_base.py               # anchor store and action interface
│   │   │   ├── action_resolver.py           # increments to absolute values
│   │   │   └── action_window.py             # window, blending, command build
│   │   └── observation/
│   │       ├── frame_assembler.py           # history, bracketing, blending
│   │       ├── primary_assembler.py         # frame at the primary camera
│   │       └── bias_assembler.py            # frame with a fixed bias
│   ├── protocol/
│   │   ├── policy_middleware.py             # Zenoh session, three keys, chunk queue
│   │   └── proto_helper.py                  # frame build and decode
│   ├── struct/
│   │   ├── cmd_struct.py                    # control modes and command types
│   │   ├── device_struct.py                 # observation types
│   │   └── geom_struct.py                   # vectors, quaternions, poses
│   ├── utils/
│   │   ├── common_util/csv_recorder.py      # CSV sink, not wired into the loop yet
│   │   ├── math_util/interpolation.py       # linear interpolation, position limits
│   │   ├── math_util/weighting.py           # recency weighting, exponential average
│   │   ├── ros_util/interface_base.py       # queue helpers
│   │   └── ros_util/ros2_interface.py       # node, parameters, publishers, rate
│   └── dual_manip_policy_client.py          # the node
├── launch/
│   └── ros2/dual_manip_policy_client.launch.py
├── test/                                    # unit tests and one integration harness
├── package.xml
├── setup.py
├── README.md
└── README_cn.md
```

Dependency direction is one way and is enforced by
`test/test_import_direction.py`:

```text
dual_manip_policy_client -> core -> process -> {protocol, device} -> utils -> struct
```

`protocol` and `device` sit at the same height and may not import each other, so
replacing the carrier never reaches the device layer. `struct` is pure data and
is checked by `test/test_struct_purity.py`.

## Tests

Unit tests need no ROS and no hardware: the node, the devices and the transport
are replaced by doubles.

```shell
cd <your_ws>/src/hex_ros_policy_client
python3 -m pytest test/ -q
```

The integration harness runs the client in a process of its own, plays the
device side and the model side in the calling process, and asserts on what
crossed each link:

```shell
python3 test/edge_harness.py --scenario all --budget 30
```

| Scenario | Checks |
|---|---|
| `happy` | Reaches `RUNNING`, observations reach the model, the chunk arrives as the target that was asked for |
| `init_timeout` | Leaves for `EXIT` and logs the timeout |
| `key_stop` | The stop key moves the node to `EXIT` |
| `bad_chunk` | A malformed payload is dropped, the loop survives |
| `stale` | Commands are dropped once observations stop |
| `joint_mismatch` | A joint count mismatch is reported, the node stays alive |
| `empty_device_path` | A missing device table fails cleanly |
| `no_camera` | A table without cameras is refused |
| `idempotent` | Double start and double shutdown are harmless |

Set `HARNESS_VERBOSE=1` to print the output of the client process.

## Extension Points

| Goal | Files to change |
|---|---|
| Add or remove a device, change a topic, image size, `lim_*`, `grav` or `stable_position` | `config/ros2/dual_manip_devices.yaml` only |
| Change a rate, a time limit, a threshold or a Zenoh key | `config/ros2/dual_manip_policy_client.yaml` only |
| Support another action encoding | one entry in `ACTION_RESOLVERS` (`pipeline/action/action_resolver.py`) |
| Change how the window blends samples | `ActionWindowParam` fields and `pipeline/action/action_window.py` |
| Change how observations are assembled | `pipeline/observation/frame_assembler.py` |
| Change the wire format of a frame | `hex_util_zenoh.proto_util.policy_proto_schema` (shape) and `proto_helper.py` (build and decode) |
| Change the carrier | `protocol/policy_middleware.py` only |
| Support another control mode | one entry in `struct/cmd_struct.py` and one row in `device/arm_device.py` |
| Add a device type | a new `device/<name>_device.py` subclassing `RosDeviceBase`, plus one entry in `core/dual_manip_robot.py` |

## Relation to `hex_policy_bridge`

The old package `hex_policy_bridge` stays in place and keeps working. This
package is the entry point for new deployments: the device layer talks ROS topics
instead of vendor SDKs, the node is one class per responsibility, and the policy
frames are a declared contract rather than a set of ad-hoc dictionaries.
