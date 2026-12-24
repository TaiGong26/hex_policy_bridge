# hex_ros_policy_client

[English](README.md) | **中文**

## 目录

- [1. 包的简介](#1-包的简介)
- [2. 快速使用](#2-快速使用)
  - [2.1 快速安装](#21-快速安装)
  - [2.2 启动测试节点/启动节点](#22-启动测试节点启动节点)
  - [2.3 使用流程](#23-使用流程)
  - [2.4 状态机与键盘操作](#24-状态机与键盘操作)
- [3. 工程结构](#3-工程结构)
- [4. 策略通信](#4-策略通信)
  - [通信示例](#通信示例)
- [5. 话题接口](#5-话题接口)
- [6. 参数说明](#6-参数说明)
- [7. 常见排查指南](#7-常见排查指南)

---

## 1. 包的简介

`hex_ros_policy_client` 是面向双臂机器人的模仿学习策略部署客户端，**目前仅支持双臂配置**。它的核心思想是把机器人 ROS 设备话题与 policy server 的 Zenoh 通信解耦，让客户端负责设备接入、观测组装、动作执行和状态管理，policy server 只关心观测帧与动作块协议。主要特性如下：

1. **双臂策略部署**：支持左右双臂的设备接入和控制下发，当前只接受双臂配置；机械臂状态与控制 ROS 话题的收发由 C++ pybind11 模块 `arm_topic_bridge` 完成。
2. **观测发布**：从外部相机 JPEG 压缩话题和双臂状态组装观测，通过 Zenoh 发布给 policy server；相机由外部链路完成采样、处理并输出压缩图像，本包只透传，不做相机驱动或重编码。
3. **动作块执行**：接收 policy server 动作块，按时间戳拆成目标点并在时间窗内加权混合，再转换为双臂控制命令下发。
4. **状态机与安全回稳**：以稳定位为安全休止位，管理设备就绪、回稳、等待、运行和退出；任务结束清空队列并回稳。
5. **设备表与回放测试**：用 YAML 设备表声明双臂、相机、话题和限值，换机器人通常不需要改代码；内置固定轨迹回放测试节点，用于验证观测与动作块链路。
6. **两个 launch**：
    - `dual_manip_policy_bringup.launch.py` 一键启动左右臂驱动、键盘节点和 policy client，`test:=true` 时附带回放测试节点，不启动相机；
    - `dual_manip_policy_client.launch.py` 只启动 policy client 节点，用于已单独启动设备节点或只做 policy server 联调的场景。

整体设计将 ROS 设备接入、观测组装、动作执行和 Zenoh 传输分离，policy server 只需按协议收发观测与动作块，无需关心机器人驱动和 ROS 话题细节。本包支持 **ROS 2 Humble**。

本包可在 500 Hz 控制频率下流畅运行；1 kHz 控制频率取决于 CPU 性能和占用情况。可通过查看机械臂控制话题 `<arm_namespace>/manip_ctrl` 的发布频率确认实际频率。

---

## 2. 快速使用

### 2.1 快速安装

#### Python 包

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

#### 克隆包

```shell
mkdir -p <your_ws>/src
cd <your_ws>/src
git clone https://github.com/hexfellow/hex_ros_msgs.git
git clone https://github.com/hexfellow/hex_ros_policy_client.git
git clone https://github.com/hexfellow/hex_ros_robot_arm.git
git clone https://github.com/hexfellow/hex_ros_teleop_keyboard.git
```

#### 编译

```shell
source /opt/ros/humble/setup.bash
cd <your_ws>
colcon build
source install/setup.bash
```

本分支使用 `ament_cmake` + `ament_cmake_python` 构建，并通过 `pybind11` 编译 `arm_topic_bridge` C++ 扩展模块；构建需要工作区提供 `rclcpp`、`pybind11_vendor` 和 `hex_ros_msgs`。`colcon build` 会同时安装 Python 包和 C++ 扩展。

### 2.2 启动测试节点/启动节点

1. **开启相机节点并发布话题**：
    - 启动你的相机节点，由外部链路完成采样、处理并压缩为 JPEG
    - 发布 `sensor_msgs/msg/CompressedImage`
    - 设备表相机项的 `color_topic` 指向该话题，见[设备表](#设备表)。
2. **启动 policy_bringup**：

   ```shell
   ros2 launch hex_ros_policy_client dual_manip_policy_bringup.launch.py \
       robot_type:=firefly \
       left_robot_host:=<left_robot_ip> left_robot_port:=8439 \
       right_robot_host:=<right_robot_ip> right_robot_port:=9439 \
       test:=false
   ```
   - 正常推理任务运行时使用 `test:=false`
   - 回放测试时使用 `test:=true`，bringup 会同时启动回放测试节点。launch 参数见[参数说明](#6-参数说明)。
3. **启动 policy server**：正常运行时启动 policy server；
    - 如果启用了 replay（第 2 步加了 `test:=true` 或单独启动了回放测试节点），不要再启动 policy server，避免两个对端同时向 `action_topic` 发送动作块
    - 如果你想知道 policy client 与 policy server 如何通过 Zenoh 通信，以及如何对接自己的 policy server，请参考 [4. 策略通信](#4-策略通信)。

启动成功后，按 [2.3 使用流程](#23-使用流程) 接受机器人并开始任务。

### 2.3 使用流程

以下流程适用于 bringup 启动后（包括 `test:=true` 的回放测试节点）的运行与操作。

1. **等待输入就绪**
    - 节点等待设备表中声明的双臂、相机和键盘都上报过数据。
    - 所有源就绪后，日志提示按 `r`（`key_return_stable`）接受机器人。
2. **接受机器人并回稳**
    - 按下 `r` 后，双臂按 `stable_duration_s` 插值到稳定位。
    - 到位或超时后进入 `WAITING`；设备在 `init_timeout_s` 内未上报齐，或稳定位配置无效时，进入 `EXIT`。
3. **开始任务**
    - 在 `WAITING` 下按 `b`（`key_start`）进入 `RUNNING`。
    - 客户端按 `rate_obs_pub` 发布观测，并在 `inference_topic` 上发布 `inference_enabled=true`；其他状态下该开关为 `false`。
4. **接收动作块**
    - policy server（或回放测试节点）通过 `action_topic` 发送动作块（action chunk），包含观测帧 `header`、单步间隔 `chunk_step_interval_ms`、动作模式和左右臂/夹爪动作序列。
    - 动作块必须原样带回触发本次推理的观测 `header`；观测 `header` 由观测处理类的策略决定（见 `pipeline/observation/`，当前策略取主相机时间），不是客户端当前时间。
    - 夹爪动作是归一化值，不是物理开合量。
    - 客户端按动作模式还原绝对目标（`abs` 直接使用，`delta` / `diff` 基于观测锚点还原），再按单步间隔拆成带时间戳的目标点；当前只接受 `arm_ctrl_mode="pos"`。
5. **更新与下发目标**
    - 客户端按 `rate_rtc` 取当前时刻附近时间窗内的目标点，按新旧加权平均得到当前目标。
    - 客户端按 `rate_ros` 把目标发送到左右臂的 `<arm>/manip_ctrl`。
    - 多个动作块在时间上重叠时，在重叠区间内按权重混合，新推理结果平滑接入，不必等待旧轨迹执行完。
6. **结束任务**
    - 在 `RUNNING` 下按 `r` 或达到 `max_episode_s` 后，客户端清空当前任务的动作块、目标和观测历史。
    - 双臂回稳到稳定位，等待下一次任务。
7. **退出**
    - 任意状态按 `q`（`key_exit`）请求退出并释放资源。
    - 详见 [2.4 状态机与键盘操作](#24-状态机与键盘操作)。

### 2.4 状态机与键盘操作

#### 状态机

| 状态 | 含义 | 离开条件 |
|---|---|---|
| `INIT` | 等待各设备与键盘的首个采样，随后等待接受键 | 按下 `key_return_stable`；设备未齐时受 `init_timeout_s` 约束 |
| `RETURN_TO_STABLE` | 向稳定位运动 | 到位、`stable_duration_s` 超时，或稳定位配置无效 |
| `WAITING` | 保持稳定位，等待任务 | 按下 `key_start` |
| `RUNNING` | 发布观测、执行动作块 | 按下 `key_return_stable`，或 `max_episode_s` |
| `EXIT` | 终态，资源释放一次 | — |

- 所有结束都在 `EXIT`，并按 CSV 录制、设备、Zenoh 会话、ROS 接口的顺序释放。
- 畸形动作块、过期观测、键盘急停都不抛异常：只记录日志并继续循环。
- `INIT` 阶段设备超时、按下 `key_exit`，或稳定位配置无效，都会请求进入 `EXIT`。

#### 键盘操作

节点订阅 `teleop_keyboard_state`，按**按下沿**响应，长按不会重复触发。三个动作对应的按键字母由 ROS 参数 `key_return_stable`、`key_start`、`key_exit` 指定，默认分别为 `r`、`b`、`q`；节点据此读取消息中的 `key_<字母>` 字段：

| 按键 | 所在状态 | 动作 |
|---|---|---|
| `r` | `INIT` | 接受机器人并走向稳定位 |
| `b` | `WAITING` | 开始任务，进入 `RUNNING` |
| `r` | `RUNNING` | 结束任务并回到稳定位 |
| `q` | 任意 | 请求退出，释放节点，不做额外回位运动 |

- `init_timeout_s` 只约束设备与键盘采样到齐。到齐之后等待接受键不设时限。

- 结束任务会清空该 episode 积累的一切：动作窗口、锁定的步长、锚点观测，以及无任务期间 policy server 发来的动作块。

---

## 3. 工程结构

本包由节点入口、设备端点、观测/动作流水线、策略中间件和工具模块组成。

### 宏观软件框图

```mermaid
flowchart TD
  ROS["ROS 2 话题"] --> DEV["设备层"]
  KBD["键盘"] --> CLIENT["主循环 + 状态机"]
  DEV --> OBS["观测组帧"] --> MW["PolicyMiddleware"]
  CLIENT -->|inference| MW
  MW <-->|Zenoh| PEER["policy server / 回放"]
  MW -->|动作块| ACT["ActionWindow"] --> CLIENT
  CLIENT --> ROBOT["DualManipRobot"] --> DEV
  DEV <-->|臂话题| BRIDGE["ArmTopicBridge (C++)"]
  BRIDGE <--> ROS
```

`ArmTopicBridge` 在独立 `rclcpp` context、节点和线程中收发机械臂话题；相机、键盘话题和其余逻辑在 Python 侧。policy server 与回放测试节点二选一，共用同一组 Zenoh 键。

### 架构与模块职责
本包只有一个 ROS 节点 `dual_manip_policy_bringup`，由 `DualManipPolicyClient` 统一调度：每拍从 `DualManipRobot` 读取左右臂状态和相机帧，在 `RUNNING` 下由 `PrimaryAssembler` 组装观测并经 `PolicyMiddleware` 发布；同时取出 policy server 返回的动作块，交给 `ActionWindow` 计算控制目标，再经 `DualManipRobot` 下发到机械臂控制话题。

1. **启动入口** `core/dual_manip/dual_manip_policy_bringup.py`
   - 创建 `DataInterface`、`PrimaryAssembler`、`ActionWindow` 和 `DualManipPolicyClient`。
   - 启动主循环，直到状态机进入 `EXIT`。
2. **主循环与状态机** `core/dual_manip/dual_manip_policy_client.py`
   - 按控制节拍采样设备、发布观测、接收动作块并下发控制命令。
   - 状态机负责 `INIT`、`RETURN_TO_STABLE`、`WAITING`、`RUNNING`、`EXIT` 之间的切换。
3. **设备管理** `core/dual_manip/dual_manip_robot.py`
   - 读取设备表，按 `cameras` 和 `arms` 创建设备对象。
   - 汇总设备状态，并把控制目标路由给对应机械臂。
4. **ROS 设备端点与 C++ 话题桥** `device/`、`include/hex_ros_policy_client/`、`src/`
   - `arm_device.py`：机械臂与夹爪设备端点；通过 `ArmTopicBridge` 获取最新机械臂状态并发布控制命令。
   - `camera_device.py`：订阅并透传 JPEG 压缩图像话题，不做图像处理。
   - `include/hex_ros_policy_client/arm_topic_bridge.hpp`、`src/arm_topic_bridge.cpp`：通过 pybind11 导出 `hex_ros_policy_client.arm_topic_bridge` 模块；桥内部使用独立的 `rclcpp` context、节点和线程订阅 `<arm_namespace>/manip_state`、发布 `<arm_namespace>/manip_ctrl`，只负责状态拷贝和消息发布。控制模式检查、MIT 位置限幅和夹爪反归一化仍在 Python 侧。
   - `HexArmDevice` 按设备表的 `ros_cfg` 和限值创建 `ArmTopicBridge`，调用 `get_last_states()`、`publish()` 和 `stop()`；相机与键盘话题仍由 Python 侧处理。
5. **观测组装** `pipeline/observation/`
   - 保存相机和机械臂历史样本。
   - 按主相机时间戳对齐并插值，生成一帧供 policy server 使用的观测数据。
6. **动作执行** `pipeline/action/`
   - 把动作块还原为绝对目标，并按时间戳拆成目标点。
   - 在时间窗内按新旧加权平均，得到当前控制目标。
7. **策略通信** `protocol/`
   - `policy_middleware.py`：管理 Zenoh 会话、三个策略键和动作块队列。
   - `proto_helper.py`：在内部数据和协议帧之间转换。
8. **通用工具** `utils/common_util/`
   - `csv_recorder.py`：CSV 录制门面。
   - `csv_worker.py`：后台写盘进程。
   - 其他目录见下方目录树。

### 目录

```text
hex_ros_policy_client/
├── config/
│   └── ros2/
│       ├── dual_manip_devices.yaml          # 机械臂、相机、话题、限值
│       └── dual_manip_policy_client.yaml    # 频率、时间限制、Zenoh 键名
├── include/
│   └── hex_ros_policy_client/
│       └── arm_topic_bridge.hpp             # C++ 机械臂话题桥头文件
├── src/
│   └── arm_topic_bridge.cpp                 # C++ pybind11 机械臂话题桥实现
├── scripts/
│   └── dual_manip_policy_bringup            # 节点启动入口
├── hex_ros_policy_client/
│   ├── core/
│   │   ├── dual_manip/
│   │   │   ├── dual_manip_policy_bringup.py # 节点入口
│   │   │   ├── dual_manip_policy_client.py  # 主循环、状态机
│   │   │   └── dual_manip_robot.py          # 设备组合、读取与下发
│   │   └── state_machine.py                 # 状态、迁移、每拍回调
│   ├── device/
│   │   ├── ros_device_base.py               # 端点创建、时间戳解析
│   │   ├── arm_device.py                    # 机械臂与夹爪端点
│   │   └── camera_device.py                 # JPEG 压缩图像话题透传端点
│   ├── pipeline/
│   │   ├── action/
│   │   │   ├── action_base.py               # 参考状态与动作接口
│   │   │   ├── action_resolver.py           # 增量还原为绝对值
│   │   │   └── action_window.py             # 时间窗、混合、命令构造
│   │   └── observation/
│   │       ├── frame_assembler.py           # 历史、夹逼、混合
│   │       ├── primary_assembler.py         # 以主相机为基准组帧
│   │       └── bias_assembler.py            # 固定偏置组帧
│   ├── protocol/
│   │   ├── policy_middleware.py             # Zenoh 会话、三条键、收块队列
│   │   └── proto_helper.py                  # 组帧与解帧
│   ├── struct/
│   │   ├── cmd_struct.py                    # 控制模式与命令类型
│   │   ├── device_struct.py                 # 观测类型
│   │   └── geom_struct.py                   # 向量、四元数、位姿
│   └── utils/
│       ├── common_util/
│       │   ├── csv_recorder.py              # CSV 录制门面
│       │   └── csv_worker.py                # 后台写盘进程
│       ├── math_util/
│       │   ├── interpolation.py             # 线性插值、位置限幅
│       │   ├── weighting.py                 # 新近加权、指数平均
│       │   └── time_util.py                 # 时间单位转换
│       └── ros_util/
│           ├── interface_base.py            # 队列辅助
│           └── ros2_interface.py            # 节点、参数、发布器、节拍
├── launch/
│   └── ros2/
│       ├── dual_manip_policy_bringup.launch.py
│       └── dual_manip_policy_client.launch.py
├── test/
│   └── test_dual_manip_fold_towel.py        # 回放测试节点
├── traj/
│   └── traj_daul_manip_fold_towel.json      # 回放测试轨迹
├── CMakeLists.txt
├── package.xml
├── setup.py
├── README.md
└── README_cn.md
```

---

## 4. 策略通信

客户端通过 [hex_util_zenoh](https://github.com/hexfellow/hex_util_zenoh) 的 `HexZenohNode` 与 policy server 在三条 Zenoh 键上通信。帧结构、字段语义以及 `pack` / `unpack` / `check_frame` 的用法以 [hex_util_zenoh](https://github.com/hexfellow/hex_util_zenoh) 仓库的 `docs/policy_protocol.md` 为准，本章只说明本包的通信行为和 policy server 对接方式。

#### 通信键

| 方向 | 参数 | 默认键 | 帧类型 | 发布/接收规则 |
|---|---|---|---|---|
| 发布 | `observation_topic` | `policy/dual/observation` | `ObservationFrame` | 仅在 `RUNNING` 状态下按 `rate_obs_pub` 发布 |
| 发布 | `inference_topic` | `policy/dual/inference` | `InferenceFrame` | 按 `rate_obs_pub` 发布；仅 `RUNNING` 时 `inference_enabled=true` |
| 订阅 | `action_topic` | `policy/dual/action` | `DualArmActionManipFrame` | 接收 policy server 动作块；非 `RUNNING` 时按 `rate_rtc` 清空队列 |

- 三条键由 `config/ros2/dual_manip_policy_client.yaml` 配置，policy server 必须使用相同键名。
- 观测帧的 `camera` 键取自设备表 `cameras` 段的设备名（当前默认表为 `overhead`、`left_wrist`、`right_wrist`），`arm` 键取自 `arms` 段的设备名（默认 `left`、`right`）；动作块的 `arm` / `grip` 键必须与 `arms` 段的设备名一致。
- 观测帧 `header` 由观测处理类的策略决定（见 `pipeline/observation/`，当前策略取主相机时间），不是客户端当前时间；动作块必须原样带回触发本次推理的观测 `header`，不能重新生成时间戳。
- 观测帧图像中的 `width` / `height` 字段暂不使用，客户端固定发送 `0`；policy server 不要依赖这两个字段，需要时请从 JPEG 头部解析。
- `inference_enabled=false` 时客户端不发布观测；非 `RUNNING` 状态下收到的动作块会被周期清空。

#### 动作块接收规则

- 当前只接受 `arm_ctrl_mode="pos"`；
    - `action_mode` 支持 `abs`、`delta`、`diff`
    - policy server 在增量模式（`delta` / `diff`）下传递的 `header` 与本地已发布观测历史缓存的时间差不得超过 `state_match_tolerance`；超过时丢弃该动作块，绝对模式不使用该容差。
- 动作块中的 `arm` / `grip` 键必须与设备表 `arms` 段的设备名一致；不一致时 `abs` 动作块会在路由阶段被丢弃（`[ctrl.route/unknown_device]`），`delta` / `diff` 动作块还会因找不到观测锚点被丢弃（`[chunk.push/invalid]`）。
- `chunk_step_interval_ms` 是单个 action chunk 中相邻 action 之间的时间间隔 [ms]，按 `round(1000 / 控制频率)` 计算（如 30 Hz 对应 33 ms）；每个 episode 的首个有效动作块会锁定该值，后续块修改不会生效。
- 夹爪动作是归一化值，不是物理开合量；设备表 `grip_cfg.lim_pos` 把 `[-1, 1]` 映射到物理位置，`0` 不是设备表里的稳定位 `0.5`。
- 动作块队列最多保存 100 帧；多个动作块在时间上重叠时，由动作窗口按时间拆分并按新旧权重混合，新块不需要等待旧块执行完。
- 切出 `RUNNING` 或结束任务会清空动作块队列、动作窗口、已锁定步长和观测锚点。

#### 对接 policy server

1. 按 [hex_util_zenoh](https://github.com/hexfellow/hex_util_zenoh) 仓库的 `docs/policy_protocol.md` 组装和解析帧，用 `pack` / `unpack` 编解码，用 `check_frame` 检查必需字段。
2. 用 `HexZenohNode()` 启动会话，订阅 `observation_topic` 和 `inference_topic`，并对 `action_topic` 调用 `create_pub`。
3. 收到新观测且 `inference_enabled=true` 时触发推理；将观测帧 `header` 原样填入动作块 `header`，组装 `DualArmActionManipFrame` 后调用 `node.pub("policy/dual/action", pack(frame))`。
4. 按当前 episode 的控制频率填写 `chunk_step_interval_ms`，并保持动作块在时间上连续覆盖，避免动作窗口出现断档。

#### 通信示例

`test/test_dual_manip_fold_towel.py` 中的 `run_replay()` 与 `encode_proto_action()` 使用相同的收发和组帧逻辑；其中 `encode_proto_action()` 演示了如何把 `(T, D)` 动作数组按臂和夹爪拆成 `(steps, dof)` 矩阵。下面是最小自包含示例（policy server 输出用占位矩阵代替）：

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
        "chunk_step_interval_ms": 33,  # 单个 action chunk 中相邻 action 的间隔 [ms]（30 Hz 下为 33 ms）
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
    # 用 policy server 输出替换这里的示例矩阵，形状为 (steps, dof)；8 步为示例块长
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

- 示例中的 8 步是示例动作块长度；33 ms 对应 30 Hz 控制频率下单个 action chunk 中相邻 action 的间隔（`chunk_step_interval_ms = round(1000 / 控制频率)`）。
- 夹爪动作是归一化值，不是物理开合量；示例中的 `0.5` 是设备表里的稳定位，`0` 不是稳定位 `0.5`。
- 每个 episode 的首块步长会锁定，后续块改步长不会生效；动作块 `header` 必须原样使用 `obs["header"]`（由观测处理策略决定，当前为主相机时间）。
- `inference_enabled=false` 时 `on_observation()` 不发布动作块；退出时调用 `node.close()`。

#### 回放测试节点

回放测试节点由 bringup launch 的 `test:=true` 启动，`test` 默认为 `false`：

```shell
ros2 launch hex_ros_policy_client dual_manip_policy_bringup.launch.py \
    robot_type:=firefly \
    left_robot_host:=<left_robot_ip> left_robot_port:=8439 \
    right_robot_host:=<right_robot_ip> right_robot_port:=9439 \
    test:=true
```

bringup 会传入包内轨迹；回放节点固定使用 `BLOCK_LEN=8`、`STRIDE=1`、`OBS_TIMEOUT=1800.0`、`PROTO_ACTION_MODE=abs`、`PROTO_ARM_CTRL_MODE=pos`，每收到一帧新观测且 `inference_enabled=true` 时发布一个动作块；`rclpy` 只负责 `traj_json` 参数、日志和生命周期。

#### 自定义观测处理与动作块

这是高级自定义行为，需要修改包内源码并重新编译/安装；普通使用只需使用默认的 `PrimaryAssembler` 与 `ActionWindow`，并修改设备表和参数 YAML。`core/dual_manip/dual_manip_policy_bringup.py` 是组装入口，负责创建观测处理对象和动作块处理对象并传给 `DualManipPolicyClient`。

1. **观测处理**
    - 继承 `hex_ros_policy_client.pipeline.observation.BaseAssembler`，实现 `get_obs() -> DeviceObservationFrame | None`，返回带有 `stamp_ns`、`camera` 和 `arm` 的帧。
    - 可直接使用基类提供的 `push_camera()`、`push_arm()`、`reset()`、`arrived_names()`、`sample_ages()`，以及 `_camera_at()`、`_arm_at()` 等辅助方法。
    - 可参考现有的 `PrimaryAssembler` 和 `BiasAssembler` 实现。
    - 在 `dual_manip_policy_bringup.py` 中用自定义类替换 `PrimaryAssembler(...)`。
2. **主相机名**
    - 默认的 `PrimaryAssembler` 在 `dual_manip_policy_bringup.py` 中写死 `primary_camera="overhead"`，当前没有对应的 ROS 参数或 launch 参数。
    - 如果设备表修改了 `overhead` 这个 camera key，需要同步修改该参数为新 key。
    - 如果需要其他对齐策略，改用自定义观测处理类。
3. **动作块处理**
    - 继承 `hex_ros_policy_client.pipeline.action.ActionBase`，实现 `push_chunk(chunk: dict) -> bool` 和 `get_target(query_offset_ns: int | None = None) -> ControlIntent | None`。
    - 可使用基类提供的 `push_obs()`、`_match_reference_state()` 和 `reset()` 管理观测锚点缓存。
    - 返回的 `ControlIntent` 中 `arm` / `grip` 的设备名必须与设备表 `arms` 段一致。
    - 在 `dual_manip_policy_bringup.py` 中用自定义类替换 `ActionWindow(...)`。
    - 如果只需要调整时间窗参数，可直接修改 `ActionWindowParam` 的 `window_steps`、`queue_capacity`、`decay` 和 `state_match_tolerance_ns`；默认 `ActionWindow` 当前只接受 `arm_ctrl_mode="pos"`。
4. **接口与协议约束**
    - 观测处理需要保持客户端调用的接口：`push_camera()`、`push_arm()`、`get_obs()`、`sample_ages()`、`arrived_names()`、`reset()`。
    - 动作块处理需要保持客户端调用的接口：`push_chunk()`、`push_obs()`、`get_target()`、`reset()`。
    - 如果自定义观测的 `header` 策略或动作块协议语义发生变化，policy server 和动作块发送方必须按相同策略配合。

---

## 5. 话题接口

| 方向 | 话题 | 类型 | 说明 |
|---|---|---|---|
| 订阅 | `<arm_namespace>/manip_state` | `hex_ros_msgs/msg/HexRosRoboManipStateStamped` | 单臂的关节与夹爪状态 |
| 订阅 | `<camera_namespace>/image_color_raw/compressed` | `sensor_msgs/msg/CompressedImage` | 外部已处理并压缩为 JPEG 的彩色图像话题，本包只透传 |
| 订阅 | `teleop_keyboard_state` | `hex_ros_msgs/msg/HexRosTeleopKeyboardStateStamped` | 键盘状态，用于操作按键 |
| 发布 | `<arm_namespace>/manip_ctrl` | `hex_ros_msgs/msg/HexRosRoboManipCtrlStamped` | 单臂的关节命令 |

- `<arm_namespace>` 与 `<camera_namespace>` 取自设备表中的 `namespace`。
- 机械臂 `<arm_namespace>/manip_state` 与 `<arm_namespace>/manip_ctrl` 由 C++ `arm_topic_bridge` 处理；相机与键盘话题仍由 Python 侧处理。
- 相机话题由外部相机链路提供，内容需是已经处理并压缩为 JPEG 的彩色图像；`policy_client` 内部只透传该话题，不负责相机驱动或图像编码，也不支持深度话题。
- 设备表声明深度话题会在启动时被拒绝。
- 策略通信使用 Zenoh 键名而非 ROS 话题，见[策略通信](#4-策略通信)。

---

## 6. 参数说明

### 策略节点参数

所有取值位于 `config/ros2/dual_manip_policy_client.yaml`。每项都在启动时声明，缺项会导致节点停止启动。下表只列速查说明；参数的详细含义、生效条件和超时行为以该 YAML 文件中的注释为准。

| 参数 | 默认值 | 说明 |
|---|---|---|
| `rate_ros` | `1000.0` | 控制循环频率 [Hz] |
| `rate_obs_pub` | `33.0` | 观测发布频率 [Hz]，按计数器分频 |
| `rate_rtc` | `100.0` | 动作目标更新、相机采样与动作块清理频率 [Hz] |
| `rate_keyboard` | `100.0` | 键盘读取频率 [Hz]，按计数器分频 |
| `rate_csv_write` | `100.0` | CSV 最大写入频率 [Hz]，按 `rate_ros` 分频；`0` 或大于等于 `rate_ros` 时每个控制节拍都写 |
| `stable_duration_s` | `3.0` | 插值到稳定位的时长 [s] |
| `arrive_threshold` | `0.05` | 到位判据，单臂关节范数阈值 [rad] |
| `init_timeout_s` | `5.0` | 收集各设备与键盘首个采样的时限 [s] |
| `max_episode_s` | `0.0` | 单次任务最长时长 [s]，`0` 表示不限 |
| `max_sample_age_ms` | `100.0` | 观测源样本基础年龄上限 [ms]；`RUNNING` 下任一设备或相机最新样本年龄超过 5 倍该值时告警并暂停控制下发，详见配置注释 |
| `camera_sync_tolerance_ms` | `40.0` | 当前观测对齐策略（以主相机为基准，当前为 `overhead`）下主相机与其他相机允许的最大时间误差 [ms]，详见配置注释 |
| `state_match_tolerance` | `40.0` | policy server 在增量模式（`delta`/`diff`）下传递的 `header` 与本地已发布观测历史缓存允许的最大时间误差 [ms]，用于还原绝对控制指令，详见配置注释 |
| `observation_topic` | `policy/dual/observation` | 观测链路的 Zenoh 键名 |
| `inference_topic` | `policy/dual/inference` | 使能链路的 Zenoh 键名 |
| `action_topic` | `policy/dual/action` | 动作块链路的 Zenoh 键名 |
| `key_return_stable` | `r` | 接收机器人或结束任务回到稳定位 |
| `key_start` | `b` | 开始任务，`WAITING` 进入 `RUNNING` |
| `key_exit` | `q` | 退出节点，不做额外回位运动 |
| `recorder_enable` | `false` | 是否启用 CSV 录制 |
| `recorder_dir` | `""` | CSV 录制根目录；默认为空，表示不录制；启用录制时需改为本机可写目录 |
| `device_path` | `""` | 设备表路径；launch 会动态解析包内默认设备表并传入 |

### Launch 参数

`dual_manip_policy_bringup.launch.py` 的参数如下。

| 参数 | 默认值 | 说明 |
|---|---|---|
| `robot_type` | `firefly` | `archer` 或 `firefly`，决定使用哪个臂驱动 |
| `left_robot_host` / `left_robot_port` | 见 launch | 左臂控制器地址与 WebSocket 端口 |
| `right_robot_host` / `right_robot_port` | 见 launch | 右臂控制器地址与 WebSocket 端口 |
| `left_robot_grip_type` / `right_robot_grip_type` | `gr100` | `gp100`、`gp80`、`gr100` 或 `empty` |
| `device_path` | 由 launch 动态解析 | 默认指向包内 `config/ros2/dual_manip_devices.yaml`，通常无需手动指定 |
| `test` | `false` | 是否同时启动回放测试节点 |

### 设备表

`config/ros2/dual_manip_devices.yaml` 声明 `cameras` 与 `arms` 两个段。
段内设备名同时就是 policy server 使用的字段名：`cameras` 下的设备名对应观测帧 `camera` 的键，`arms` 下的设备名对应观测帧 `arm` 及动作块 `arm` / `grip` 的键；动作块中的 `arm` / `grip` 键必须与 `arms` 段的设备名一致。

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
      ctrl_mod: "mit"            # mit 或 jnt
      lim_vel: 0.5               # [jnt] 关节速度限 [rad/s]
      lim_acc: 50.0              # [jnt] 关节加速度限 [rad/s^2]
      # 危险参数：MIT 单步位置限幅 [rad]，过大可能导致剧烈运动或设备损坏
      err_limit: 0.1
      grav: [0.0, 0.0, -9.81]    # [mit/jnt] 重力向量 [m/s^2]
      stable_position: [0.0, -1.5, 3.0, 0.0, 0.0, 0.0]  # [mit/jnt] 稳定位 [rad]
      # 危险参数：MIT 关节刚度/阻尼参数，kp 或 kd 不当可能导致剧烈运动或设备损坏
      kp: [50.0, 50.0, 50.0, 50.0, 20.0, 20.0]
      kd: [2.5, 2.5, 2.5, 2.5, 1.0, 1.0]

    grip_cfg:
      lim_pos: [0.0, 0.70]       # [pos] 归一化 [-1, 1] 目标到物理位置的范围
      lim_vel: 1.0               # [pos] 夹爪速度限
      lim_eff: 1.0               # [pos] 写入夹爪 jnt.eff 的前馈力
      stable: 0.5                # [pos] 回稳夹爪目标，归一化
```

- `ctrl_mod` 取 `mit` 或 `jnt`。
- `mit` 模式使用 `err_limit`、`kp`、`kd`；
- `jnt` 模式使用 `lim_vel`、`lim_acc`；
- `grav` 与 `stable_position` 在两种模式下都会写入控制消息。
- 夹爪当前只支持 `pos` 模式，`lim_pos` 把 `[-1, 1]` 归一化目标映射到物理位置，`lim_eff` 写入 `jnt.eff`。
- `stable_position` 必须配置，且关节数必须与机械臂上报的关节数一致；
- 相机项填写外部已经处理好并压缩为 JPEG 的彩色图像话题，本包只透传，暂不支持深度话题。

---

## 7. 常见排查指南

### 仅启动客户端联调

```shell
ros2 launch hex_ros_policy_client dual_manip_policy_client.launch.py
```

- 用 `ros2 topic list/echo/hz` 确认 `<arm>/manip_state`、`<camera>/image_color_raw/compressed`、`teleop_keyboard_state`、`<arm>/manip_ctrl` 正常。
- policy server 用 `HexZenohNode()` 订阅 `policy/dual/observation`、`policy/dual/inference`，发布 `policy/dual/action`；键名由 `observation_topic`、`inference_topic`、`action_topic` 配置。
- `inference_enabled` 仅 `RUNNING` 为 `true`；状态见日志 `entering state <STATE>`。

### CSV 录制

`recorder_enable` 默认 `false`，`recorder_dir` 默认 `""`。在 `config/ros2/dual_manip_policy_client.yaml` 将 `recorder_enable` 设为 `true`，并将 `recorder_dir` 改为本机可写目录；`recorder_dir` 为空时不录制。
日志关键字：`csv recorder root:`、`csv recorder started:`、`csv recorder stopped:`。

### 故障排查

| 现象 | 日志关键字 | 原因 / 参数 |
|---|---|---|
| 停留在 `INIT` 状态 | `sources did not report within`、`sources ready, press ...` | 设备/键盘首采样未齐，查 `device_path` 和 `init_timeout_s`；或等待 `key_return_stable` 上升沿 |
| 停留在 `WAITING` 状态 | `entering state WAITING` | 等待 `key_start` 上升沿 |
| 回稳时直接退出 | `[arm.<name>/stable_shape]`、`[arm.<name>/stable_not_ready]`、`entering state EXIT` | `stable_position` 长度与机械臂上报关节数不一致，或设备表缺少 `stable_position`；记录 warning 后直接请求退出 |
| 无控制输出 | `Timestamp expired : ...`、`[chunk.target/queue_empty] ...`、`[arm.<name>/send_ctrl] ...`、`[ctrl.route/unknown_device] ...` | 样本超时 `max_sample_age_ms × 5`；时间窗无目标点（需 `HEX_LOG_LEVEL=debug`）；机械臂无状态；动作块设备名不在设备表 `arms` 中，查 `device_path` 与 `arms` 键名 |
| 动作块被丢弃 | `[frame.schema/schema_invalid]`、`[chunk.queue/full]`、`chunk skipped: decode failed`、`[chunk.push/invalid]`、`[chunk.push/step_*]`、`[chunk.anchor/*]` | 查 `arm_ctrl_mode=pos`、`action_mode`、`dof`、步长、`state_match_tolerance`、队列容量 100 |
| 观测帧被丢弃 | `[obs.assemble/source_missing]`、`[obs.assemble/camera_sync]`、`frame skipped: observation assembly strategy rejected frame generation` | 查相机/臂话题；相机时间偏差 `camera_sync_tolerance_ms` |
| `inference_enabled` 持续为 `false` | `entering state ...`、`task started: ...` | 仅 `RUNNING` 为 `true`；查 `key_start` 上升沿、`inference_topic` |
| 未生成 CSV | 无 `csv recorder root:` | 查 `recorder_enable`、`recorder_dir`；`recorder_dir` 为空时不录制 |
