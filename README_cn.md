# hex_ros_policy_client — 模仿学习策略部署客户端

**中文** | [English](README.md)

## 目录

- [概述](#概述)
- [快速开始](#快速开始)
- [安装](#安装)
- [话题](#话题)
- [参数](#参数)
- [设备表](#设备表)
- [策略链路](#策略链路)
- [状态机](#状态机)
- [键盘操作](#键盘操作)
- [工程结构](#工程结构)
- [测试](#测试)
- [扩展点](#扩展点)
- [与 `hex_policy_bridge` 的关系](#与-hex_policy_bridge-的关系)

## 概述

`hex_ros_policy_client` 把模仿学习策略部署到双臂机器人上。它把 ROS 设备转换
为话题，把组装好的观测通过 Zenoh 送给模型侧，并执行模型返回的动作块。

它提供：

- 每个策略节拍一帧观测，由所有声明的相机与机械臂组装而成；
- 重叠动作块的时间窗执行与可配置混合；
- 以稳定位为安全休止位的五状态状态机；
- 用 YAML 声明机械臂、相机及其话题的设备表，换机器人不需要改代码。

节点是一个独立的 ROS 2 进程，模型侧是外部对端，按
[策略链路](#策略链路)中定义的帧通信。

本包支持 **ROS 2 Humble** 与 Python 3.10。

## 快速开始

> 先完成[安装](#安装)。设备侧必须先运行：`hex_ros_robot_arm` 提供
> `<arm>/manip_state` 并消费 `<arm>/manip_ctrl`，`hex_ros_camera` 提供
> `<camera>/image_color_raw`，`hex_ros_teleop_keyboard` 提供
> `teleop_keyboard_state`。

### 1. 检查两份 YAML

| 文件 | 内容 |
|---|---|
| `config/ros2/dual_manip_policy_client.yaml` | 循环频率、时间限制、策略链路键名 |
| `config/ros2/dual_manip_devices.yaml` | 机械臂、相机、话题与物理限值 |

参数或设备项缺失时节点拒绝启动，因此写错会立即停下，而不是悄悄使用默认值。

### 2. 启动

一条命令拉起全部：双臂驱动、键盘节点、客户端。

```shell
ros2 launch hex_ros_policy_client dual_manip_policy_bringup.launch.py \
    robot_type:=firefly \
    left_robot_host:=172.25.0.81 left_robot_port:=8439 \
    right_robot_host:=172.25.0.81 right_robot_port:=9439
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `robot_type` | `firefly` | `archer` 或 `firefly`，决定使用哪个臂驱动 |
| `left_robot_host` / `left_robot_port` | `172.25.0.81` / `8439` | 左臂控制器地址与 WebSocket 端口 |
| `right_robot_host` / `right_robot_port` | `172.25.0.81` / `9439` | 右臂控制器地址与 WebSocket 端口 |
| `left_robot_grip_type` / `right_robot_grip_type` | `empty` | `gp100`、`gp80`、`gr100` 或 `empty` |
| `device_path` | `<share>/config/ros2/dual_manip_devices.yaml` | 设备表路径 |
| `recorder_dir` | `""` | 录制文件目录，留空表示不录制 |

每个驱动被推入各自的命名空间，因此驱动话题是 `/left/manip_state`、
`/left/manip_ctrl` 以及右侧同名话题，正好与设备表的 `namespace` 对应。

相机**不由该 launch 启动**：RealSense 驱动在旁边自行运行，把设备表中相机一项
的 话题指向它发布的彩色流即可。客户端在 `INIT` 里会像等待其他源一样等待相机。

只启动客户端可用 `dual_manip_policy_client.launch.py`，它只接受 `device_path` 与
`recorder_dir` 两个参数。

### 3. 开始任务

所有设备都上报过一次、且机械臂已处于稳定位后，节点进入 `WAITING`。模型侧随后
发送一个动作块，节点进入 `RUNNING`，详见[策略链路](#策略链路)。

## 安装

### 前置条件

- 已安装 **ROS 2 Humble** 与 `colcon`，以及本节点消费的消息包。
- Python 3.10 与 `pip3`。
- 可访问的模型侧对端，且能收发[策略链路](#策略链路)的帧。

### 1. 安装 Python 依赖

以下版本是本包验证时使用的版本：

```shell
pip3 install \
    numpy==2.2.6 \
    PyYAML==5.4.1 \
    opencv-python==4.12.0.88 \
    msgpack==1.2.4 \
    eclipse-zenoh==1.10.2
```

运行测试还需：

```shell
pip3 install pytest==6.2.5
```

`numpy`、`PyYAML`、`opencv-python` 也有 ROS 包形式（`python3-numpy`、
`python3-yaml`、`python3-opencv`），版本兼容时用 `apt` 安装等价。`eclipse-zenoh`
与 `msgpack` 没有对应的 apt 包，必须通过 `pip3` 安装。

### 2. 创建工作空间

```shell
mkdir -p <your_ws>/src
cd <your_ws>/src
```

### 3. 克隆 ROS 包

```shell
git clone https://github.com/hexfellow/hex_ros_msgs.git
git clone https://github.com/hexfellow/hex_ros_policy_client.git
git clone https://github.com/hexfellow/hex_ros_robot_arm.git
git clone https://github.com/hexfellow/hex_ros_camera.git
git clone https://github.com/hexfellow/hex_ros_teleop_keyboard.git
```

三个工具包 `hex_util_msg`、`hex_util_ros`、`hex_util_zenoh` 以 `pkg/<name>` 形式
放在同一工作空间，需一起编译。

### 4. 编译

```shell
source /opt/ros/humble/setup.bash
cd <your_ws>
colcon build --symlink-install
source install/setup.bash
```

## 话题

| 方向 | 话题 | 类型 | 说明 |
|---|---|---|---|
| 订阅 | `<arm>/manip_state` | `hex_ros_msgs/msg/HexRosRoboManipStateStamped` | 单臂的关节与夹爪状态 |
| 订阅 | `<camera>/image_color_raw` | `sensor_msgs/msg/Image` | 单相机的彩色图像 |
| 订阅 | `teleop_keyboard_state` | `hex_ros_msgs/msg/HexRosTeleopKeyboardStateStamped` | 键盘状态，用于急停键 |
| 发布 | `<arm>/manip_ctrl` | `hex_ros_msgs/msg/HexRosRoboManipCtrlStamped` | 单臂的关节命令 |

`<arm>` 与 `<camera>` 取自设备表中的 `namespace`。策略链路使用的是 Zenoh 键名而
非 ROS 话题，见[策略链路](#策略链路)。

## 参数

所有取值位于 `config/ros2/dual_manip_policy_client.yaml`。每项都在启动时声明，
缺项会导致节点停止启动。

| 参数 | 默认值 | 说明 |
|---|---|---|
| `rate_ros` | `1000.0` | 控制循环频率 [Hz] |
| `observation_rate_hz` | `30.0` | 观测发布频率 [Hz]，按计数器分频 |
| `stable_duration_s` | `2.0` | 插值到稳定位的时长 [s] |
| `arrive_threshold` | `0.05` | 到位判据，单臂关节范数阈值 [rad] |
| `init_timeout_s` | `5.0` | 收集各设备首个采样的时限 [s] |
| `max_episode_s` | `120.0` | 单次任务最长时长 [s]，`0` 表示不限 |
| `data_freshness_ms` | `40.0` | 观测超过该年龄即视为过期 [ms] |
| `observation_topic` | `policy/observation` | 观测链路的 Zenoh 键名 |
| `inference_topic` | `policy/inference` | 使能链路的 Zenoh 键名 |
| `action_topic` | `policy/action` | 动作块链路的 Zenoh 键名 |
| `key_online` | `s` | 反馈到齐后接受机器人的上线键 |
| `key_start` | `b` | 开始任务键，`WAITING` 进入 `RUNNING` |
| `key_end` | `e` | 结束任务键，回到稳定位 |
| `key_exit` | `q` | 退出键，不做额外回位运动 |
| `recorder_dir` | `""` | 录制文件目录，已声明但当前未消费 |
| `device_path` | `""` | 设备表路径，由 launch 文件传入 |

## 设备表

`config/ros2/dual_manip_devices.yaml` 声明两个段。段名与设备名可自由命名；设备名
同时就是策略链路上的模型字段名。

```yaml
arms:
  left:
    ros_cfg:
      namespace: left
      subscribers: {state_topic: manip_state}
      publishers: {ctrl_topic: manip_ctrl}
    arm_cfg:
      lim_vel: 0.5              # 关节速度限 [rad/s]
      lim_acc: 50.0             # 关节加速度限 [rad/s^2]
      grav: [0.0, 0.0, -9.81]   # 重力向量 [m/s^2]
      stable_position: [0.0, -1.5, 3.0, 0.0, 0.0, 0.0]   # [rad]
      kp: [50.0, 50.0, 50.0, 50.0, 20.0, 20.0]
      kd: [2.5, 2.5, 2.5, 2.5, 1.0, 1.0]
    grip_cfg:
      lim_pos: [0.0, 0.70]      # 夹爪行程，归一化
      lim_vel: 1.0
      lim_eff: 1.0

cameras:
  overhead:
    ros_cfg:
      namespace: overhead
      subscribers: {color_topic: image_color_raw, depth_topic: null}
    crop_mode: cover            # cover 或 resize
    resize_w: 128               # 像素
    resize_h: 128               # 像素
    jpeg_quality: 90
```

`stable_position` 的关节数必须与机械臂上报的关节数一致；不一致会告警并跳过稳定位
下发，此时节点靠时长而非到位判定离开 `RETURN_TO_STABLE`。

## 策略链路

三条 Zenoh 键承载策略流量。帧用 `msgpack` 编码，形状定义在
`hex_util_zenoh.proto_util.policy_proto_schema`。

### 观测，`<observation_topic>`

| 字段 | 类型 | 说明 |
|---|---|---|
| `header` | `{secs, nsecs}` | 该帧描述的瞬时时刻 |
| `camera` | `{name: {rgb, depth}}` | `rgb` 为 `{encoding, width, height, data}`；`depth` 可为 `null` |
| `arm` | `{name: {pos, vel, eff, pose, grip_pos, grip_vel, grip_eff}}` | 关节向量与末端位姿 |

`encoding` 取 `jpeg`（彩色）与 `mono16`（深度）。帧按主相机的瞬时时刻组装，因此
各相机发布频率要足够高，使其时间戳落在容差内。

### 使能，`<inference_topic>`

| 字段 | 类型 | 说明 |
|---|---|---|
| `inference_enabled` | `bool` | 仅当节点处于 `RUNNING` 时为 `true` |

### 动作块，`<action_topic>`

| 字段 | 类型 | 说明 |
|---|---|---|
| `header` | `{secs, nsecs}` | 该块的参考时刻 |
| `chunk_step_interval_ms` | `int` | 单步时长 [ms] |
| `action_mode` | `str` | `abs`、`delta` 或 `diff` |
| `arm_ctrl_mode` | `str` | `pos` 或 `ee`；动作块不接受 `mit` |
| `arm` | `{name: [[float]]}` | 形状为 `(steps, dof)` 的矩阵 |
| `grip` | `{name: [[float]]}` | 形状为 `(steps, 1)` 的矩阵 |

可用模式组合：`(pos, abs)`、`(pos, delta)`、`(pos, diff)`、`(ee, abs)`、
`(ee, delta)`。`dof` 必须等于设备表的关节数；`chunk_step_interval_ms` 在单个
episode 的首个块锁定，后续声明不同步长的块会被丢弃。

一个块覆盖 `(steps - 1) * 步长`。要保持时间窗不空，发布周期不要超过
`(steps + 1) * 步长`；超过该间隔的断档会让节点以"观测过期"为由丢弃命令。

## 状态机

| 状态 | 含义 | 离开条件 |
|---|---|---|
| `INIT` | 等待各设备的首个采样，随后等待上线键 | 按下上线键；设备未齐时受 `init_timeout_s` 约束 |
| `RETURN_TO_STABLE` | 向稳定位运动 | 到位或 `stable_duration_s` |
| `WAITING` | 保持稳定位，等待任务 | 按下开始键 |
| `RUNNING` | 发布观测、执行动作块 | 按下结束键，或 `max_episode_s` |
| `EXIT` | 终态，资源释放一次 | — |

所有结束都收敛到 `EXIT`，并按设备、Zenoh 会话、ROS 节点的顺序释放。畸形动作块、
过期观测、键盘急停都不抛异常：只记录日志并继续循环，只有下列理由会迁到 `EXIT`。
进程退出码在任何情况下都是 `0`，理由体现在退出时的日志行里。

| 理由 | 触发条件 |
|---|---|
| `exit` | `RUNNING` 完成一个 episode，或收到 `SIGINT` |
| `init_timeout` | `init_timeout_s` 内未收齐所有设备 |
| `keyboard_exit` | 任意状态按下退出键 |

## 键盘操作

节点订阅 `teleop_keyboard_state`，按**按下沿**响应，长按不会重复触发。键位由
`key_online`、`key_start`、`key_end`、`key_exit` 配置，默认如下：

| 按键 | 所在状态 | 动作 |
|---|---|---|
| `s` | `INIT` | 接受机器人并走向稳定位 |
| `b` | `WAITING` | 开始任务 |
| `e` | `RUNNING` | 结束任务并回到稳定位 |
| `q` | 任意 | 释放节点，不做额外回位运动 |

`init_timeout_s` 只约束设备采样到齐。到齐之后等待上线键不设时限。

结束任务会清空该 episode 积累的一切：动作窗口、锁定的步长、锚点观测，以及无任务
期间模型发来的动作块。因此下一个任务从稳定位开始，不会接在上一次的尾巴上。

## 工程结构

```text
hex_ros_policy_client/
├── config/
│   └── ros2/
│       ├── dual_manip_devices.yaml          # 机械臂、相机、话题、限值
│       └── dual_manip_policy_client.yaml    # 频率、时间限制、Zenoh 键名
├── hex_ros_policy_client/
│   ├── core/
│   │   ├── dual_manip_robot.py              # 设备组合、读取与下发
│   │   └── state_machine.py                 # 状态、迁移、每拍回调
│   ├── device/
│   │   ├── ros_device_base.py               # 端点创建、时间戳解析
│   │   ├── arm_device.py                    # 机械臂与夹爪端点
│   │   └── camera_device.py                 # 彩色与深度端点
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
│   ├── utils/
│   │   ├── common_util/csv_recorder.py      # CSV 落盘，尚未接入主循环
│   │   ├── math_util/interpolation.py       # 线性插值、位置限幅
│   │   ├── math_util/weighting.py           # 新近加权、指数平均
│   │   ├── ros_util/interface_base.py       # 队列辅助
│   │   └── ros_util/ros2_interface.py       # 节点、参数、发布器、节拍
│   └── dual_manip_policy_client.py          # 节点本体
├── launch/
│   └── ros2/dual_manip_policy_client.launch.py
├── test/                                    # 单元测试与一个集成测试
├── package.xml
├── setup.py
├── README.md
└── README_cn.md
```

依赖方向单向，由 `test/test_import_direction.py` 强制：

```text
dual_manip_policy_client -> core -> process -> {protocol, device} -> utils -> struct
```

`protocol` 与 `device` 同层且互不导入，因此更换承载不影响设备层。`struct` 是纯数据
层，由 `test/test_struct_purity.py` 检查。

## 测试

单元测试不需要 ROS，也不接触硬件：节点、设备与承载都被替身取代。

```shell
cd <your_ws>/src/hex_ros_policy_client
python3 -m pytest test/ -q
```

集成测试把被测节点放在独立进程里，在调用进程内扮演设备侧与模型侧，并只对链路上
实际通过的数据做断言：

```shell
python3 test/edge_harness.py --scenario all --budget 30
```

| 场景 | 检查内容 |
|---|---|
| `happy` | 进入 `RUNNING`、观测到达模型侧、动作块按请求的值落地 |
| `init_timeout` | 进入 `EXIT` 并记录超时 |
| `key_stop` | 急停键使节点进入 `EXIT` |
| `bad_chunk` | 畸形载荷被丢弃，循环存活 |
| `stale` | 观测停止后命令被丢弃 |
| `joint_mismatch` | 关节数不一致被报告，节点存活 |
| `empty_device_path` | 设备表缺失时干净失败 |
| `no_camera` | 缺少相机的设备表被拒绝 |
| `idempotent` | 重复启动与重复释放无害 |

设置 `HARNESS_VERBOSE=1` 可打印被测进程的输出。

## 扩展点

| 目标 | 需要改动 |
|---|---|
| 增删设备、改话题、图像尺寸、`lim_*`、`grav`、`stable_position` | 只改 `config/ros2/dual_manip_devices.yaml` |
| 改频率、时间限制、阈值或 Zenoh 键名 | 只改 `config/ros2/dual_manip_policy_client.yaml` |
| 支持另一种动作编码 | 在 `ACTION_RESOLVERS`（`pipeline/action/action_resolver.py`）加一条 |
| 改时间窗的混合方式 | `ActionWindowParam` 字段与 `pipeline/action/action_window.py` |
| 改观测组装方式 | `pipeline/observation/frame_assembler.py` |
| 改帧的线上格式 | `hex_util_zenoh.proto_util.policy_proto_schema`（形状）与 `proto_helper.py`（组帧与解帧） |
| 更换承载 | 只改 `protocol/policy_middleware.py` |
| 支持另一种控制模式 | `struct/cmd_struct.py` 加一项，`device/arm_device.py` 加一行 |
| 增加设备类型 | 新增 `device/<name>_device.py` 继承 `RosDeviceBase`，并在 `core/dual_manip_robot.py` 加一条 |

## 与 `hex_policy_bridge` 的关系

旧的 `hex_policy_bridge` 仍然保留并可继续使用。本包是新部署的入口：设备层走 ROS
话题而非厂商 SDK，节点按职责拆分为多个类，策略帧是有声明契约的数据结构而不是一
组临时字典。
