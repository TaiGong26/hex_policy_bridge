#ifndef HEX_ROS_POLICY_CLIENT_ARM_TOPIC_BRIDGE_HPP_
#define HEX_ROS_POLICY_CLIENT_ARM_TOPIC_BRIDGE_HPP_

#include <array>
#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace hex_ros_policy_client {

/// Configuration fixed for the whole lifetime of one bridge.
struct ArmTopicBridgeOptions {
    /// Name of the C++ ROS node; must be unique among the process nodes.
    std::string node_name;
    /// Namespace joined to every relative topic below.
    std::string topic_namespace;
    /// Subscriber table key to topic name; the key picks the message type.
    std::map<std::string, std::string> subscribers;
    /// Publisher table key to topic name; the key picks the message type.
    std::map<std::string, std::string> publishers;
    double arm_lim_vel = 0.5;
    double arm_lim_acc = 50.0;
    /// Gravity vector sent with every arm command.
    std::array<double, 3> grav{0.0, 0.0, -9.81};
    double grip_lim_vel = 1.0;
    double grip_lim_eff = 1.0;
};

/// One arm state frame copied out of the newest state message.
struct ArmStateSample {
    int64_t stamp_ns = 0;
    std::vector<double> arm_pos;
    std::vector<double> arm_vel;
    std::vector<double> arm_eff;
    /// End effector position in the arm base frame, as (x, y, z).
    std::array<double, 3> ee_position{};
    /// End effector orientation in the arm base frame, as (x, y, z, w).
    std::array<double, 4> ee_orientation{0.0, 0.0, 0.0, 1.0};
    std::vector<double> grip_pos;
    std::vector<double> grip_vel;
    std::vector<double> grip_eff;
};

/// Resolved arm command handed to the bridge for one publish.
struct ArmCommandFields {
    /// Mode string of the data layer: ``pos`` or ``mit``.
    std::string ctrl_mode;
    std::vector<double> pos;
    std::vector<double> vel;
    std::vector<double> eff;
    std::vector<double> kp;
    std::vector<double> kd;
};

/// Resolved gripper command handed to the bridge for one publish.
struct GripCommandFields {
    /// Mode string of the data layer: ``pos``.
    std::string ctrl_mode;
    std::vector<double> pos;
};

/// C++ ROS node that copies arm state and publishes arm control messages.
///
/// The bridge owns its own context, node and spin thread, so it is reachable
/// from Python without sharing the rclpy executor. It only moves bytes: the
/// state is copied into a sample and the command is written into a message.
/// Mode checks, the position cap and gripper denormalization stay in Python.
class ArmTopicBridge {
public:
    explicit ArmTopicBridge(ArmTopicBridgeOptions options);
    ~ArmTopicBridge();

    ArmTopicBridge(const ArmTopicBridge &) = delete;
    ArmTopicBridge & operator=(const ArmTopicBridge &) = delete;

    /// Copy the newest state sample, or ``None`` before the first message.
    std::optional<ArmStateSample> GetLastStates() const;

    /// Fill one control message and publish it.
    ///
    /// Raises ``std::invalid_argument`` for an unsupported mode string and
    /// ``std::runtime_error`` when stopped or when no ctrl topic is declared.
    void Publish(
        int64_t stamp_ns,
        const ArmCommandFields & arm,
        const std::optional<GripCommandFields> & grip
    );

    /// Stop the spin thread and release every ROS resource. Idempotent.
    void Stop();

private:
    static std::string ResolveTopic(
        const std::string & topic_namespace,
        const std::string & topic
    );
    static uint8_t ArmModeFromString(const std::string & mode);

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace hex_ros_policy_client

#endif  // HEX_ROS_POLICY_CLIENT_ARM_TOPIC_BRIDGE_HPP_
