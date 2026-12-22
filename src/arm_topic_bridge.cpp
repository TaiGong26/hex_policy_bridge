#include "hex_ros_policy_client/arm_topic_bridge.hpp"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <builtin_interfaces/msg/time.hpp>
#include <rclcpp/rclcpp.hpp>

#include <hex_ros_msgs/msg/hex_ros_jnt.hpp>
#include <hex_ros_msgs/msg/hex_ros_robo_arm_ctrl.hpp>
#include <hex_ros_msgs/msg/hex_ros_robo_grip_ctrl.hpp>
#include <hex_ros_msgs/msg/hex_ros_robo_manip_ctrl_stamped.hpp>
#include <hex_ros_msgs/msg/hex_ros_robo_manip_state_stamped.hpp>

namespace py = pybind11;

namespace hex_ros_policy_client {

// ---------------------------------------------------------------------------
// Message types and time helpers
// ---------------------------------------------------------------------------

namespace {

constexpr int64_t kNsPerSec = 1000000000LL;

using StateMessage = hex_ros_msgs::msg::HexRosRoboManipStateStamped;
using CtrlMessage = hex_ros_msgs::msg::HexRosRoboManipCtrlStamped;
using SpinExecutor = rclcpp::executors::SingleThreadedExecutor;

int64_t StampToNs(const builtin_interfaces::msg::Time & stamp) {
    return static_cast<int64_t>(stamp.sec) * kNsPerSec +
        static_cast<int64_t>(stamp.nanosec);
}

}  // namespace

// ---------------------------------------------------------------------------
// ArmTopicBridge private helpers
// ---------------------------------------------------------------------------

std::string ArmTopicBridge::ResolveTopic(
    const std::string & topic_namespace,
    const std::string & topic
) {
    if (topic.empty()) {
        throw std::invalid_argument("topic must be a non empty string");
    }
    if (topic.back() == '/') {
        throw std::invalid_argument(
            "topic '" + topic + "' has an empty segment");
    }
    std::string joined;
    if (topic.front() == '/') {
        if (!topic_namespace.empty()) {
            throw std::invalid_argument(
                "absolute topic '" + topic + "' cannot be combined with the "
                "namespace '" + topic_namespace + "'");
        }
        joined = topic;
    } else if (topic_namespace.empty()) {
        joined = topic;
    } else {
        const bool root = topic_namespace.front() == '/';
        std::string trimmed = topic_namespace;
        const auto first = std::find_if(
            trimmed.begin(), trimmed.end(),
            [](unsigned char value) { return value != '/'; });
        trimmed.erase(trimmed.begin(), first);
        while (!trimmed.empty() && trimmed.back() == '/') {
            trimmed.pop_back();
        }
        joined = std::string(root ? "/" : "") + trimmed + "/" + topic;
    }
    if (joined.find("//") != std::string::npos) {
        throw std::invalid_argument(
            "topic '" + joined + "' has an empty segment");
    }
    return joined;
}

uint8_t ArmTopicBridge::ArmModeFromString(
    const std::string & mode
) {
    if (mode == "pos") {
        return hex_ros_msgs::msg::HexRosRoboArmCtrl::CTRL_MODE_JNT;
    }
    if (mode == "mit") {
        return hex_ros_msgs::msg::HexRosRoboArmCtrl::CTRL_MODE_MIT;
    }
    throw std::invalid_argument(
        "arm ctrl_mode='" + mode + "' is not supported");
}

// ---------------------------------------------------------------------------
// ArmTopicBridge implementation
// ---------------------------------------------------------------------------

class ArmTopicBridge::Impl {
public:
    /// Store the options; ROS resources are created in Start().
    explicit Impl(ArmTopicBridgeOptions input);
    /// Stop the bridge and release every ROS resource.
    ~Impl();

    /// Validate options, create the context, node, endpoints and spin
    /// thread, then start receiving.
    void Start();
    /// Stop the spin thread and release every ROS resource. Idempotent.
    void Stop();
    /// Copy the newest sample, or nullopt before the first message.
    std::optional<ArmStateSample> GetLastStates() const;
    /// Validate the mode strings, fill the reused message and publish it.
    void Publish(
        int64_t stamp_ns,
        const ArmCommandFields & arm,
        const std::optional<GripCommandFields> & grip
    );

private:
    /// Copy one incoming state message into the guarded latest sample.
    void OnState(const StateMessage & message);
    /// Run the executor until Stop() cancels it.
    void Spin();

    ArmTopicBridgeOptions options_;

    std::shared_ptr<rclcpp::Context> context_;
    std::shared_ptr<rclcpp::Node> node_;
    std::unique_ptr<SpinExecutor> executor_;
    std::vector<rclcpp::Subscription<StateMessage>::SharedPtr>
        state_subscriptions_;
    rclcpp::Publisher<CtrlMessage>::SharedPtr ctrl_publisher_;
    std::thread spin_thread_;
    std::atomic<bool> stopped_{false};

    /// Guards the latest sample between the callback and Python.
    mutable std::mutex state_mutex_;
    std::optional<ArmStateSample> last_sample_;

    /// Guards the publisher, its lifetime and the reused message.
    std::mutex publish_mutex_;
    CtrlMessage ctrl_msg_;
};

ArmTopicBridge::Impl::Impl(ArmTopicBridgeOptions input)
    : options_(std::move(input)) {}

ArmTopicBridge::Impl::~Impl() {
    Stop();
}

void ArmTopicBridge::Impl::Start() {
    // Check the node name before touching ROS.
    if (options_.node_name.empty()) {
        throw std::invalid_argument(
            "node_name must be a non empty string");
    }

    // Resolve the topic names declared in the device table.
    // HACK: single state_topic only; extra topics share one last_sample_.
    std::vector<std::string> state_topics;
    for (const auto & entry : options_.subscribers) {
        if (entry.first != "state_topic") {
            throw std::invalid_argument(
                "unknown subscriber key '" + entry.first + "'");
        }
        state_topics.push_back(ArmTopicBridge::ResolveTopic(
            options_.topic_namespace, entry.second));
    }

    // HACK: single ctrl_topic only; last entry would win.
    std::optional<std::string> ctrl_topic;
    for (const auto & entry : options_.publishers) {
        if (entry.first != "ctrl_topic") {
            throw std::invalid_argument(
                "unknown publisher key '" + entry.first + "'");
        }
        ctrl_topic = ArmTopicBridge::ResolveTopic(
            options_.topic_namespace, entry.second);
    }

    // Create the private context and node of this bridge.
    context_ = std::make_shared<rclcpp::Context>();
    rclcpp::InitOptions init_options;
    init_options.auto_initialize_logging(false);
    context_->init(0, nullptr, init_options);

    rclcpp::NodeOptions node_options;
    node_options.context(context_);
    node_ = std::make_shared<rclcpp::Node>(
        options_.node_name, node_options);

    // Create the executor that will spin this node.
    rclcpp::ExecutorOptions executor_options;
    executor_options.context = context_;
    executor_ = std::make_unique<SpinExecutor>(executor_options);

    // Create the state subscriptions and the ctrl publisher.
    rclcpp::QoS qos(10);
    // HACK: see above, single state subscription only.
    for (const auto & topic : state_topics) {
        state_subscriptions_.push_back(
            node_->create_subscription<StateMessage>(
                topic, 
                qos,
                [this](StateMessage::ConstSharedPtr message) {
                    OnState(*message);
                }));
    }
    if (ctrl_topic.has_value()) {
        ctrl_publisher_ =
            node_->create_publisher<CtrlMessage>(*ctrl_topic, qos);
    }

    // Start spinning on a dedicated thread.
    executor_->add_node(node_);
    spin_thread_ = std::thread([this]() { Spin(); });
}

void ArmTopicBridge::Impl::Stop() {
    if (stopped_.exchange(true)) {
        return;
    }
    // wake the blocking spin and stop it before releasing any resource
    if (executor_) {
        executor_->cancel();
    }
    if (context_ && context_->is_valid()) {
        context_->shutdown("arm topic bridge stopped");
    }
    if (spin_thread_.joinable()) {
        spin_thread_.join();
    }
    {
        std::lock_guard<std::mutex> lock(state_mutex_);
        last_sample_.reset();
    }
    state_subscriptions_.clear();
    {
        std::lock_guard<std::mutex> lock(publish_mutex_);
        ctrl_publisher_.reset();
        ctrl_msg_ = CtrlMessage{};
    }
    if (executor_ && node_) {
        executor_->remove_node(node_);
    }
    node_.reset();
    executor_.reset();
    context_.reset();
}


void ArmTopicBridge::Impl::Spin() {
    executor_->spin();
}

std::optional<ArmStateSample> ArmTopicBridge::Impl::GetLastStates() const {
    std::lock_guard<std::mutex> lock(state_mutex_);
    return last_sample_;
}

void ArmTopicBridge::Impl::Publish(
    int64_t stamp_ns,
    const ArmCommandFields & arm,
    const std::optional<GripCommandFields> & grip
) {
    if (arm.ctrl_mode != "pos" && arm.ctrl_mode != "mit") {
        throw std::invalid_argument(
            "arm ctrl_mode='" + arm.ctrl_mode + "' is not supported");
    }
    if (grip.has_value() && grip->ctrl_mode != "pos") {
        throw std::invalid_argument(
            "grip ctrl_mode='" + grip->ctrl_mode +
            "' is not supported");
    }
    if (stamp_ns < 0) {
        throw std::invalid_argument("stamp_ns must not be negative");
    }

    std::lock_guard<std::mutex> lock(publish_mutex_);
    if (!ctrl_publisher_) {
        throw std::runtime_error(
            "ArmTopicBridge has no ctrl publisher or is stopped");
    }

    auto & msg = ctrl_msg_;
    msg.header.stamp.sec = static_cast<int32_t>(stamp_ns / kNsPerSec);
    msg.header.stamp.nanosec =static_cast<uint32_t>(stamp_ns % kNsPerSec);

    // Fill the arm_ctrl field
    auto & arm_ctrl = msg.manip_ctrl.arm_ctrl;
    arm_ctrl.grav.x = options_.grav[0];
    arm_ctrl.grav.y = options_.grav[1];
    arm_ctrl.grav.z = options_.grav[2];
    arm_ctrl.pose.position.x = 0.0;
    arm_ctrl.pose.position.y = 0.0;
    arm_ctrl.pose.position.z = 0.0;
    arm_ctrl.pose.orientation.w = 1.0;
    arm_ctrl.pose.orientation.x = 0.0;
    arm_ctrl.pose.orientation.y = 0.0;
    arm_ctrl.pose.orientation.z = 0.0;

    // Fill the arm_ctrl.jnt field
    auto & arm_jnt = arm_ctrl.jnt;
    arm_jnt = hex_ros_msgs::msg::HexRosJnt{};
    arm_jnt.lim_vel = {options_.arm_lim_vel};
    arm_jnt.lim_acc = {options_.arm_lim_acc};
    if (arm.ctrl_mode == "pos") {
        arm_ctrl.ctrl_mode =
            hex_ros_msgs::msg::HexRosRoboArmCtrl::CTRL_MODE_JNT;
        arm_jnt.pos = arm.pos;
    } else {
        arm_ctrl.ctrl_mode =
            hex_ros_msgs::msg::HexRosRoboArmCtrl::CTRL_MODE_MIT;
        arm_jnt.pos = arm.pos;
        arm_jnt.vel = arm.vel;
        arm_jnt.eff = arm.eff;
        arm_jnt.kp = arm.kp;
        arm_jnt.kd = arm.kd;
    }

    // Fill the grip_ctrl field
    auto & grip_ctrl = msg.manip_ctrl.grip_ctrl;
    auto & grip_jnt = grip_ctrl.jnt;
    grip_jnt = hex_ros_msgs::msg::HexRosJnt{};
    if (!grip.has_value()) {
        grip_ctrl.ctrl_mode =
            hex_ros_msgs::msg::HexRosRoboGripCtrl::CTRL_MODE_NONE;
    } else {
        grip_ctrl.ctrl_mode =
            hex_ros_msgs::msg::HexRosRoboGripCtrl::CTRL_MODE_JNT;
        grip_jnt.lim_vel = {options_.grip_lim_vel};
        grip_jnt.eff = {options_.grip_lim_eff};
        grip_jnt.pos = grip->pos;
    }

    ctrl_publisher_->publish(msg);
}


void ArmTopicBridge::Impl::OnState(const StateMessage & message) {
    ArmStateSample sample;
    sample.stamp_ns = StampToNs(message.header.stamp);
    const auto & arm = message.manip_state.arm_state;
    sample.arm_pos = arm.jnt.position;
    sample.arm_vel = arm.jnt.velocity;
    sample.arm_eff = arm.jnt.effort;
    sample.ee_base = {
        arm.pose.position.x,
        arm.pose.position.y,
        arm.pose.position.z,
        arm.pose.orientation.w,
        arm.pose.orientation.x,
        arm.pose.orientation.y,
        arm.pose.orientation.z,
    };
    const auto & grip = message.manip_state.grip_state;
    sample.grip_pos = grip.jnt.position;
    sample.grip_vel = grip.jnt.velocity;
    sample.grip_eff = grip.jnt.effort;

    std::lock_guard<std::mutex> lock(state_mutex_);
    last_sample_ = std::move(sample);
}

ArmTopicBridge::ArmTopicBridge(ArmTopicBridgeOptions options)
    : impl_(std::make_unique<Impl>(std::move(options))) {
    impl_->Start();
}

ArmTopicBridge::~ArmTopicBridge() = default;

std::optional<ArmStateSample> ArmTopicBridge::GetLastStates() const {
    return impl_->GetLastStates();
}

void ArmTopicBridge::Publish(
    int64_t stamp_ns,
    const ArmCommandFields & arm,
    const std::optional<GripCommandFields> & grip
) {
    impl_->Publish(stamp_ns, arm, grip);
}

void ArmTopicBridge::Stop() {
    impl_->Stop();
}

// ---------------------------------------------------------------------------
// Python bindings
// ---------------------------------------------------------------------------

namespace {

py::object ToNumpy(const std::vector<double> & values) {
    std::vector<py::ssize_t> shape{
        static_cast<py::ssize_t>(values.size())};
    py::array_t<double> array(shape);
    if (!values.empty()) {
        std::memcpy(
            array.mutable_data(),
            values.data(),
            values.size() * sizeof(double));
    }
    return array;
}

template <std::size_t N>
py::object ToNumpy(const std::array<double, N> & values) {
    std::vector<py::ssize_t> shape{static_cast<py::ssize_t>(N)};
    py::array_t<double> array(shape);
    std::memcpy(
        array.mutable_data(),
        values.data(),
        N * sizeof(double));
    return array;
}

std::vector<double> ReadVector(
    const py::object & owner,
    const char * name
) {
    py::object value = py::getattr(owner, name);
    if (value.is_none()) {
        return {};
    }
    auto array = py::array_t<
        double,
        py::array::c_style | py::array::forcecast>::ensure(value);
    if (!array) {
        throw std::invalid_argument(
            std::string("field '") + name + "' is not a numeric array");
    }
    const py::buffer_info info = array.request();
    if (info.size == 0) {
        return {};
    }
    const auto * data = static_cast<const double *>(info.ptr);
    return std::vector<double>(data, data + info.size);
}

struct ArmStateFrame {
    int64_t stamp_ns = 0;
    py::object arm_pos;
    py::object arm_vel;
    py::object arm_eff;
    py::object ee_base;
    py::object grip_pos;
    py::object grip_vel;
    py::object grip_eff;
};

py::object MakePose(const std::array<double, 7> & pose) {
    py::module_ geom = py::module_::import(
        "hex_ros_policy_client.struct.geom_struct");
    py::object position = geom.attr("Vector3")(
        pose[0], pose[1], pose[2]);
    py::object orientation = geom.attr("Quaternion")(
        pose[3], pose[4], pose[5], pose[6]);
    return geom.attr("Pose")(position, orientation);
}

py::object MakeFrame(const ArmStateSample & sample) {
    ArmStateFrame frame;
    frame.stamp_ns = sample.stamp_ns;
    frame.arm_pos = ToNumpy(sample.arm_pos);
    frame.arm_vel = ToNumpy(sample.arm_vel);
    frame.arm_eff = ToNumpy(sample.arm_eff);
    frame.ee_base = MakePose(sample.ee_base);
    frame.grip_pos = ToNumpy(sample.grip_pos);
    frame.grip_vel = ToNumpy(sample.grip_vel);
    frame.grip_eff = ToNumpy(sample.grip_eff);
    return py::cast(frame);
}

std::unique_ptr<ArmTopicBridge> MakeBridge(
    const std::string & node_name,
    const std::string & topic_namespace,
    const std::map<std::string, std::string> & subscribers,
    const std::map<std::string, std::string> & publishers,
    double arm_lim_vel,
    double arm_lim_acc,
    const std::vector<double> & grav,
    double grip_lim_vel,
    double grip_lim_eff
) {
    if (grav.size() != 3) {
        throw std::invalid_argument("grav must have 3 entries");
    }
    ArmTopicBridgeOptions options;
    options.node_name = node_name;
    options.topic_namespace = topic_namespace;
    options.subscribers = subscribers;
    options.publishers = publishers;
    options.arm_lim_vel = arm_lim_vel;
    options.arm_lim_acc = arm_lim_acc;
    options.grav = {grav[0], grav[1], grav[2]};
    options.grip_lim_vel = grip_lim_vel;
    options.grip_lim_eff = grip_lim_eff;
    return std::make_unique<ArmTopicBridge>(std::move(options));
}

py::object GetLastStates(const ArmTopicBridge & self) {
    const auto sample = self.GetLastStates();
    if (!sample) {
        return py::none();
    }
    return py::make_tuple(sample->stamp_ns, MakeFrame(*sample));
}

void Publish(
    ArmTopicBridge & self,
    int64_t stamp_ns,
    const py::object & arm,
    const py::object & grip
) {
    ArmCommandFields arm_fields;
    arm_fields.ctrl_mode =
        py::getattr(arm, "ctrl_mode").cast<std::string>();
    arm_fields.pos = ReadVector(arm, "pos");
    arm_fields.vel = ReadVector(arm, "vel");
    arm_fields.eff = ReadVector(arm, "eff");
    arm_fields.kp = ReadVector(arm, "kp");
    arm_fields.kd = ReadVector(arm, "kd");

    std::optional<GripCommandFields> grip_fields;
    if (!grip.is_none()) {
        GripCommandFields fields;
        fields.ctrl_mode =
            py::getattr(grip, "ctrl_mode").cast<std::string>();
        fields.pos = ReadVector(grip, "pos");
        grip_fields = std::move(fields);
    }
    self.Publish(stamp_ns, arm_fields, grip_fields);
}

}  // namespace

void RegisterModule(py::module_ & m) {
    m.doc() =
        "C++ topic bridge that copies arm state and publishes commands";

    py::class_<ArmStateFrame>(m, "ArmStateFrame")
        .def_readonly("stamp_ns", &ArmStateFrame::stamp_ns)
        .def_readonly("arm_pos", &ArmStateFrame::arm_pos)
        .def_readonly("arm_vel", &ArmStateFrame::arm_vel)
        .def_readonly("arm_eff", &ArmStateFrame::arm_eff)
        .def_readonly("ee_base", &ArmStateFrame::ee_base)
        .def_readonly("grip_pos", &ArmStateFrame::grip_pos)
        .def_readonly("grip_vel", &ArmStateFrame::grip_vel)
        .def_readonly("grip_eff", &ArmStateFrame::grip_eff);

    py::class_<ArmTopicBridge>(m, "ArmTopicBridge")
        .def(
            py::init(&MakeBridge),
            py::arg("node_name"),
            py::arg("topic_namespace"),
            py::arg("subscribers"),
            py::arg("publishers"),
            py::arg("arm_lim_vel"),
            py::arg("arm_lim_acc"),
            py::arg("grav"),
            py::arg("grip_lim_vel"),
            py::arg("grip_lim_eff"))
        .def("get_last_states", &GetLastStates)
        .def(
            "publish",
            &Publish,
            py::arg("stamp_ns"),
            py::arg("arm"),
            py::arg("grip") = py::none())
        .def("stop", &ArmTopicBridge::Stop);
}

}  // namespace hex_ros_policy_client

PYBIND11_MODULE(arm_topic_bridge, m) {
    hex_ros_policy_client::RegisterModule(m);
}
