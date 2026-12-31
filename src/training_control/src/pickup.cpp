#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "control_msgs/action/follow_joint_trajectory.hpp"
#include "rclcpp/rclcpp.hpp"
#include "rclcpp_action/rclcpp_action.hpp"
#include "sensor_msgs/msg/joint_state.hpp"
#include "std_msgs/msg/bool.hpp"
#include "std_srvs/srv/set_bool.hpp"
#include "trajectory_msgs/msg/joint_trajectory_point.hpp"

using namespace std::chrono_literals;
using Trajectory = control_msgs::action::FollowJointTrajectory;
using Suction = std_srvs::srv::SetBool;
using Pose = std::array<double, 4>;
using Steady = std::chrono::steady_clock;

class Pickup
{
public:
  Pickup() : node_(std::make_shared<rclcpp::Node>("pickup"))
  {
    executor_.add_node(node_);
    node_->declare_parameter<std::string>("mode", "dry_run");
    const auto path = node_->declare_parameter<std::string>("trace_file", "");
    if (!path.empty()) {
      trace_.open(path);
      if (!trace_) {
        throw std::runtime_error("Cannot open joint trace");
      }
      trace_ << "stamp_ns,phase,sealed";
      for (const auto & joint : arm_) {
        trace_ << "," << joint << "_goal," << joint << "_actual," << joint << "_velocity";
      }
      trace_ << "\n";
    }
    node_->declare_parameter("approach", std::vector<double>{0, 0.64069, -0.47239, 1.40250});
    node_->declare_parameter("contact", std::vector<double>{0, 0.82612, -0.30621, 1.05089});
    node_->declare_parameter("lift", std::vector<double>{0, 0.62135, -0.60034, 1.54979});
    node_->declare_parameter("stow", std::vector<double>{-1.57, -0.6, 0, 0});
    trajectory_ = rclcpp_action::create_client<Trajectory>(node_, "/arm_controller/follow_joint_trajectory");
    suction_ = node_->create_client<Suction>("/suction/set");
    seal_subscription_ = node_->create_subscription<std_msgs::msg::Bool>(
      "/suction/sealed", rclcpp::QoS(1).transient_local(),
      [this](const std_msgs::msg::Bool & state) {
        sealed_ = state.data;
        ++seal_revision_;
      });
    joint_subscription_ = node_->create_subscription<sensor_msgs::msg::JointState>(
      "/joint_states", rclcpp::SensorDataQoS(),
      [this](const sensor_msgs::msg::JointState & state) {
        if (state.name.size() != state.position.size() || state.name.size() != state.velocity.size()) {
          return;
        }
        joints_.clear();
        for (size_t i = 0; i < state.name.size(); ++i) {
          joints_[state.name[i]] = {state.position[i], state.velocity[i]};
        }
        joint_time_ = Steady::now();
        if (trace_.is_open() && std::all_of(arm_.begin(), arm_.end(),
          [this](const auto & joint) {return joints_.count(joint);}))
        {
          trace_ << rclcpp::Time(state.header.stamp).nanoseconds() << "," << phase_ << ","
                 << (sealed_ ? (*sealed_ ? "1" : "0") : "");
          for (size_t i = 0; i < arm_.size(); ++i) {
            const auto & sample = joints_.at(arm_[i]);
            trace_ << ",";
            if (phase_ != "initial") {
              trace_ << goal_[i];
            }
            trace_ << "," << sample[0] << "," << sample[1];
          }
          trace_ << "\n";
        }
      });
  }

  void run()
  {
    const auto mode = node_->get_parameter("mode").as_string();
    if (mode != "dry_run" && mode != "pickup" && mode != "high" &&
      mode != "stow" && mode != "place")
    {
      throw std::runtime_error("mode must be dry_run, pickup, high, stow, or place");
    }
    if (!trajectory_->wait_for_action_server(10s) || !suction_->wait_for_service(10s) ||
      !wait_until([this] {return sealed_.has_value() && ready_to_move();}, 10s))
    {
      throw std::runtime_error("Need action server, seal state and fresh, stopped joint feedback");
    }
    if (mode == "place") {
      if (!*sealed_) {
        throw std::runtime_error("Nothing is sealed");
      }
      move("contact");
      set_suction(false);
      if (!wait_until([this] {return sealed_ == false;}, 2s)) {
        throw std::runtime_error("Release was requested but no unsealed state was observed");
      }
      move("approach");
      return;
    }
    if (*sealed_) {
      throw std::runtime_error("Already carrying a box. Process left the arm and suction in place");
    }
    set_suction(false);
    if (mode == "stow") {
      move("stow");
      return;
    }
    move("approach");
    if (mode != "high") {
      move("contact");
    }
    if (mode == "dry_run") {
      move("lift");
      return;
    }
    const auto revision = seal_revision_;
    set_suction(true);
    const bool newly_sealed = wait_until([this, revision] {
      return seal_revision_ > revision && sealed_ == true;
    }, 3s);
    if (!newly_sealed) {
      if (sealed_ == false) {
        set_suction(false);
      }
      throw std::runtime_error("No new seal. Lift was skipped");
    }
    RCLCPP_INFO(node_->get_logger(), "Seal confirmed for this attempt");
    move("lift");
    executor_.spin_some();
    if (!sealed_.value_or(false)) {
      throw std::runtime_error("Seal lost during lift");
    }
    RCLCPP_INFO(node_->get_logger(), "Seal retained at lift completion");
  }

private:
  template<class Condition>
  bool wait_until(Condition condition, Steady::duration timeout)
  {
    const auto deadline = Steady::now() + timeout;
    do {
      executor_.spin_some();
      if (condition()) {
        return true;
      }
      std::this_thread::sleep_for(10ms);
    } while (rclcpp::ok() && Steady::now() < deadline);
    return false;
  }

  bool ready_to_move() const
  {
    if (Steady::now() - joint_time_ > 500ms) {
      return false;
    }
    for (const auto & name : wheels_) {
      const auto wheel = joints_.find(name);
      if (wheel == joints_.end() || !std::isfinite(wheel->second[1]) ||
        std::abs(wheel->second[1]) > 0.12)
      {
        return false;
      }
    }
    return std::all_of(arm_.begin(), arm_.end(), [this](const auto & name) {
      const auto joint = joints_.find(name);
      return joint != joints_.end() && std::isfinite(joint->second[0]);
    });
  }

  void set_suction(bool enabled)
  {
    auto request = std::make_shared<Suction::Request>();
    request->data = enabled;
    auto future = suction_->async_send_request(request);
    if (executor_.spin_until_future_complete(future, 2s) != rclcpp::FutureReturnCode::SUCCESS) {
      suction_->remove_pending_request(future);
      throw std::runtime_error("Suction service timed out; check seal state before retrying");
    }
    if (!future.get()->success) {
      throw std::runtime_error("Suction service rejected the request");
    }
  }

  void move(const std::string & name)
  {
    executor_.spin_some();
    if (!ready_to_move()) {
      throw std::runtime_error("Joint feedback is stale or the base is moving");
    }
    const auto target = node_->get_parameter(name).as_double_array();
    const Pose lower{-3.14, -1.5, -1.5, -1.7};
    const Pose upper{3.14, 1.5, 1.4, 1.97};
    if (target.size() != arm_.size()) {
      throw std::runtime_error("Arm pose must have four joint positions");
    }
    double duration = 1.0;
    for (size_t i = 0; i < arm_.size(); ++i) {
      if (!std::isfinite(target[i]) || target[i] < lower[i] || target[i] > upper[i]) {
        throw std::runtime_error("Arm target outside joint limits");
      }
      duration = std::max(duration, std::abs(target[i] - joints_.at(arm_[i])[0]) / 0.35);
    }
    Trajectory::Goal goal;
    goal.trajectory.joint_names.assign(arm_.begin(), arm_.end());
    trajectory_msgs::msg::JointTrajectoryPoint point;
    point.positions = target;
    point.velocities.assign(arm_.size(), 0.0);
    point.time_from_start = rclcpp::Duration::from_seconds(duration);
    goal.trajectory.points.push_back(point);
    phase_ = name;
    std::copy(target.begin(), target.end(), goal_.begin());
    auto accepted = trajectory_->async_send_goal(goal);
    if (executor_.spin_until_future_complete(accepted, 3s) != rclcpp::FutureReturnCode::SUCCESS) {
      trajectory_->async_cancel_all_goals();
      executor_.spin_some();
      throw std::runtime_error("Trajectory acceptance timed out; cancellation requested");
    }
    auto handle = accepted.get();
    if (!handle) {
      throw std::runtime_error("Trajectory goal rejected: " + name);
    }
    auto result = trajectory_->async_get_result(handle);
    const auto timeout = std::chrono::seconds(static_cast<int>(std::ceil(duration)) + 8);
    if (executor_.spin_until_future_complete(result, timeout) != rclcpp::FutureReturnCode::SUCCESS) {
      auto canceled = trajectory_->async_cancel_goal(handle);
      executor_.spin_until_future_complete(canceled, 2s);
      throw std::runtime_error("Trajectory timed out: " + name);
    }
    const auto response = result.get();
    RCLCPP_INFO(node_->get_logger(), "%s action=%d trajectory_error=%d", name.c_str(),
      static_cast<int>(response.code), response.result ? response.result->error_code : -1);
    if (response.code != rclcpp_action::ResultCode::SUCCEEDED || !response.result ||
      response.result->error_code != Trajectory::Result::SUCCESSFUL)
    {
      throw std::runtime_error("Trajectory failed: " + name + " " +
              (response.result ? response.result->error_string : ""));
    }
    if (!wait_until([this, &target] {
      if (!ready_to_move()) {
        return false;
      }
      for (size_t i = 0; i < arm_.size(); ++i) {
        if (std::abs(joints_.at(arm_[i])[0] - target[i]) > 0.02) {
          return false;
        }
      }
      return true;
    }, 2s)) {
      throw std::runtime_error("Actual joint feedback did not confirm " + name);
    }
    RCLCPP_INFO(node_->get_logger(), "Trajectory and joint feedback confirmed: %s", name.c_str());
  }

  const std::array<std::string, 4> arm_{"arm_1_joint", "arm_2_joint", "arm_3_joint", "arm_4_joint"};
  const std::array<std::string, 4> wheels_{
    "front_left_wheel_joint", "rear_left_wheel_joint", "front_right_wheel_joint", "rear_right_wheel_joint"};
  rclcpp::Node::SharedPtr node_;
  rclcpp::executors::SingleThreadedExecutor executor_;
  rclcpp_action::Client<Trajectory>::SharedPtr trajectory_;
  rclcpp::Client<Suction>::SharedPtr suction_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr seal_subscription_;
  rclcpp::Subscription<sensor_msgs::msg::JointState>::SharedPtr joint_subscription_;
  std::map<std::string, std::array<double, 2>> joints_;
  Steady::time_point joint_time_{};
  std::optional<bool> sealed_;
  std::ofstream trace_;
  std::string phase_{"initial"};
  Pose goal_{};
  size_t seal_revision_ = 0;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  int status = 0;
  try {
    Pickup{}.run();
  } catch (const std::exception & error) {
    RCLCPP_ERROR(rclcpp::get_logger("pickup"), "%s", error.what());
    status = 1;
  }
  rclcpp::shutdown();
  return status;
}
