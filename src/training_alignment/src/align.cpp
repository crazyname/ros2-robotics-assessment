#include <algorithm>
#include <chrono>
#include <cmath>
#include <memory>
#include <sstream>
#include <iomanip>
#include "std_srvs/srv/trigger.hpp"
#include <stdexcept>
#include <string>

#include "geometry_msgs/msg/twist_stamped.hpp"
#include "nav_msgs/msg/odometry.hpp"
#include "rclcpp/rclcpp.hpp"
#include "std_srvs/srv/set_bool.hpp"
#include "training_vision/msg/target.hpp"

using namespace std::chrono_literals;
using Target = training_vision::msg::Target;
using Odom = nav_msgs::msg::Odometry;
using Twist = geometry_msgs::msg::TwistStamped;
using Clock = std::chrono::steady_clock;
using Enable = std_srvs::srv::SetBool;

class Alignment : public rclcpp::Node
{
public:
  Alignment() : Node("alignment")
  {
    target_class_ = declare_parameter<std::string>("target_class", "tool");
    drive_ = declare_parameter("drive", false);
    search_ = declare_parameter("search_from_entrance", false);
    side_ = declare_parameter("side_search", 0);
    if (side_ < -1 || side_ > 1) {
      throw std::invalid_argument("side_search must be -1, 0 or 1");
    }
    desired_x_ = declare_parameter("desired_x", 0.445);
    desired_y_ = declare_parameter("desired_y", 0.0);
    tolerance_ = declare_parameter("tolerance", 0.02);
    search_distance_ = declare_parameter("search_distance", 0.59);
    scan_angle_ = declare_parameter("scan_angle", 0.85);
    if ((target_class_ != "food" && target_class_ != "tool" &&
      target_class_ != "instrument" && target_class_ != "medicine") ||
      !std::isfinite(desired_x_) || desired_x_ <= 0 ||
      !std::isfinite(desired_y_) || !std::isfinite(tolerance_) || tolerance_ <= 0 ||
      !std::isfinite(search_distance_) || search_distance_ < 0 || search_distance_ > 0.60 ||
      !std::isfinite(scan_angle_) || scan_angle_ < 0 || scan_angle_ > 1.25)
    {
      throw std::invalid_argument("Invalid alignment configuration");
    }
    if (drive_) {
      commands_ = create_publisher<Twist>(command_topic_, 1);
    }
    targets_ = create_subscription<Target>(
      "/training/vision/target", 1, [this](Target::SharedPtr message) {
        if (target_ && message->state == Target::VALID && target_->state == Target::VALID &&
          rclcpp::Time(message->header.stamp) == rclcpp::Time(target_->header.stamp))
        {
          return;
        }
        if (target_ && message->state != target_->state) {
          good_frames_ = 0;
        }
        target_ = std::move(message);
        target_time_ = Clock::now();
        ++revision_;
        if (running_ && target_->state != Target::VALID) {
          tick();
        }
      });
    odometry_ = create_subscription<Odom>(
      "/base_controller/odom", rclcpp::SensorDataQoS(),
      [this](Odom::SharedPtr message) {
        odom_ = std::move(message);
        odom_time_ = Clock::now();
      });
    enable_ = create_service<Enable>("/training/alignment/enable",
      [this](Enable::Request::SharedPtr request, Enable::Response::SharedPtr response) {
        if (!request->data) {
          finish("disabled");
          response->success = true;
          return;
        }
        if (running_ || !fresh_inputs() || other_driver() || !stopped()) {
          response->message = "Require stopped base, fresh inputs, and exclusive velocity publisher";
          return;
        }
        origin_ = odom_->pose.pose;
        running_ = true;
        seen_target_ = false;
        recovering_ = false;
        segment_ = 0;
        good_frames_ = 0;
        processed_revision_ = revision_;
        begin_ = Clock::now();
        response->success = true;
        run_id_ = std::to_string(begin_.time_since_epoch().count());
        outcome_ = "running";
        std::ostringstream config;
        config << std::setprecision(17) << run_id_ << " " << target_class_ << " "
               << desired_x_ << " " << desired_y_ << " " << tolerance_ << " " << drive_;
        response->message = config.str();
      });
    status_ = create_service<std_srvs::srv::Trigger>("/training/alignment/status",
      [this](std_srvs::srv::Trigger::Request::SharedPtr,
        std_srvs::srv::Trigger::Response::SharedPtr response) {
        response->success = drive_ && outcome_ == "aligned and stopped";
        response->message = run_id_ + " " + outcome_;
      });
    timer_ = create_wall_timer(50ms, [this] {tick();});
  }

private:
  bool fresh(const builtin_interfaces::msg::Time & stamp) const
  {
    const auto age = (now() - rclcpp::Time(stamp, get_clock()->get_clock_type())).seconds();
    return age >= 0.0 && age < 0.40 && (stamp.sec != 0 || stamp.nanosec != 0);
  }

  bool fresh_inputs() const
  {
    return target_ && odom_ && target_->target_class == target_class_ &&
           target_->header.frame_id == "base_footprint" &&
           odom_->header.frame_id == "odom" && odom_->child_frame_id == "base_footprint" &&
           Clock::now() - target_time_ < 400ms && Clock::now() - odom_time_ < 400ms &&
           fresh(target_->header.stamp) && fresh(odom_->header.stamp);
  }

  bool stopped() const
  {
    return std::abs(odom_->twist.twist.linear.x) < 0.015 &&
           std::abs(odom_->twist.twist.angular.z) < 0.035;
  }

  bool other_driver() const
  {
    return commands_ && count_publishers(command_topic_) > 1;
  }

  void command(double linear, double angular, const std::string & state)
  {
    if (state != state_) {
      RCLCPP_INFO(get_logger(), "%s", state.c_str());
      state_ = state;
    }
    if (!commands_) {
      RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 500, "suggested v=%.3f w=%.3f", linear, angular);
      return;
    }
    Twist message;
    message.header.stamp = now();
    message.header.frame_id = "base_footprint";
    message.twist.linear.x = linear;
    message.twist.angular.z = angular;
    commands_->publish(message);
  }

  void finish(const std::string & reason)
  {
    if (running_) {
      command(0, 0, reason);
      outcome_ = reason;
      running_ = false;
    }
  }

  static double yaw(const geometry_msgs::msg::Pose & pose)
  {
    const auto & q = pose.orientation;
    return std::atan2(2 * (q.w*q.z + q.x*q.y), 1 - 2 * (q.y*q.y + q.z*q.z));
  }

  void search_entrance()
  {
    const auto & pose = odom_->pose.pose;
    const double initial_heading = yaw(origin_);
    const double heading = std::remainder(yaw(pose) - initial_heading, 2*std::acos(-1.0));
    const double dx = pose.position.x - origin_.position.x;
    const double dy = pose.position.y - origin_.position.y;
    const double forward = dx*std::cos(initial_heading) + dy*std::sin(initial_heading);
    if (!std::isfinite(heading) || !std::isfinite(forward) ||
      std::hypot(dx, dy) > search_distance_ + 0.08 + (side_ && segment_ ? 0.90 : 0.0))
    {
      finish("search boundary exceeded");
      return;
    }
    if (segment_ == 0 && forward < search_distance_) {
      if (!target_->forward_clear) {
        finish("entrance corridor is obstructed or unobserved");
        return;
      }
      command(0.07, std::clamp(-1.5*heading, -0.25, 0.25), "searching entrance");
      return;
    }
    if (segment_ == 0) {
      command(0, 0, "stopping before sweep");
      if (stopped()) {
        segment_ = 1;
      }
      return;
    }
    if (side_) {
      // Wheel odometry overestimates yaw during skid steering. Approach the
      // outer aisle in a short, depth-checked leg, then sweep back inward.
      const double turn = side_ * 1.78;
      if (segment_ == 2) {
        const double distance = std::hypot(pose.position.x - leg_start_.position.x,
          pose.position.y - leg_start_.position.y);
        if (distance < 0.82) {
          if (!target_->forward_clear) {
            finish("side corridor is obstructed or unobserved");
            return;
          }
          command(0.10, std::clamp(turn - heading, -0.2, 0.2), "searching side corridor");
        } else {
          command(0, 0, "stopping before inward sweep");
          if (stopped()) {
            segment_ = 3;
          }
        }
        return;
      }
      const double error = (segment_ == 1 ? turn : 0.0) - heading;
      if (std::abs(error) > 0.05) {
        command(0, std::clamp(1.6*error, -0.4, 0.4), "scanning side aisle");
      } else {
        command(0, 0, "side scan limit");
        if (stopped()) {
          if (segment_ == 1) {
            leg_start_ = pose;
            segment_ = 2;
          } else {
            finish("side search exhausted");
          }
        }
      }
      return;
    }
    const double goal = segment_ == 1 ? scan_angle_ : -scan_angle_;
    if (std::abs(goal - heading) < 0.035) {
      command(0, 0, "stopping at sweep limit");
      if (stopped()) {
        if (segment_ == 2) {
          finish("target not found within search bounds");
        } else {
          ++segment_;
        }
      }
      return;
    }
    command(0, std::clamp(goal - heading, -0.30, 0.30), "sweeping for target");
  }

  void tick()
  {
    if (!running_) {
      return;
    }
    if (other_driver() || Clock::now() - begin_ > 55s) {
      finish("competing driver or overall deadline");
      return;
    }
    if (!fresh_inputs() || target_->state == Target::FAULT) {
      good_frames_ = 0;
      recovering_ = true;
      command(0, 0, "observation or odometry invalid");
      return;
    }
    const bool new_frame = processed_revision_ != revision_;
    processed_revision_ = revision_;
    if (target_->state == Target::NO_TARGET) {
      if (recovering_ && search_ && !seen_target_) {
        command(0, 0, "checking search corridor after interruption");
        if (!stopped() || !target_->forward_clear) {
          good_frames_ = 0;
        } else if (new_frame && ++good_frames_ >= 3) {
          recovering_ = false;
          good_frames_ = 0;
        }
        return;
      }
      good_frames_ = 0;
      recovering_ = recovering_ || seen_target_;
      if (!search_ || seen_target_ || recovering_) {
        command(0, 0, "waiting for target");
        return;
      }
      search_entrance();
      return;
    }

    const double x = target_->position.x;
    const double y = target_->position.y;
    if (target_->state != Target::VALID || !std::isfinite(x) || !std::isfinite(y) || x <= 0) {
      good_frames_ = 0;
      recovering_ = true;
      command(0, 0, "invalid target position");
      return;
    }
    const double ex = x - desired_x_;
    const double ey = y - desired_y_;
    RCLCPP_INFO_THROTTLE(get_logger(), *get_clock(), 500, "target %s ex=%.3f ey=%.3f",
      target_class_.c_str(), ex, ey);
    if (!seen_target_ || recovering_) {
      // Count distinct observations at zero speed before starting or resuming.
      command(0, 0, "confirming lock");
      if (new_frame && stopped() && ++good_frames_ >= 3) {
        seen_target_ = true;
        recovering_ = false;
        good_frames_ = 0;
      }
      return;
    }
    // Side approaches slightly underestimate remaining range. Reserve up to
    // 1 mm on approach only, without changing the overshoot or lateral limits.
    const double approach_limit = side_ ? tolerance_ - std::min(0.001, 0.1*tolerance_) : tolerance_;
    if (ex >= -tolerance_ && ex <= approach_limit && std::abs(ey) <= tolerance_) {
      command(0, 0, "verifying stopped pose");
      if (!stopped()) {
        good_frames_ = 0;
      } else if (new_frame && ++good_frames_ >= 5) {
        finish("aligned and stopped");
      }
      return;
    }
    good_frames_ = 0;
    if (ex < -tolerance_) {
      finish("too close; reposition before retry");
      return;
    }
    const double angle = std::atan2(ey, x);
    const double angular = std::clamp(1.8*angle, -0.40, 0.40);
    if (std::abs(angle) > 0.16 || ex <= approach_limit) {
      command(0, angular, "turning toward target");
      return;
    }
    command(std::clamp(0.65*ex, 0.0, 0.15), angular, "approaching target");
  }

  const std::string command_topic_ = "/base_controller/cmd_vel";
  std::string target_class_;
  std::string state_;
  bool drive_;
  bool search_;
  bool running_ = false;
  bool seen_target_ = false;
  bool recovering_ = false;
  double desired_x_;
  double desired_y_;
  double tolerance_;
  double search_distance_;
  double scan_angle_;
  int segment_ = 0;
  int side_ = 0;
  geometry_msgs::msg::Pose leg_start_{};
  int good_frames_ = 0;
  size_t revision_ = 0;
  size_t processed_revision_ = 0;
  Clock::time_point begin_{};
  Clock::time_point target_time_{};
  Clock::time_point odom_time_{};
  geometry_msgs::msg::Pose origin_;
  Target::SharedPtr target_;
  Odom::SharedPtr odom_;
  rclcpp::Publisher<Twist>::SharedPtr commands_;
  rclcpp::Subscription<Target>::SharedPtr targets_;
  rclcpp::Subscription<Odom>::SharedPtr odometry_;
  rclcpp::Service<Enable>::SharedPtr enable_;
  rclcpp::Service<std_srvs::srv::Trigger>::SharedPtr status_;
  std::string run_id_{"0"};
  std::string outcome_{"idle"};
  rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<Alignment>());
  rclcpp::shutdown();
  return 0;
}
