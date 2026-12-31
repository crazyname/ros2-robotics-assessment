#include <memory>
#include <optional>
#include <string>

#include "rclcpp/rclcpp.hpp"
#include "std_msgs/msg/bool.hpp"

class StateProbe : public rclcpp::Node
{
public:
  StateProbe() : Node("state_probe")
  {
    declare_parameter("log_state", true);
    declare_parameter<std::string>("seal_topic", "/suction/sealed");
    if (get_parameter("log_state").as_bool()) {
      RCLCPP_INFO(get_logger(), "suction state: unknown");
    }
    subscription_ = create_subscription<std_msgs::msg::Bool>(
      get_parameter("seal_topic").as_string(), rclcpp::QoS(1).transient_local(),
      [this](const std_msgs::msg::Bool & message) {
        if (sealed_ != message.data && get_parameter("log_state").as_bool()) {
          RCLCPP_INFO(get_logger(), "suction state: %s", message.data ? "sealed" : "unsealed");
        }
        sealed_ = message.data;
      });
  }

private:
  std::optional<bool> sealed_;
  rclcpp::Subscription<std_msgs::msg::Bool>::SharedPtr subscription_;
};

int main(int argc, char ** argv)
{
  rclcpp::init(argc, argv);
  rclcpp::spin(std::make_shared<StateProbe>());
  rclcpp::shutdown();
  return 0;
}
