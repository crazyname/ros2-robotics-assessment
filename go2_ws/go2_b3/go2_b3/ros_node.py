"""ROS 2 Jazzy adapter for the offline-only Go2 simulation."""
import json
import time
import math
import rclpy
from rclpy.node import Node
from rclpy.clock import Clock, ClockType
from geometry_msgs.msg import Twist
from sensor_msgs.msg import JointState, Imu
from nav_msgs.msg import Odometry
from std_msgs.msg import Bool, String
from std_srvs.srv import SetBool, Trigger
from rosgraph_msgs.msg import Clock as ClockMsg

from .sim import Go2Sim, DT, JOINTS, DEADMAN

class SimNode(Node):
    def __init__(self):
        super().__init__("go2_b3_sim")
        self.declare_parameter("loaded", False)
        self.sim=Go2Sim(self.get_parameter("loaded").value)
        self.last_wall_cmd=-math.inf
        self.joint_pub=self.create_publisher(JointState,"/joint_states",10)
        self.imu_pub=self.create_publisher(Imu,"/imu/data",10)
        self.odom_pub=self.create_publisher(Odometry,"/go2/odom",10)
        self.attached_pub=self.create_publisher(Bool,"/go2/attached",10)
        self.status_pub=self.create_publisher(String,"/go2/status",10)
        self.clock_pub=self.create_publisher(ClockMsg,"/clock",10)
        self.sub=self.create_subscription(Twist,"/cmd_vel",self.command,10)
        self.stand_srv=self.create_service(SetBool,"/go2/stand",self.stand)
        self.release_srv=self.create_service(Trigger,"/go2/release",self.release)
        self.reset_srv=self.create_service(Trigger,"/go2/reset",self.reset)
        # Independent steady timer: /clock being initially zero cannot deadlock this loop.
        self.timer=self.create_timer(.02,self.tick,clock=Clock(clock_type=ClockType.STEADY_TIME))
        self.get_logger().info("Simulation only: /go2/stand must enable motion; no hardware driver.")

    def command(self,msg):
        try:
            self.sim.cmd_twist((msg.linear.x, msg.linear.y, msg.linear.z),
                               (msg.angular.x, msg.angular.y, msg.angular.z))
            self.last_wall_cmd=time.monotonic()
        except ValueError:
            self.last_wall_cmd=-math.inf

    def stand(self,req,res):
        res.success=self.sim.enable(req.data)
        res.message=("enabled; wait for standing" if req.data else "disabled; crouch") if res.success else "fault; reset required"
        self.last_wall_cmd=-math.inf
        return res

    def release(self,req,res):
        res.success,res.message=self.sim.release()
        return res

    def reset(self,req,res):
        self.sim.reset()
        self.last_wall_cmd=-math.inf
        res.success=True
        res.message="simulation reset; stand disabled"
        return res

    def tick(self):
        # Steady-clock time protects against callback/physics stalls independently
        # of the simulator's deterministic simulation-time deadman.
        if time.monotonic()-self.last_wall_cmd>DEADMAN:
            self.sim.last_command=-math.inf
        for _ in range(round(.02/DT)):
            self.sim.step()
        s=self.sim.state()
        clock=ClockMsg()
        clock.clock.sec=int(s["t"])
        clock.clock.nanosec=int(round((s["t"]-int(s["t"]))*1e9))
        if clock.clock.nanosec>=1_000_000_000:
            clock.clock.sec+=1
            clock.clock.nanosec=0
        self.clock_pub.publish(clock)
        stamp=clock.clock
        js=JointState()
        js.header.stamp=stamp
        js.name=list(JOINTS)
        js.position=s["joints"]
        js.velocity=s["joint_vel"]
        js.effort=s["efforts"]
        self.joint_pub.publish(js)
        im=Imu()
        im.header.stamp=stamp
        im.header.frame_id="go2_imu"
        im.orientation.w,im.orientation.x,im.orientation.y,im.orientation.z=s["imu_quat"]
        im.angular_velocity.x,im.angular_velocity.y,im.angular_velocity.z=s["gyro"]
        im.linear_acceleration.x,im.linear_acceleration.y,im.linear_acceleration.z=s["accel"]
        self.imu_pub.publish(im)
        # Simulated base ground truth for observation, explicitly not measured odometry.
        od=Odometry()
        od.header.stamp=stamp
        od.header.frame_id="world"
        od.child_frame_id="base_link"
        od.pose.pose.position.x,od.pose.pose.position.y,od.pose.pose.position.z=s["position"]
        od.pose.pose.orientation.w,od.pose.pose.orientation.x,od.pose.pose.orientation.y,od.pose.pose.orientation.z=[float(v) for v in self.sim.data.xquat[self.sim.baseid]]
        R=self.sim.data.xmat[self.sim.baseid].reshape(3,3)
        od.twist.twist.linear.x,od.twist.twist.linear.y,od.twist.twist.linear.z=[float(v) for v in (R.T@self.sim.data.qvel[:3])]
        od.twist.twist.angular.x,od.twist.twist.angular.y,od.twist.twist.angular.z=s["gyro"]
        self.odom_pub.publish(od)
        self.attached_pub.publish(Bool(data=s["attached"]))
        self.status_pub.publish(String(data=json.dumps(s,separators=(",",":"))))

def main(args=None):
    rclpy.init(args=args)
    node=SimNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()

