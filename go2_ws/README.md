# Go2 平地运动与带载仿真

本工作区用 MuJoCo 模拟 Unitree Go2 的站立、直行、转向、停车和轻型物品运输。通过 ROS 2 接收速度指令，并提供关节、机身姿态、位姿与载荷状态。带载场景使用侧夹具携带 0.15 kg 物品，停稳后在目标区域释放。

## 环境

Python 3.12、MuJoCo 3.3.7。ROS 图联调使用 Ubuntu 24.04、ROS 2 Jazzy，不依赖实机 SDK。模型、网格及上游许可保留在 `go2_b3/go2_b3/models/`，来源为 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/unitree_go2) 的 Unitree Go2 模型。

## 纯物理仿真

从本目录执行：

```bash
python3 -m venv --system-site-packages .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
PYTHONPATH="$PWD/go2_b3" python -m unittest discover -s tests -v
run="runs/verify-$(date +%Y%m%d_%H%M%S)"
python tests/validate_physics.py "$run/physics"
python tests/verify_repeatability_and_faults.py "$run/repeatability"
```

脚本检查空载、带载及物品释放场景，并记录姿态、关节状态、停稳过程和落点。每次使用新输出目录。

## ROS 2 联调

使用独立 ROS 域。从本工作区执行：

```bash
source /opt/ros/jazzy/setup.bash
source .venv/bin/activate
colcon build --base-paths go2_b3 --symlink-install
source install/local_setup.bash
export PYTHONPATH="$PWD/.venv/lib/python3.12/site-packages:${PYTHONPATH:-}"
export ROS_DOMAIN_ID=88 RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
```

终端一启动带载场景：

```bash
ros2 run go2_b3 sim_node --ros-args -p loaded:=true
```

终端二加载相同环境后执行：

```bash
run="runs/ros-loaded-$(date +%Y%m%d_%H%M%S)"
mkdir -p "$run"
ros2 run go2_b3 ros_smoke --mode loaded --g4 --save-json "$run/summary.json" --save-csv "$run/telemetry.csv"
```

测试空载时将 `loaded:=true` 和 `--mode loaded` 分别改为 `loaded:=false`、`--mode empty`，两种模式单独启动。

主要接口包括 `/cmd_vel`、`/joint_states`、`/imu/data`、`/go2/odom`、`/go2/status` 以及 `/go2/stand`、`/go2/release`、`/go2/reset`。位姿由仿真提供，不是实机传感器估计结果。

## 验收与演示

- [空载运动](docs/evidence/jazzy-001/b3_1_empty_motion.mp4)：起立、直行、断流停车、左右转向。
- [带载运输](docs/evidence/jazzy-001/b3_2_loaded_carry_release.mp4)：起立、运输、停稳、释放落地。
- [独立物理复验](docs/evidence/cloud-002-delivery/verification.json)：7/7 项合约、3/3 物理场景及 6/6 次重复试验通过。
- [ROS 图归档](docs/evidence/jazzy-002-g4/repeatability_and_g4.json)：空载及带载仿真联调结果。

重新录制需支持图形渲染：

```bash
MUJOCO_GL=glfw python tests/record_demos.py "runs/demos-$(date +%Y%m%d_%H%M%S)"
```

默认使用已验收方案。转向实验候选未通过全部对照条件，不作为默认版本。项目只验证平整地面仿真，尚未验证实机、真实硬件延迟、复杂地形或逐帧多话题同步。
