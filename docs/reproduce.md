# 复现与验收

以 Ubuntu 24.04、ROS 2 Jazzy、Gazebo Harmonic 为环境。先按[首页](../README.md)完成依赖安装和工作区构建。以下命令从仓库根目录执行，运行记录请保存在新目录。

## 底盘与抓取

各终端加载 ROS 和同一工作区，使用独立域：

```bash
source /opt/ros/jazzy/setup.bash
source install/local_setup.bash
export ROS_DOMAIN_ID=81 ROS_AUTOMATIC_DISCOVERY_RANGE=LOCALHOST
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp GZ_IP=127.0.0.1
```

启动底盘：

```bash
ros2 launch training_control control.launch.py
```

另开终端，加载相同环境后使用官方键盘控制节点：

```bash
ros2 run teleop_twist_keyboard teleop_twist_keyboard --ros-args \
  -p stamped:=true -p use_sim_time:=true -r cmd_vel:=/base_controller/cmd_vel
```

固定抓取需单独启动：

```bash
ros2 launch training_control control.launch.py spawn:=pickup sensors:=true
# 另一终端
ros2 run training_control pickup --ros-args -p use_sim_time:=true -p mode:=pickup
```

检查轮组与里程计反馈、停止发布后的停车状态，以及抬升结束时的吸附状态。不要同时运行多个速度发布者。

## 视觉识别与训练

创建视觉虚拟环境，以下例子使用 CPU 版 PyTorch：

```bash
v="$HOME/.venvs/training-yolo"
python3 -m venv --system-site-packages "$v"
"$v/bin/python" -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.8.0 torchvision==0.23.0
"$v/bin/python" -m pip install -r vision/requirements.txt
(cd vision/runs/formal && sha256sum -c best.pt.sha256)
"$v/bin/python" tools/check_pickup_frame.py --weights vision/runs/formal/fit/weights/best.pt --confidence 0.325325
DEVICE=cpu OMP_NUM_THREADS=4 bash tools/check_side.sh tool 0 /tmp/check-tool 0.02
```

CUDA 环境可安装与驱动兼容的 PyTorch 版本。`check_side.sh` 运行独立仿真、检测和停车测试，停稳后执行抓取。CPU 推理过慢导致观测过期时，应保留停车规则并如实记录结果。

重新采样使用 Gazebo Transport 的 Python 绑定 `gz.transport13`、`gz.msgs10`；随后训练新权重：

```bash
python3 vision/collect_gazebo.py vision/dataset-new --routes-per-scene 2
source "$HOME/.venvs/training-yolo/bin/activate"
python vision/train.py vision/dataset-new/data.yaml vision/runs/new-formal --batch 12
```

原正式模型训练 35 轮、输入 640、batch 12、随机种子 7。公开候选中的权重只清理了四项路径元数据，张量储存数据保持原样；原始与候选文件的散列见 [weight-provenance.json](../vision/runs/formal/weight-provenance.json)。训练结果来自历史实际训练。

归档证据可离线核对：

```bash
python3 tools/verify_delivery.py
python3 tools/verify_regression.py
```

该检查重放已有记录，不代表重新运行 Gazebo。

## 自主搬运

在非 root 用户、已安装 Ubuntu 24.04 与 ROS 2 Jazzy 的环境中运行。构建脚本锁定 Nav2 依赖，并检查控制器版本 `ros-jazzy-controller-manager` 为 `4.50.0-*`。隔离运行需 bwrap、flock 和 timeout。准备上节视觉环境后执行：

```bash
bash tools/run_m1_local.sh build
```

把输出中 `Ready:` 对应的实际目录赋给 `BUILD_DIR`，执行默认四件测试：

```bash
M1_SPEED_PROFILE=p3 M1_SEED=7 M1_BAR_GAP=1.0 \
  M1_TARGET_CLASSES=tool,instrument,food,medicine \
  bash tools/run_m1_local.sh deliver_all "$BUILD_DIR"
```

运行结束后使用打印的 `Evidence:` 目录作为 `TRIAL_DIR`，执行 `python3 tools/audit_m1_local.py "$TRIAL_DIR"`。单件可使用 `M1_TARGET_CLASS=food bash tools/run_m1_local.sh deliver "$BUILD_DIR"`。完整仿真有宿主进程超时保护。归档通过记录限于指定默认场地。

## Go2

独立工作区不与上述项目共用 ROS 域。环境、纯物理验收、联调及录像入口见 [Go2 使用说明](../go2_ws/README.md)。
