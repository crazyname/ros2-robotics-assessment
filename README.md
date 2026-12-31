# ROS 2 移动机器人仿真

本项目有两套独立的仿真工作区。四轮差速机器人负责四类货物的识别、吸取和分类搬运；Unitree Go2 负责平地运动及轻型物品运输。项目仅在仿真环境中验证，没有接入实际机器人。

## 环境

移动机器人使用 Ubuntu 24.04、ROS 2 Jazzy、Gazebo Harmonic、Python 3.12；视觉依赖 PyTorch 2.8.0、torchvision 0.23.0 和 Ultralytics 8.4.0。Go2 使用 MuJoCo 3.3.7，可独立运行。

| 目录 | 内容 |
| --- | --- |
| `src/training_description` | 底盘、机械臂和传感器模型 |
| `src/training_sim`、`src/training_bringup` | 仿真场地、吸盘状态、启动与通信桥接 |
| `src/training_control` | 轮组控制及抓取 |
| `src/training_vision`、`src/training_alignment` | 箱体检测、RGB-D 定位和对准 |
| `src/training_localization`、`src/training_mission` | 定位、导航及分类搬运 |
| `vision/` | 数据采集、训练配置、权重、训练记录 |
| `tools/` | 构建、仿真验证和结果核对 |
| `docs/` | 复现步骤、演示录像及验收数据 |
| `go2_ws/` | 四足机器人独立仿真工作区 |

## 运行

安装 ROS 2 Jazzy、Gazebo Harmonic、rosdep、colcon。首次使用 rosdep 时完成初始化。在仓库根目录执行：

```bash
source /opt/ros/jazzy/setup.bash
rosdep update
rosdep install --from-paths src --ignore-src --rosdistro jazzy -y
source /opt/ros/jazzy/setup.bash
colcon build --base-paths src --symlink-install --cmake-args -DPython3_EXECUTABLE=/usr/bin/python3
source install/local_setup.bash
```

如挂载盘不支持符号链接，可省略 `--symlink-install`。底盘、抓取、视觉与自主搬运的命令见[复现说明](docs/reproduce.md)。四足仿真见 [Go2 使用说明](go2_ws/README.md)。各测试使用同一工作区、相互隔离的 ROS 图，不要同时运行两套仿真。

## 运行记录

| 功能 | 归档证据 |
| --- | --- |
| 底盘 | [键盘遥控与断流停车](docs/evidence/p1-p3/keyboard.mp4) |
| 固定抓取 | [机械臂吸取箱体](docs/evidence/p4/pickup.mp4) |
| 视觉识别 | [工具](docs/evidence/p8-tool-live/camera.mp4)、[仪器](docs/evidence/p8-instrument-10/camera.mp4)、[食品](docs/evidence/p8-food-track/camera.mp4)、[药品](docs/evidence/p8-medicine-track/camera.mp4)；[外部视角](docs/evidence/p8-tool-live/observer.mp4) |
| 自主搬运 | 默认场地四件连续送达，独立审计 4/4 件、7/7 次通道通过，仿真时间 2080.622 s；[独立审计结果](docs/validation/b2-p3-ab/deliver-all-p3-s7-g100.json)，完整录像待补 |
| Go2 | [空载运动](go2_ws/docs/evidence/jazzy-001/b3_1_empty_motion.mp4)、[带载释放](go2_ws/docs/evidence/jazzy-001/b3_2_loaded_carry_release.mp4) |

最新一轮仿真回归：默认场景 **12/12**、偏移场景 **8/8** 完成正确抓取且两轴真实位置误差均在 10 mm 内；20 次均无误抓。默认与偏移两组故障停机检查共 12/12 通过。历史偏移场景为 6/8 完成、5/8 严格真值合格；两次历史失败案例已按同一基线模型复现并在修复后通过（2/2）。历史归档的模型哈希不同，不能视为整组严格同模型对照；最新全量回归只完成一轮，尚无多轮统计。详见 [偏移复测报告与 CSV](docs/evidence/p9-offset-fix/README.md)。冻结测试集历史 mAP50 为 0.907、mAP50–95 为 0.887。训练数据清单、配置、曲线及权重分别见 [manifest.csv](vision/dataset-v2/manifest.csv)、[args.yaml](vision/runs/formal/fit/args.yaml)、[results.csv](vision/runs/formal/fit/results.csv) 和 [best.pt](vision/runs/formal/fit/weights/best.pt)。图像与完整标签集由采集脚本生成，重新采集不保证与历史图像完全相同。

以上为归档仿真结果，不是实机指标或新机器上的保证。自主搬运时间采用仿真时钟。未通过验收的实验方案未纳入默认运行路径。

## 资源与许可

项目使用 ROS 2、Gazebo、ros2_control、Nav2、PyTorch、Ultralytics YOLO、MuJoCo 等公开技术；开发中使用过 AI 辅助编程、测试与文档整理。各组件和第三方资源归属见 [NOTICE](NOTICE) 与[许可说明](LICENSES.md)。
