# 三维雷达观测与地图定位

独立仿真节点，不产生底盘、机械臂或导航命令。沿用 `training_control` 的
`odom → base_footprint`、robot_state_publisher 的 `base_footprint → lidar_link`；
只有 AMCL 发布 `map → odom`，不要并行启动另一套定位或静态 map TF。

## 运行（Ubuntu 24.04 / ROS 2 Jazzy）

先按仓库 README 安装依赖并构建。增量构建及静态测试，在仓库根目录：

```bash
source /opt/ros/jazzy/setup.bash
rosdep install --from-paths src/training_localization --ignore-src --rosdistro jazzy -y
colcon build --packages-select training_localization
source install/local_setup.bash
(cd src/training_localization && python3 -m unittest discover -s test -v)
ros2 launch training_localization localization.launch.py --show-args
```

先启动默认入口的控制仿真；所有终端加载同一工作区、使用相同 ROS 域与 RMW。
每次使用新的绝对输出目录；以下第二、三终端替换 RUN 为第一终端打印的路径。

```bash
# 1
RUN=$(mktemp -d /tmp/training-p11.XXXXXX); echo "$RUN"
ros2 launch training_control control.launch.py gui:=false sensors:=true run_directory:="$RUN"

# 2，等仿真生成地图并发布雷达后启动；无显示器用 rviz:=false
ros2 launch training_localization localization.launch.py \
  map:="$RUN/localization.yaml" trajectory:="$RUN/trajectory.csv" rviz:=true

# 3
ros2 topic info -v /training/lidar/points
ros2 topic echo /training/lidar/points --once --no-arr
ros2 run tf2_ros tf2_echo base_footprint lidar_link --ros-args -p use_sim_time:=true
ros2 topic echo /training/localization/reason
# 如需完整失效时序，另开终端采集，勿覆盖已有目录：
ros2 bag record -o "$RUN/p11bag" /clock /tf /tf_static /base_controller/odom \
  /training/lidar/points /training/lidar/scan /training/lidar/walls /amcl_pose \
  /training/localization/pose /training/localization/valid /training/localization/reason
```

地图参数明确传入**本次**生成的墙体地图 localization.yaml，不是本包 config 中
同名的 ROS 参数文件。场地地图坐标与 world 同向。入口默认 x=-0.4、y=0、yaw=0，
若使用 start_y_offset 须把相同偏移传入 y:=，非默认出生点须显式传 x/y/yaw。
不依赖 Gazebo 真值；初始位姿错误时重新初始化，不能把低协方差当成绝对正确。

## 输出与有效性

- /training/lidar/points：传感器 QoS 订阅；核对 lidar_link、仿真时间、单调非零
  帧戳、FLOAT32 xyz、行步长及固定外参 (-0.06,0,0.40) m、无旋转。不支持自定义安装。
- /training/lidar/scan：LaserScan，原 lidar_link 原点、原帧戳，按水平距离取 360
  个方位最近点，半开角区间 [-π,π)，0.17–9 m。高度按 base_footprint 计算，
  0.05–0.61 m 包含 0.20 m 箱体、挡杆与墙体。剔除底盘/轮组及收臂包络；
  使用时保持空载手臂收起。遮挡、扫线间空隙和屏蔽区域均不可当作可通行证据。
- /training/lidar/walls：高度下界改为 0.26 m，单独投影用于 AMCL，
  避免把箱体或挡杆匹配到墙上。RViz 中橙色为全障碍、青色为墙；可开启 Raw 3D。
  /map 只含定位用墙体，规划层还须使用 field.yaml 及实时障碍。
- /training/localization/pose：PoseStamped，map 下每个有效 AMCL 帧只发布一次；
  /training/localization/valid：Bool；/training/localization/reason：String。
  下游同时检查状态心跳、位姿及雷达新鲜度，失效立即弃用旧缓存。仅 TF 存在不够。
  默认无有效点云、墙体方位不足 12、仿真时间戳过期 0.50 s 或来自未来、
  1 s 单调时钟未收到有效点云、AMCL 未匹配点云帧戳、缺 TF、位置标准差任一轴
  超过 0.20 m、航向标准差超过 0.25 rad 时拒绝输出有效位姿。阈值为初值，待标定。
  静止时 AMCL 浮点累加会产生接近零的负方差。仅对 X/Y（m²）、航向（rad²）的
  方差下界允许绝对舍入误差 512 × math.ulp(1.0) ≈ 1.137×10⁻¹³，不改原消息、
  不放宽上界；协方差 36 项均须有限。
  采用 Jazzy AMCL 的 abs(dx) > update_min_d 判断配合 -0.001 m 与每次重采样，
  让静止时也有当前扫描估计；需实测静止漂移和重复采样导致的协方差收缩。

### AMCL 断流后的恢复

正常启动和连续输入不额外等待。检测到 stale_pose 后，即使仍有新点云，
也不会用积压位姿恢复 valid。首个与点云同戳、时间及协方差合格的 AMCL
回调以**收到时的本机仿真时钟**一次性记录水位，返回 waiting_for_fresh_amcl。
只有之后与点云同戳、严格晚于水位且通过原有时效、协方差、位姿及 TF 检查的帧
才恢复输出；连续积压回调不会逐包移动水位。若尚未恢复就发生第二次断流，
按匹配回调的仿真接收时间判断：静默严格超过 max_age_s 时废弃旧水位和候选帧，
保持失效，下一次合格回调再记录一次新水位。时钟回拨时立即报告 clock_reset，
清除点云、位姿、已发帧戳与旧水位；在新时间轴重新收齐有效输入后方可恢复。
回拨前后的轨迹分段评价，不可把跨时钟重置的记录视为单调序列。

## 离线复核与验收边界

### 运动误差对照：固定口径

此处只定义离线分析方法。合成回归不含直线、转弯或横滑的实测轨迹，未设定定位精度验收阈值。

1. 每次试验前固定提交、场地与地图、初始位姿、场景及仿真时钟起止事件。
   空旷直线、原地转弯、差速横滑各自保存独立 bag 和输出目录，保留失败与无定位时段。
   不能按首次或末次成功定位裁剪评估窗口。记录上文话题、实际指令与环境配置，
   同时保留隔离的仿真记录；**试验结束后**才从记录中提取真值，不接入在线定位或控制。
2. 同一时钟段导出两份有表头的 UTF-8 CSV。stamp_ns 是正整数仿真纳秒，须严格递增，
   数值须有限，单位 m、rad；重置后另建文件。两份均以 base_footprint 为参考点：
   - trajectory.csv：`stamp_ns,x,y,yaw,odom_x,odom_y,odom_yaw`。在线节点独占创建，
     前三项位姿在 map 下，后三项为同戳 odom 下的位姿。此文件仅有通过门控的 AMCL 帧。
   - truth.csv：`stamp_ns,x,y,yaw`。Gazebo world 与场地 map 同向同原点。
     若导出的是其他链接，先用已知外参转换，不用待评轨迹拟合。
3. 在分析副本上使用预先确定的 BEGIN_NS、END_NS（含端点，0 ≤ BEGIN_NS < END_NS）。
   下例为默认入口；其他起点将 --start 换成记录的 odom 原点在 map 下的 x、y、yaw，
   不随结果调整。先确认目标输出文件不存在。

```bash
ros2 run training_localization compare_trajectories "$RUN/trajectory.csv" "$RUN/truth.csv" \
  --start -0.4 0 0 --max-skew-ms 20 --window-ns "$BEGIN_NS" "$END_NS" > "$RUN/errors.json"
```

两份数据均限于闭区间内，逐定位帧找最近真值，等距取较早者，不插值，可复用真值。
固定时间差 ≤20 ms；这是对时容差，不是定位精度目标。不传 --window-ns 时兼容原命令，
取两文件最早至最晚时刻（requested=false），无法体现两端都没记录的时段。
缺列、重复列、缺值、乱序、重复时间戳、窗口内缺任一轨迹或零匹配均非零退出，
保留 stderr 与原始数据，不把失败当成零误差。

- per_sample 保留窗口内逐帧时间、最近真值时刻及偏差；skew_exceeded 帧不计入误差。
  两方法使用同一批匹配帧，分别输出平面欧氏误差（m）、跨 ±π 折返后的最短绝对航向差（rad），
  errors 按样本等权给出 RMS、P95 和最大值。仅评价同戳里程计，不能代表全程里程计独立可用性。
- matched_ratio 分母是窗口内定位帧数，unique_truth_matches 是用到的不同真值帧数。
  window 按 fixes、truth、matched 分列首尾空窗、最大相邻间隔和含首尾的最长空窗（秒）。
  span_ratio 只表示首末样本跨度占窗口时长的比例，内部可能断流；零时长时为 null。
  结合 bag 的 valid、reason 检查失效与恢复，不能拿匹配率或首末跨度代替全程可用率。

复现实验清单（尚未在 Gazebo 验收）：

1. 入口静止、空旷直线、原地转弯、差速横滑各自记录轨迹、命令、地图及误差。
2. 在多种距离复核箱体正面、挡杆横杆及立柱，记录原始点、橙色扫描和 RViz 截图；
   验证地面及自车不误占用，报告盲区或漏检。合成射线测试不能替代这些证据。
3. 独立 ROS 域离线回放，分别去掉 /tf_static、截断点云、截断 AMCL 位姿或
   提供超限协方差，检查 valid=false、reason、停止输出有效位姿；恢复完整输入后
   核对新帧才允许恢复。回放时不要同时发布原 bag 里的待测节点输出或重复 TF。
