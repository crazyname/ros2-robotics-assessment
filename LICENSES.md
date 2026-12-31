# 许可与第三方资源

本仓库按组件授权。自定义许可不改变第三方作品的原有授权，也不追溯撤销此前已经授予的使用权。

| 范围 | 许可 |
| --- | --- |
| `src/`、`tools/`、`vision/` 的 YOLO 搬运仿真集成及相应配置、训练和复现代码 | AGPL-3.0-only（[全文](LICENSES/AGPL-3.0.txt)）；保留已有 Apache-2.0 声明 |
| 独立 `go2_ws/` 内项目自有控制、测试及文档 | MITNC-1.0（[全文](LICENSES/MITNC-1.0.txt)）；已有 Apache-2.0 授权不受影响 |
| 原 Apache-2.0 基础工作区、四类物资标签、引用及补丁 | [Apache-2.0](LICENSES/Apache-2.0.txt)，保留原版权、许可和 NOTICE |
| `go2_ws/go2_b3/go2_b3/models/` | [BSD-3-Clause](go2_ws/go2_b3/go2_b3/models/LICENSE)，原模型与网格不受 MITNC 条款约束 |

物资识别采用 [Ultralytics YOLO](https://github.com/ultralytics/ultralytics/tree/v8.4.0)，上游许可见 [Ultralytics](https://www.ultralytics.com/license)。底盘模型设计参考 Linorobot2，机械臂构型和尺度参考 ROBOTIS OpenMANIPULATOR-X 机械规格，见 [NOTICE](NOTICE)。`tools/m1_controller_clock.patch` 是对 [ros2_control 4.50.0](https://github.com/ros-controls/ros2_control/tree/4.50.0) 的适配补丁，保留上游 Apache-2.0 许可。Go2 模型来自 [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/0b8773ab17a2472e819ac366cd9f73d4df352435/unitree_go2)，其原始版权声明和许可证随文件提供。其他依赖遵循各自上游授权。

MITNC-1.0 使用 [MIT + NO CLAUDE 原始版本](https://github.com/the-shop/mitnc/blob/v1.1/versions/MITNC-1.0/LICENSE)，属于源码可用的自定义许可，不是 OSI 认可的开源许可证。它仅适用于上表中可由项目授权的独立自有材料。第三方作品不会被重新授权。
