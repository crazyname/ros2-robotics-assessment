# P9 偏移复测

基线 946b205，WSL Ubuntu、ROS Jazzy、Gazebo、RTX 5070 Laptop。改前改后均使用基线 best.pt（SHA256 4fa268fa84f177c60aa47adce9bbee1e37855fec5d2565cfcc3a934288209743）。历史 offset.zip 记录的权重哈希以 01bb4f97 开头，所以历史 6/8 完成、5/8 真值合格只作参考。

使用 tools/check_side.sh 分域复跑 seed 41、side 0、0.01 m、MEASURE_STOP=1。仪器 +0.03 m 和工具 -0.03 m 改前最后有效 x 为 1.173 和 1.197 m，随后持续 class absent、停车超时。历史录像中箱体上缘出画，原尺寸检测不稳定。只在跟踪中当前帧缺少目标类别时用 800 再检测同一帧，保留原时间戳、置信度、深度关联及失效停车。两例复跑均对准并抓起。侧向路线的视觉剩余距离偏小，接近端预留最多 1 mm，保持原侧向及越界保护。

使用 tools/run_batch.py 分别运行 offset、final，参数 --mm 10 --workers 2 --domain 44。由 tools/report_batch.py 离线核验。偏移 8/8、默认 12/12 均仅抬起指定货物，停车真值两轴均在 10 mm 内。食品 -30 mm 的 x 从历史 10.05 mm 到本轮 8.91 mm。每组为一次完整排程。

tools/run_live_faults.sh 和 tools/report_faults.py 使用原故障入口默认 20 mm 配置，分别检查默认场景及 seed 41、-0.03 m。两组均通过发布者冲突、六项持续停机和恢复检查。CSV 时间从首次故障采样起算。原始日志与录像保留在本地项目 runs/p9-fix41 下，before-instrument、before-tool 为基线，verified 为最终版本。
