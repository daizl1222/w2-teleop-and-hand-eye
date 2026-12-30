# W2 右臂眼在手外手眼标定 & 6D 精准盖章系统 (`w2-hand-eye`)

面向 W2 双臂机器人（右臂 TCB710 + 头部 RealSense D435）的独立手眼标定与四阶段笛卡尔直线精准盖章控制台。

## 目录结构

- `hand_eye_server.py` — 大脑端主服务（默认端口 `8090`），包含：
  - 头部 RealSense D435 RGB + 对齐深度采集与出厂内参读取（并同步镜像 RGB 到 `/dev/shm/w2_rgb_head.npy`）
  - AprilTag 36h11 眼在手外（Eye-to-Hand）手眼标定（`cv2.calibrateHandEye` 5 算法自动择优 + 逐样本残差诊断）
  - 印章 6D TCP 标定（支持四点法纯运动学求解 + 无遮挡一键平贴 6D TCP 标定）
  - 在线视觉定位（支持鼠标点击 + 自动识别纸面红色「盖章区」/ 标记 / AprilTag）+ 局部点云 RANSAC 3D 平面拟合 + 像素射线求交 + 文档旋转角估计
  - Active-Set 7 轴加权逆解（严格保平 + 柔和绕轴）与四阶段笛卡尔直线轨迹（预定位悬停 → 慢速法向直线下压 → 静止保压 → 严格法向垂直抬起）
  - 避让视野待机位记录、一键退回与「盖完自动退回」
- `index.html` — 浏览器交互控制台前端（`http://192.168.2.201:8090`）
- `start_hand_eye.sh` — 一键启停/部署脚本（本机软链为 `~/w2_stamp.sh`）
- `hand_eye_right.json` — 已标定好的右臂手眼外参（`4.97 mm / 1.43°`）、印章 6D TCP 偏置与盖章参数
- `calib_samples_right.json` — 27 组有效手眼标定原始样本
- `rgb_ring.py` & `kinematics/` — 共享内存图像环与 TCB710 URDF 正运动学/坐标系依赖

## 一键使用（本机 PC）

```bash
# 启动全套盖章服务（小脑 dual_arm_follow + 大脑 w2_pico + :8090 盖章台）
~/w2_stamp.sh start

# 查看运行状态与标定参数
~/w2_stamp.sh status

# 重启服务
~/w2_stamp.sh restart

# 停止服务（释放 .14 示教器控制权）
~/w2_stamp.sh stop
```

启动后在浏览器打开：`http://192.168.2.201:8090`
