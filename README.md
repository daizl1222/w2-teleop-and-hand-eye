# W2 Dual-Arm Teleoperation, HDF5 Data Capture & Eye-to-Hand 6D Stamping

W2 双臂机器人（TCB710 7 轴双臂 + Eco12 双灵巧手 + 头部 RealSense D435）的完整遥操、数采与传统手眼标定盖章工程。

## 仓库目录

### 1. `w2-hand-eye/` — 右臂眼在手外手眼标定 & 6D 精准盖章台（`:8090`）
- `hand_eye_server.py` / `index.html`：头部 D435 RGB-D + AprilTag 36h11 眼在手外标定（`cv2.calibrateHandEye` 5 算法自动择优 + 逐样本残差诊断）、四点法 & 一键平贴 6D TCP 标定、RANSAC 3D 平面拟合 + 射线求交 + 文档转角估计、Active-Set 7 轴多初始种子脱奇异逆解、四阶段笛卡尔直线精准盖章与避让视野待机位。
- `start_hand_eye.sh`：一键启停脚本（`start | stop | restart | status`，可软链为 `~/w2_stamp.sh`）。
- `hand_eye_right.json` / `calib_samples_right.json`：已验证的右臂手眼外参（`4.97 mm / 1.43°`）、印章 6D TCP 偏置及 27 组标定样本。
- `kinematics/` & `rgb_ring.py`：TCB710 URDF 正运动学与共享内存图像环依赖。

### 2. `w2-teleop-capture/` — 独立全速 HDF5 遥操数采台（`:8088`）
- `teleop_capture_server.py` / `index.html`：只读订阅实时双臂状态、头部相机、灵巧手状态，按 `w2_dual_hdf5_v1` 格式录制并通过局域网高速落盘到本机。
- `rs_head_ring.py` / `rgb_ring.py` / `dataset_receiver.py` / `capture.sh`
- `init_pose.json` / `pico_calibration.json` / `kinematics/`

### 3. `w2-teleop-launcher/` — 一键双臂遥操 & Eco12 双灵巧手控制
- `w2_teleop.sh`：一键启停本机 PICO 转发、小脑双臂跟随驱动、大脑遥操与数采服务（可软链为 `~/w2.sh`）。
- `dual_hand_teleop.py`：双 Eco12 灵巧手独立柔顺抓取/对捏控制桥（支持四指自适应抓取 `four_finger` 与三指对捏 `tripod`，含电流保护与 CiA-402 故障自恢复）。

## 快速启动

```bash
# 启动手眼标定 & 6D 精准盖章台 (http://192.168.2.201:8090)
~/w2_stamp.sh start

# 启动完整 PICO 双臂遥操 + 灵巧手 + 数采台 (http://192.168.2.201:8088)
~/w2.sh start
```
