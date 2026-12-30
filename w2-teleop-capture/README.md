# W2 双臂 PICO 遥操可视化数采台（完全独立项目）

完全自包含的 W2 双臂遥操 HDF5 数采项目，**不依赖** `w2-dual-capture` 或 `w2-pico-teleop` 目录，只读订阅 ROS 2 话题，不影响正在运行的遥操控制。

## 快速使用

```bash
cd /home/user/.gemini/antigravity/scratch/w2-teleop-capture

./capture.sh start    # 单独一键启动数采（本机落盘服务 + 大脑头部相机 + 数采网页 :8088）
./capture.sh status   # 查看状态
./capture.sh stop     # 仅停止数采与相机（不影响遥操）
./capture.sh deploy   # 修改本地代码后同步到大脑
```

打开浏览器：**`http://192.168.2.201:8088`**
- 快捷键：**`R`** 开始录制 · **`S`** 保存成功 · **`D`** 作废重录
- 数据严格按 `w2_dual_hdf5_v1` 格式保存，并自动通过千兆有线口直存本机 `/home/user/datasets/w2_dual_pico_<时间戳>/`。

## 目录结构
- `capture.sh` — 一键启停与部署脚本
- `teleop_capture_server.py` — 后端录制与 HTTP API 服务
- `index.html` — 可视化数采前端页面
- `rs_head_ring.py` / `rgb_ring.py` — 头部 RealSense D435 共享内存推流与读取
- `kinematics/` — 独立内置的双臂标定后正运动学（`urdf_kinematics.py`, `frames.py`, `so3.py`, `TCB710_06N.urdf`）
- `dataset_receiver.py` — 本机 `.18` 千兆直传接收服务（`:8093`）
- `init_pose.json` — 已保存的对称初始位姿
