#!/usr/bin/env bash
# W2 双臂 PICO 遥操 + HDF5 数采 一键启停脚本
# 用法:
#   ./w2_teleop.sh start [YAW]     # 一键拉起 本机 + 小脑 + 大脑全部遥操与数采服务（默认 YAW=-137.18）
#   ./w2_teleop.sh calibrate       # 读取当前手持静止 Neutral yaw 并自动重标定重启大脑遥操
#   ./w2_teleop.sh status          # 查看三台机器服务状态
#   ./w2_teleop.sh stop            # 一键停止全部服务

set -euo pipefail

BRAIN="user@192.168.2.201"
CEREBELLUM="user@192.168.2.101"
SOCK_BRAIN="/tmp/w2-brain-ssh.sock"
SOCK_CERE="/tmp/w2-cerebellum-ssh.sock"
PICO_LOG="/home/user/Documents/Codex/2026-12-07/new-chat/work/migration/xrobotoolkit-20261216.log"
CALIB_JSON="/home/user/Documents/Codex/2026-12-07/new-chat/work/migration/w2-pico-teleop/pico_calibration.json"
DEFAULT_YAW="$(python3 -c "import json; d=json.load(open('$CALIB_JSON')); print(f\"{float(d['yaw_deg']):.2f}\")" 2>/dev/null || echo "-178.00")"

ssh_brain() {
  ssh -i ~/.ssh/id_ed25519_a100 -o ControlMaster=auto -o ControlPersist=8h -o ControlPath="$SOCK_BRAIN" -o ConnectTimeout=5 "$BRAIN" "$@"
}

ssh_cere() {
  ssh -i ~/.ssh/id_ed25519_a100 -o ControlMaster=auto -o ControlPersist=8h -o ControlPath="$SOCK_CERE" -o ConnectTimeout=5 "$CEREBELLUM" "$@"
}

start_local() {
  echo "==> [1/3] 启动本机 (.18) PICO 接收、转发与数据集落盘服务..."
  if ! systemctl --user is-active --quiet w2-xrt-pc-service.service; then
    systemctl --user reset-failed w2-xrt-pc-service.service 2>/dev/null || true
    systemd-run --user --unit=w2-xrt-pc-service \
      --working-directory=/opt/apps/roboticsservice \
      --setenv=LD_LIBRARY_PATH=/opt/apps/roboticsservice:/opt/apps/roboticsservice/lib \
      /usr/bin/env -u http_proxy -u https_proxy -u all_proxy -u HTTP_PROXY -u HTTPS_PROXY -u ALL_PROXY \
      /opt/apps/roboticsservice/RoboticsServiceProcess >/dev/null
  fi
  if ! systemctl --user is-active --quiet w2-pico-sender.service; then
    systemctl --user reset-failed w2-pico-sender.service 2>/dev/null || true
    systemd-run --user --unit=w2-pico-sender \
      --working-directory=/home/user/Documents/Codex/2026-12-07/new-chat \
      /bin/bash -lc "/home/user/miniconda3/envs/xrobotoolkit310/bin/python -u work/migration/w2-pico-teleop/pico_sender.py --xrobotoolkit-root /home/user/705VR/xrobotoolkit_ws/XRoboToolkit-Teleop-Sample-Python --report-neutral-yaw --udp-host 192.168.2.201 --udp-port 17051 | tee -a $PICO_LOG" >/dev/null
  fi
  if ! systemctl --user is-active --quiet w2-dataset-receiver.service; then
    systemctl --user reset-failed w2-dataset-receiver.service 2>/dev/null || true
    systemd-run --user --unit=w2-dataset-receiver \
      /usr/bin/python3 -u /home/user/.gemini/antigravity/scratch/w2-teleop-capture/dataset_receiver.py \
      --host 0.0.0.0 --port 8093 >/dev/null
  fi
  echo "    本机服务已就绪 (数据集保存路径: /home/user/datasets)"
}

start_cerebellum() {
  echo "==> [2/3] 启动 W2 小脑 (192.168.2.101) 双臂跟随驱动..."
  ssh_cere "bash -s" <<'REMOTE'
set -e
cat <<'EOF' > /tmp/fastrtps_udp_only.xml
<?xml version="1.0" encoding="UTF-8" ?>
<profiles xmlns="http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles">
  <transport_descriptors>
    <transport_descriptor>
      <transport_id>udp_transport</transport_id>
      <type>UDPv4</type>
    </transport_descriptor>
  </transport_descriptors>
  <participant profile_name="udp_only_participant" is_default_profile="true">
    <rtps>
      <userTransports>
        <transport_id>udp_transport</transport_id>
      </userTransports>
      <useBuiltinTransports>false</useBuiltinTransports>
    </rtps>
  </participant>
</profiles>
EOF

if ! pgrep -f 'python3.*dual_arm_follow\.py' >/dev/null 2>&1; then
  pkill -f 'tl_driver' 2>/dev/null || true
  sleep 2
  source /opt/ros/humble/setup.bash
  source /home/user/fd_ws/install/setup.bash
  export FASTRTPS_DEFAULT_PROFILES_FILE=/tmp/fastrtps_udp_only.xml
  python3 - <<'PY'
import subprocess
log = open("/tmp/dual_arm_follow.log", "wb")
p = subprocess.Popen(
    ["/usr/bin/python3", "-u", "dual_arm_follow.py",
     "--ros-args", "-r", "__node:=tl_driver",
     "--params-file", "/home/user/fd_ws/install/tl_driver/share/tl_driver/config/tl_driver_config.yaml",
     "-p", "allow_power_on:=true"],
    cwd="/home/user/fd_ws/config-maintenance/w2-pico-dual",
    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
)
print("    dual_arm_follow.py PID:", p.pid)
PY
  sleep 3
else
  echo "    dual_arm_follow.py 已在运行"
fi
tail -n 3 /tmp/dual_arm_follow.log 2>/dev/null || true
REMOTE
}

start_brain() {
  local yaw="${1:-$DEFAULT_YAW}"
  echo "==> [3/3] 启动 W2 大脑 (192.168.2.201) 遥操 (yaw=${yaw}°)、头部相机与数采网页..."
  ssh_brain "YAW=${yaw} bash -s" <<'REMOTE'
set -e
source /opt/ros/humble/setup.bash

# 1. 头部 RealSense D435 推流
if ! pgrep -f 'python3.*rs_head_ring\.py' >/dev/null 2>&1; then
  python3 - <<'PY'
import subprocess
log = open("/tmp/rs_head_ring.log", "wb")
p = subprocess.Popen(
    ["python3", "-u", "/home/user/Downloads/w2-teleop-capture/rs_head_ring.py", "head", "335222072372"],
    cwd="/home/user/Downloads/w2-teleop-capture",
    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
)
print("    rs_head_ring.py PID:", p.pid)
PY
else
  echo "    rs_head_ring.py 已在运行"
fi

# 2. 双臂实时遥操 w2_pico.py（若已在运行则保持不动，避免重复重启触发小脑 target_pubs=2 保护）
if ! pgrep -f 'python3.*w2_pico\.py' >/dev/null 2>&1; then
  python3 - <<PY
import subprocess
log = open("/tmp/w2_pico_live.log", "wb")
p = subprocess.Popen(
    ["python3", "-u", "w2_pico.py", "--bind", "192.168.2.201", "--mode", "both",
     "--enable-arms", "--pico-ip", "192.168.2.100", "--yaw", "${YAW}"],
    cwd="/home/user/Downloads/w2-pico-teleop-20261215",
    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
)
print("    w2_pico.py PID:", p.pid)
PY
else
  echo "    w2_pico.py 已在运行"
fi

# 2.5 双灵巧手 Eco12 食指扳机遥操 dual_hand_teleop.py (左右四指握合)
if ! pgrep -f 'python3.*dual_hand_teleop\.py' >/dev/null 2>&1; then
  python3 - <<'PY'
import subprocess
log = open("/tmp/w2_dual_hand.log", "wb")
p = subprocess.Popen(
    ["python3", "-u", "/home/user/Downloads/w2-pico-teleop-20261215/dual_hand_teleop.py", "--max-deg", "85.0"],
    cwd="/home/user/Downloads/w2-pico-teleop-20261215",
    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
)
print("    dual_hand_teleop.py PID:", p.pid)
PY
else
  echo "    dual_hand_teleop.py 已在运行"
fi

# 3. 可视化数采网页 teleop_capture_server.py (:8088)
if ! pgrep -f 'python3.*teleop_capture_server\.py' >/dev/null 2>&1; then
  python3 - <<'PY'
import subprocess
log = open("/tmp/w2_teleop_capture.log", "wb")
p = subprocess.Popen(
    ["python3", "-u", "/home/user/Downloads/w2-teleop-capture/teleop_capture_server.py", "--port", "8088"],
    cwd="/home/user/Downloads/w2-teleop-capture",
    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
)
print("    teleop_capture_server.py PID:", p.pid)
PY
else
  echo "    teleop_capture_server.py 已在运行"
fi
sleep 4
tail -n 2 /tmp/w2_pico_live.log 2>/dev/null || true
REMOTE

  echo ""
  echo "============================================================"
  echo "  全部就绪！打开网页即可录制："
  echo "  http://192.168.2.201:8088"
  echo "  数据自动保存到本机: /home/user/datasets/"
  echo "============================================================"
}

calibrate_yaw() {
  echo "==> 一键热标定 XYZ 朝向（无需重启，0.1 秒生效）..."
  ssh_brain "bash -lc 'source /opt/ros/humble/setup.bash && ros2 topic pub --once /w2_pico/set_yaw std_msgs/msg/String \"{data: auto}\" >/dev/null && sleep 0.3 && grep \"\[yaw-calib\]\" /tmp/w2_pico_live.log | tail -n 1'"
}

show_status() {
  echo "=== 本机 (.18) ==="
  systemctl --user is-active w2-xrt-pc-service w2-pico-sender w2-dataset-receiver || true
  echo "=== 小脑 (.101) ==="
  ssh_cere "bash -s" <<'REMOTE' || echo "OFFLINE"
pgrep -af 'python3.*dual_arm_follow\.py' || echo STOPPED
REMOTE
  echo "=== 大脑 (.201) ==="
  ssh_brain "bash -s" <<'REMOTE' || echo "OFFLINE"
pgrep -af 'python3.*(w2_pico|dual_hand_teleop|rs_head_ring|teleop_capture_server|web_studio|capture_hdf5)\.py' || echo STOPPED
REMOTE
}

stop_all() {
  echo "==> 停止本机、大脑、小脑全部遥操、灵巧手与数采服务..."
  systemctl --user stop w2-xrt-pc-service w2-pico-sender w2-dataset-receiver 2>/dev/null || true
  ssh_brain "bash -s" <<'REMOTE' 2>/dev/null || true
pkill -TERM -f 'python3.*(w2_pico|dual_hand_teleop|teleop_capture_server|web_studio|capture_hdf5|rs_head_ring)\.py' 2>/dev/null || true
sleep 1
pkill -9 -f 'python3.*(w2_pico|dual_hand_teleop|teleop_capture_server|web_studio|capture_hdf5|rs_head_ring)\.py' 2>/dev/null || true
REMOTE
  ssh_cere "bash -s" <<'REMOTE' 2>/dev/null || true
pkill -TERM -f 'python3.*dual_arm_follow\.py' 2>/dev/null || true
sleep 1
pkill -9 -f 'python3.*dual_arm_follow\.py' 2>/dev/null || true
REMOTE
  echo "已全部停止。"
}

case "${1:-start}" in
  start)
    start_local
    start_cerebellum
    start_brain "${2:-$DEFAULT_YAW}"
    ;;
  restart)
    ssh_brain "pkill -9 -f 'python3.*w2_pico\.py' 2>/dev/null || true" 2>/dev/null || true
    ssh_cere "pkill -9 -f 'python3.*dual_arm_follow\.py' 2>/dev/null || true" 2>/dev/null || true
    sleep 1
    start_local
    start_cerebellum
    start_brain "${2:-$DEFAULT_YAW}"
    ;;
  calibrate)
    calibrate_yaw
    ;;
  status)
    show_status
    ;;
  stop)
    stop_all
    ;;
  *)
    echo "用法: $0 {start [YAW] | calibrate | status | stop}" >&2
    exit 2
    ;;
esac
