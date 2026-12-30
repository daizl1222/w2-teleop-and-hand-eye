#!/usr/bin/env bash
# W2 遥操可视化数采台 — 独立一键启停脚本（零外部项目依赖，不干扰正在运行的遥操）
# 用法:
#   ./capture.sh start    # 启动本机数据接收(:8093) + 大脑头部相机 + 大脑数采网页(:8088)
#   ./capture.sh stop     # 仅停止数采与相机（不影响遥操控制）
#   ./capture.sh status   # 查看数采运行状态
#   ./capture.sh deploy   # 将本目录代码同步部署到大脑

set -euo pipefail

DIR="$(cd "$(dirname "$0")" && pwd)"
BRAIN="user@192.168.2.201"
SOCK="/tmp/w2-brain-ssh.sock"
REMOTE_DIR="/home/user/Downloads/w2-teleop-capture"
HEAD_SERIAL="335222072372"
PORT="8088"

ssh_brain() {
  ssh -o ControlMaster=auto -o ControlPersist=8h -o ControlPath="$SOCK" -o ConnectTimeout=5 "$BRAIN" "$@"
}

deploy_brain() {
  echo "==> 同步独立数采项目到大脑 ${BRAIN}:${REMOTE_DIR} ..."
  ssh_brain "mkdir -p ${REMOTE_DIR}/kinematics"
  scp -q -o ControlMaster=auto -o ControlPersist=8h -o ControlPath="$SOCK" \
    "$DIR/teleop_capture_server.py" "$DIR/index.html" "$DIR/rgb_ring.py" "$DIR/rs_head_ring.py" "$DIR/init_pose.json" \
    "${BRAIN}:${REMOTE_DIR}/"
  scp -q -o ControlMaster=auto -o ControlPersist=8h -o ControlPath="$SOCK" \
    "$DIR/kinematics/"* "${BRAIN}:${REMOTE_DIR}/kinematics/"
  echo "    同步完成。"
}

start_all() {
  echo "==> [1/2] 启动本机 (.18) 数据集接收服务 (:8093 -> /home/user/datasets)..."
  if ! systemctl --user is-active --quiet w2-dataset-receiver.service; then
    systemctl --user reset-failed w2-dataset-receiver.service 2>/dev/null || true
    systemd-run --user --unit=w2-dataset-receiver \
      /usr/bin/python3 -u "$DIR/dataset_receiver.py" --host 0.0.0.0 --port 8093 >/dev/null
  fi

  echo "==> [2/2] 启动大脑 (192.168.2.201) 头部相机推流与独立数采网页 (:${PORT})..."
  ssh_brain "REMOTE_DIR=${REMOTE_DIR} HEAD_SERIAL=${HEAD_SERIAL} PORT=${PORT} bash -s" <<'REMOTE'
set -e
source /opt/ros/humble/setup.bash

if ! pgrep -f 'python3.*rs_head_ring\.py' >/dev/null 2>&1; then
  python3 - <<PY
import subprocess
log = open("/tmp/rs_head_ring.log", "wb")
p = subprocess.Popen(
    ["python3", "-u", "${REMOTE_DIR}/rs_head_ring.py", "head", "${HEAD_SERIAL}"],
    cwd="${REMOTE_DIR}",
    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
)
print("    rs_head_ring.py PID:", p.pid)
PY
  sleep 2
else
  echo "    rs_head_ring.py 已在运行"
fi

pkill -9 -f 'python3.*teleop_capture_server\.py' 2>/dev/null || true
sleep 0.5
python3 - <<PY
import subprocess
log = open("/tmp/w2_teleop_capture.log", "wb")
p = subprocess.Popen(
    ["python3", "-u", "${REMOTE_DIR}/teleop_capture_server.py", "--port", "${PORT}"],
    cwd="${REMOTE_DIR}",
    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True,
)
print("    teleop_capture_server.py PID:", p.pid)
PY
sleep 2
REMOTE

  echo ""
  echo "============================================================"
  echo "  独立数采台已就绪！打开浏览器："
  echo "  http://192.168.2.201:${PORT}"
  echo "  快捷键: R 开始录制 · S 保存成功 · D 作废重录"
  echo "  数据保存路径: /home/user/datasets/w2_dual_pico_<时间戳>/"
  echo "============================================================"
}

stop_all() {
  echo "==> 停止数采网页与头部相机推流（遥操控制保持不变）..."
  ssh_brain "pkill -9 -f 'python3.*(teleop_capture_server|rs_head_ring)\.py' 2>/dev/null || true" 2>/dev/null || true
  systemctl --user stop w2-dataset-receiver.service 2>/dev/null || true
  echo "已停止。"
}

show_status() {
  echo "=== 本机数据接收服务 ==="
  systemctl --user is-active w2-dataset-receiver.service || true
  echo "=== 大脑数采进程 ==="
  ssh_brain "pgrep -af 'python3.*(teleop_capture_server|rs_head_ring)\.py' || echo STOPPED" || echo "OFFLINE"
  echo "=== HTTP 状态 ==="
  curl --noproxy '*' -sS --max-time 3 "http://192.168.2.201:${PORT}/api/status" | \
    python3 -c "import sys,json; d=json.load(sys.stdin); print('arms_online:', d['arms_online'], '| state:', d['rec_state'], '| cam_fps:', d['cam_fps'], '| episodes:', d['episode_count'], '| output:', d['output_root'])" 2>/dev/null || echo "UNREACHABLE"
}

case "${1:-start}" in
  start)  start_all ;;
  stop)   stop_all ;;
  status) show_status ;;
  deploy) deploy_brain ;;
  *)      echo "用法: $0 {start | stop | status | deploy}" >&2; exit 2 ;;
esac
