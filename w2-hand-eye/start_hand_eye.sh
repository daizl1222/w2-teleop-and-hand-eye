#!/usr/bin/env bash
set -euo pipefail

CMD="${1:-start}"
LOCAL_DIR="/home/user/.gemini/antigravity/scratch/w2-hand-eye"
REMOTE_DIR="/home/user/Downloads/w2-hand-eye"
SSH_KEY="$HOME/.ssh/id_ed25519_a100"
BRAIN="user@192.168.2.201"
CEREBELLUM="user@192.168.2.101"

stop_all() {
  echo "==> 停止盖章服务与臂部跟随驱动..."
  ssh -i "$SSH_KEY" -o BatchMode=yes -o ConnectTimeout=4 "$BRAIN" '
    for pat in "^python3.*hand_eye_server.py" "^python3.*w2_pico.py" "^python3.*rs_head_ring.py"; do
      pids=$(pgrep -f "$pat" || true)
      if [ -n "$pids" ]; then kill -TERM $pids 2>/dev/null || true; fi
    done
    sleep 0.8
  ' || true
  ssh -i "$SSH_KEY" -o BatchMode=yes -o ConnectTimeout=4 "$CEREBELLUM" '
    pids=$(pgrep -f "^/usr/bin/python3.*dual_arm_follow.py" || true)
    if [ -n "$pids" ]; then
      kill -INT $pids 2>/dev/null || true
      sleep 0.8
      kill -KILL $pids 2>/dev/null || true
    fi
  ' || true
  echo "    已停止。"
}

start_all() {
  echo "==> [1/3] 启动小脑 (192.168.2.101) 双臂跟随驱动..."
  ssh -i "$SSH_KEY" -o BatchMode=yes -o ConnectTimeout=5 "$CEREBELLUM" '
    # 停止开机默认 tl_driver_node，释放 6001 端口
    pids_def=$(pgrep -f "^/usr/bin/python3.*tl_driver_node" || true)
    if [ -n "$pids_def" ]; then kill -TERM $pids_def 2>/dev/null || true; sleep 2.5; fi
    if ! pgrep -f "^/usr/bin/python3.*dual_arm_follow.py" >/dev/null 2>&1; then
      cd /home/user/fd_ws/config-maintenance/w2-pico-dual
      source /opt/ros/humble/setup.bash
      source /home/user/fd_ws/install/setup.bash
      setsid -f /usr/bin/python3 -u dual_arm_follow.py --ros-args -r __node:=tl_driver \
        --params-file /home/user/fd_ws/install/tl_driver/share/tl_driver/config/tl_driver_config.yaml \
        -p allow_power_on:=true > /tmp/dual_arm_follow.log 2>&1 < /dev/null
      sleep 2.5
      echo "    dual_arm_follow.py 已启动"
    else
      echo "    dual_arm_follow.py 已在运行"
    fi
    tail -n 3 /tmp/dual_arm_follow.log || true
  '

  echo "==> [2/3] 启动大脑 (192.168.2.201) 闭环轨迹代理 (w2_pico.py)..."
  ssh -i "$SSH_KEY" -o BatchMode=yes -o ConnectTimeout=5 "$BRAIN" '
    if ! pgrep -f "^python3.*w2_pico.py" >/dev/null 2>&1; then
      cd /home/user/Downloads/w2-pico-teleop-20261215
      source /opt/ros/humble/setup.bash
      setsid -f python3 -u w2_pico.py --bind 192.168.2.201 --mode both --enable-arms \
        --pico-ip 192.168.2.100 --yaw -178.00 > /tmp/w2_pico_live.log 2>&1 < /dev/null
      sleep 1.5
      echo "    w2_pico.py 已启动"
    else
      echo "    w2_pico.py 已在运行"
    fi
  '

  echo "==> [3/3] 启动大脑 (192.168.2.201) 手眼标定与 6D 自动盖章台 (:8090)..."
  ssh -i "$SSH_KEY" -o BatchMode=yes "$BRAIN" "mkdir -p $REMOTE_DIR"
  scp -q -i "$SSH_KEY" -o BatchMode=yes "$LOCAL_DIR/hand_eye_server.py" "$LOCAL_DIR/index.html" "$BRAIN:$REMOTE_DIR/"
  ssh -i "$SSH_KEY" -o BatchMode=yes -o ConnectTimeout=5 "$BRAIN" '
    pids_rs=$(pgrep -f "^python3.*rs_head_ring.py" || true)
    if [ -n "$pids_rs" ]; then kill -TERM $pids_rs 2>/dev/null || true; sleep 0.6; fi
    pids_he=$(pgrep -f "^python3.*hand_eye_server.py" || true)
    if [ -n "$pids_he" ]; then kill -TERM $pids_he 2>/dev/null || true; sleep 0.8; fi
    source /opt/ros/humble/setup.bash
    setsid -f python3 -u /home/user/Downloads/w2-hand-eye/hand_eye_server.py --port 8090 > /tmp/w2_hand_eye.log 2>&1 < /dev/null
    sleep 2.5
    cat /tmp/w2_hand_eye.log
  '

  echo ""
  echo "============================================================"
  echo "  W2 自动盖章控制台已就绪！"
  echo "  浏览器打开: http://192.168.2.201:8090"
  echo "  (注: 默认未启动灵巧手进程，右手保持锁定握持印章)"
  echo "============================================================"
  status_all
}

status_all() {
  echo "=== 状态检查 ==="
  curl --noproxy '*' -s -m 3 http://192.168.2.201:8090/api/status | python3 -c "
import sys, json
d = json.load(sys.stdin)
print(f\"  相机 FPS: {d['cam_fps']} | 右臂在线: {d['arms_online']} | 已标定: {d['calibrated']} | 动作: {d['action_status']}\")
print(f\"  TCP偏置(mm): {d['tcp_in_ee_mm']} | 悬停={d['approach_height_mm']}mm, 压速={d['press_speed_mms']}mm/s, 微调={d['press_z_offset_mm']}mm, 保压={d['dwell_s']}s\")
" 2>/dev/null || echo "  :8090 未响应"
}

case "$CMD" in
  start)   start_all ;;
  stop)    stop_all ;;
  restart) stop_all; sleep 1.0; start_all ;;
  status)  status_all ;;
  *)
    echo "用法: $0 {start|stop|restart|status}"
    exit 1
    ;;
esac
