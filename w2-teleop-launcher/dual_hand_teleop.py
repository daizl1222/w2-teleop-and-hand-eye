#!/usr/bin/env python3
"""Dual Eco12 dexterous hand PICO trigger teleop bridge.

Per-hand grasp modes:
  - Left Eco12  (192.168.2.13): `tripod` (3-finger precision pinch!)
      * ring & pinky stay tucked in palm at 80 deg.
      * thumb2 stays opposed at 80 deg facing index & middle (thumb1 & thumb3 straight at 0° when open).
      * left_trigger (0.0=open .. 1.0=closed) smoothly & independently pinches
        thumb1 (0..42°), thumb3 (0..10°), index (0..48°), middle (0..48°) to meet at one point.
  - Right Eco12 (192.168.2.14): `four_finger` (4 non-thumb fingers 0..85°).

Both hands include per-finger compliant grasp current protection, synchronized
opening, and automatic CiA-402 fault-5 / post-stall re-enable recovery.
"""
import argparse
import json
import os
from pathlib import Path
import shlex
import signal
import socket
import subprocess
import sys
import threading
import time

REMOTE_BRIDGE_CODE = r"""
import glob, json, math, os, select, struct as s, sys, termios as t, time
from contextlib import contextmanager

transaction_gap = 0.006
fd = None

@contextmanager
def serial_port(path='/dev/ttyS1'):
    global fd
    for entry in glob.glob('/proc/[0-9]*/fd/*'):
        try:
            if os.readlink(entry) == path:
                raise RuntimeError('serial port is already in use')
        except OSError:
            continue
    fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        old = t.tcgetattr(fd)
        try:
            settings = t.tcgetattr(fd)
            settings[0] = settings[1] = settings[3] = 0
            settings[2] = t.CS8 | t.CREAD | t.CLOCAL
            settings[4] = settings[5] = t.B115200
            t.tcsetattr(fd, t.TCSANOW, settings)
            yield
        finally:
            t.tcsetattr(fd, t.TCSANOW, old)
    finally:
        os.close(fd)

def crc(b):
    c = 65535
    for v in b:
        c ^= v
        for _ in range(8):
            c = (c >> 1) ^ (0xa001 if c & 1 else 0)
    return c

def tx(f, p, n):
    time.sleep(transaction_gap)
    b = bytes([1, f]) + p
    t.tcflush(fd, t.TCIFLUSH)
    os.write(fd, b + s.pack('<H', crc(b)))
    r = b''
    end = time.monotonic() + 0.25
    while len(r) < n and select.select([fd], [], [], max(0.0, end - time.monotonic()))[0]:
        r += os.read(fd, 256)
    if len(r) != n or r[:2] != b[:2] or crc(r):
        raise RuntimeError('invalid response ' + r.hex())
    return r[2:-2]

def rd(a, n, signed=False):
    r = tx(3, s.pack('>HH', a, n), 5 + 2 * n)
    if r[0] != 2 * n:
        raise RuntimeError('bad length')
    return s.unpack('>' + ('h' if signed else 'H') * n, r[1:])

def wr(a, v):
    b = s.pack('>HH', a, v)
    if tx(6, b, 8) != b:
        raise RuntimeError('write mismatch')

def wm(a, v):
    b = s.pack('>HH', a, len(v))
    if tx(16, b + bytes([2 * len(v)]) + s.pack('>' + 'H' * len(v), *v), 8) != b:
        raise RuntimeError('write mismatch')

def pos():
    return rd(81, 7, True)

def disable():
    try:
        wr(0, 0)
    except Exception:
        pass

def run_bridge(mode, max_deg):
    LIMITS_CDEG = (9000, 9000, 5000, 8500, 8500, 8500, 8500)
    max_cdeg = int(round(min(85.0, float(max_deg)) * 100.0))
    SOFT_CONTACT_CUR = 220.0
    FIRM_GRASP_CUR = 320.0
    MAX_SAFE_CUR = 440.0
    CONTACT_LAG_CDEG = 200
    CLOSE_SPEED_CDEG_S = 4000.0
    SQUEEZE_SPEED_CDEG_S = 1400.0
    OPEN_SPEED_CDEG_S = 5500.0
    PRELOAD_CDEG = 180

    # Active channels & per-channel closed targets (in centi-degrees)
    if mode == 'tripod':
        # 0:thumb1(flex 0..42°), 1:thumb2(opposed 80°), 2:thumb3(tip 0..10°), 3:index(0..48°), 4:middle(0..48°), 5:ring(80°), 6:pinky(80°)
        ACTIVE_IDXS = (0, 1, 2, 3, 4, 5, 6)
        STATIC_GOALS = {1: 8000, 5: 8000, 6: 8000}
        PINCH_MAX = {0: 4200, 2: 1000, 3: 4800, 4: 4800}
        FB_IDXS = (0, 3, 4)
    else:
        ACTIVE_IDXS = (3, 4, 5, 6)
        STATIC_GOALS = {}
        PINCH_MAX = {3: max_cdeg, 4: max_cdeg, 5: max_cdeg, 6: max_cdeg}
        FB_IDXS = (3, 4, 5, 6)

    enabled = False
    original_targets = None
    targets = None
    idle = None
    actual = [0] * 7
    prev_actual = [0] * 7
    finger_vel = [4000.0] * 7
    last_pos_t = time.monotonic()
    ema_cur = [0.0] * 7
    firm_cnt = [0] * 7
    held = [False] * 7
    stuck_open_cnt = [0] * 7
    smooth_trig = 0.0

    with serial_port():
        ch = rd(212, 1)[0]
        if ch not in (7, 65535):
            raise RuntimeError('unexpected channel count: ' + str(ch))
        actual = list(pos())
        avg0 = sum(actual[i] for i in FB_IDXS) / (100.0 * len(FB_IDXS))
        print(json.dumps({'ready': True, 'mode': mode, 'channels': ch, 'four_avg_deg': round(avg0, 2)}), flush=True)
        last_rx = time.monotonic()
        last_tick = time.monotonic()
        last_fb = 0.0
        tick_idx = 0
        pending = b''
        latest_req = {'active': False, 'trig': 0.0}
        try:
            while True:
                timeout = 0.0 if enabled else 0.02
                rlist, _, _ = select.select([sys.stdin], [], [], timeout)
                if rlist:
                    chunk = os.read(sys.stdin.fileno(), 8192)
                    if not chunk:
                        break
                    pending += chunk
                    if len(pending) > 16384:
                        pending = b''
                    lines = pending.split(b'\n')
                    pending = lines.pop()
                    if lines:
                        latest_req = json.loads(lines[-1].decode('utf-8'))
                        last_rx = time.monotonic()

                now = time.monotonic()
                if not latest_req.get('active', False) or (now - last_rx) > 2.0:
                    if enabled:
                        disable()
                        if original_targets is not None:
                            wm(1, original_targets)
                        enabled = False
                    last_tick = now
                    time.sleep(0.02)
                    continue

                raw_trig = max(0.0, min(1.0, float(latest_req.get('trig', 0.0))))
                if not enabled:
                    original_control, *original_targets = rd(0, 8)
                    actual = list(pos())
                    prev_actual = list(actual)
                    finger_vel = [4000.0] * 7
                    last_pos_t = time.monotonic()
                    targets = [max(0, min(LIMITS_CDEG[i], int(actual[i]))) for i in range(7)]
                    wm(1, targets)
                    if any(rd(296, 7)):
                        for word in (0, 128, 0, 6, 7, 15):
                            wr(0, word)
                            time.sleep(0.08)
                        if any(rd(296, 7)):
                            raise RuntimeError('hand joint fault could not be cleared: ' + str(rd(296, 7)))
                    else:
                        for word in (6, 7, 15):
                            wr(0, word)
                            time.sleep(0.05)
                    if rd(0, 1) != (15,):
                        raise RuntimeError('hand enable not confirmed')
                    idle = list(rd(256, 7))
                    current = list(idle)
                    ema_cur = [0.0] * 7
                    firm_cnt = [0] * 7
                    held = [False] * 7
                    stuck_open_cnt = [0] * 7
                    smooth_trig = raw_trig
                    enabled = True
                    last_tick = time.monotonic()
                    continue

                dt = min(max(now - last_tick, 0.005), 0.08)
                last_tick = now
                tick_idx += 1

                smooth_trig += 0.22 * (raw_trig - smooth_trig)

                if tick_idx % 2 == 1:
                    current = rd(256, 7)
                else:
                    new_actual = list(pos())
                    pdt = max(0.015, now - last_pos_t)
                    last_pos_t = now
                    for fi in range(7):
                        finger_vel[fi] = 0.5 * ((new_actual[fi] - prev_actual[fi]) / pdt) + 0.5 * finger_vel[fi]
                    prev_actual = new_actual
                    actual = new_actual

                if tick_idx % 25 == 0:
                    faults = rd(296, 7)
                    if any(faults):
                        actual = list(pos())
                        for fi in ACTIVE_IDXS:
                            if faults[fi]:
                                held[fi] = True
                                targets[fi] = max(0, min(LIMITS_CDEG[fi], actual[fi]))
                        wm(1, targets)
                        for word in (0, 128, 0, 6, 7, 15):
                            wr(0, word)
                            time.sleep(0.06)
                        if any(rd(296, 7)):
                            raise RuntimeError('hand joint fault during control: ' + str(rd(296, 7)))

                need_reenable = False
                for idx in ACTIVE_IDXS:
                    cur_delta = max(0.0, float(current[idx] - idle[idx]))
                    ema_cur[idx] = 0.45 * cur_delta + 0.55 * ema_cur[idx]
                    lim = LIMITS_CDEG[idx]

                    if idx in STATIC_GOALS:
                        # Smoothly move to & hold static posture (thumb1 opposed, ring/pinky tucked)
                        goal = STATIC_GOALS[idx]
                        diff = goal - targets[idx]
                        if abs(diff) > 15:
                            step = max(10, int(CLOSE_SPEED_CDEG_S * dt))
                            targets[idx] = max(0, min(lim, targets[idx] + max(-step, min(step, diff))))
                        continue

                    desired = int(round(smooth_trig * PINCH_MAX[idx]))
                    delta = desired - targets[idx]

                    if delta < -40:
                        held[idx] = False
                        firm_cnt[idx] = 0
                        step = max(10, int(OPEN_SPEED_CDEG_S * dt))
                        targets[idx] = max(desired, max(0, targets[idx] - step))
                        if (actual[idx] - desired) > 300 and abs(finger_vel[idx]) < 400.0:
                            stuck_open_cnt[idx] += 1
                            if stuck_open_cnt[idx] >= 12:
                                need_reenable = True
                        else:
                            stuck_open_cnt[idx] = 0
                    elif (actual[idx] - desired) > 300 and not held[idx]:
                        if abs(finger_vel[idx]) < 400.0:
                            stuck_open_cnt[idx] += 1
                            if stuck_open_cnt[idx] >= 12:
                                need_reenable = True
                        else:
                            stuck_open_cnt[idx] = 0
                    elif delta > 15:
                        stuck_open_cnt[idx] = 0
                        in_contact = (finger_vel[idx] < 800.0) and ((targets[idx] - actual[idx]) >= CONTACT_LAG_CDEG)
                        if in_contact and ema_cur[idx] >= MAX_SAFE_CUR:
                            held[idx] = True
                            targets[idx] = max(0, min(lim, actual[idx] + 100))
                        elif held[idx]:
                            pass
                        elif in_contact and ema_cur[idx] >= FIRM_GRASP_CUR:
                            firm_cnt[idx] += 1
                            if firm_cnt[idx] >= 3:
                                held[idx] = True
                                targets[idx] = max(0, min(lim, actual[idx] + PRELOAD_CDEG))
                            else:
                                step = max(5, int(SQUEEZE_SPEED_CDEG_S * dt))
                                targets[idx] = min(lim, targets[idx] + min(step, delta))
                        elif in_contact and ema_cur[idx] >= SOFT_CONTACT_CUR:
                            firm_cnt[idx] = 0
                            step = max(5, int(SQUEEZE_SPEED_CDEG_S * dt))
                            targets[idx] = min(lim, targets[idx] + min(step, delta))
                        else:
                            firm_cnt[idx] = 0
                            step = max(10, int(CLOSE_SPEED_CDEG_S * dt))
                            targets[idx] = min(lim, targets[idx] + min(step, delta))
                    else:
                        stuck_open_cnt[idx] = 0
                        if ema_cur[idx] >= MAX_SAFE_CUR:
                            targets[idx] = max(0, min(lim, actual[idx] + 100))

                if need_reenable:
                    actual = list(pos())
                    targets = [max(0, min(LIMITS_CDEG[i], int(actual[i]))) for i in range(7)]
                    wm(1, targets)
                    for word in (0, 128, 0, 6, 7, 15):
                        wr(0, word)
                        time.sleep(0.06)
                    stuck_open_cnt = [0] * 7
                    prev_actual = list(actual)
                    finger_vel = [-2000.0] * 7
                else:
                    if mode == 'tripod':
                        wm(1, targets)
                    else:
                        wm(4, targets[3:7])

                if now - last_fb >= 0.08:
                    last_fb = now
                    avg_deg = sum(actual[i] for i in FB_IDXS) / (100.0 * len(FB_IDXS))
                    fingers = [round(actual[i] / 100.0, 1) for i in FB_IDXS]
                    print(json.dumps({'four_avg_deg': round(avg_deg, 2), 'fingers_deg': fingers, 'held': [held[i] for i in FB_IDXS]}), flush=True)
        finally:
            if enabled:
                disable()
                if original_targets is not None:
                    try:
                        wm(1, original_targets)
                    except Exception:
                        pass

run_bridge(__MODE__, __MAX_DEG__)
"""


class Eco12HandClient:
    def __init__(self, side, ip, ssh_key, mode="four_finger", max_deg=85.0):
        self.side = side
        self.ip = ip
        self.ssh_key = ssh_key
        self.mode = mode
        self.max_deg = float(max_deg)
        self.proc = None
        self.ready = False
        self.four_avg_deg = 0.0
        self.fingers_deg = []
        self.held = []
        self.lock = threading.Lock()
        self.last_err = ""

    def start(self):
        self.stop()
        code = (
            REMOTE_BRIDGE_CODE
            .replace("__MODE__", repr(self.mode))
            .replace("__MAX_DEG__", str(self.max_deg))
        )
        cmd = [
            "ssh",
            "-i", self.ssh_key,
            "-o", "StrictHostKeyChecking=no",
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=4",
            "-o", "ServerAliveInterval=5",
            f"root@{self.ip}",
            "python3 -u -c " + shlex.quote(code),
        ]
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            bufsize=0,
        )
        threading.Thread(target=self._read_loop, daemon=True).start()

    def _read_loop(self):
        proc = self.proc
        if not proc or not proc.stdout:
            return
        for raw in proc.stdout:
            line = raw.decode("utf-8", errors="replace").strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
                with self.lock:
                    if msg.get("ready"):
                        self.ready = True
                        self.last_err = ""
                        print(f"[hand-{self.side}] READY ({self.ip}, mode={self.mode}) pos={msg.get('four_avg_deg')}°", flush=True)
                    if "four_avg_deg" in msg:
                        self.four_avg_deg = float(msg["four_avg_deg"])
                    if "fingers_deg" in msg:
                        self.fingers_deg = list(msg["fingers_deg"])
                    if "held" in msg:
                        self.held = list(msg["held"])
            except Exception:
                with self.lock:
                    self.last_err = line
                print(f"[hand-{self.side}] {line}", flush=True)
        with self.lock:
            self.ready = False
        print(f"[hand-{self.side}] bridge exited (rc={proc.poll()})", flush=True)

    def send(self, active, trig_norm):
        if self.proc is None or self.proc.poll() is not None:
            return False
        payload = (json.dumps({"active": bool(active), "trig": round(float(trig_norm), 4)}) + "\n").encode()
        try:
            self.proc.stdin.write(payload)
            self.proc.stdin.flush()
            return True
        except Exception:
            return False

    def stop(self):
        proc = self.proc
        self.proc = None
        with self.lock:
            self.ready = False
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=3.0)
            except Exception:
                proc.kill()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=17053)
    parser.add_argument("--max-deg", type=float, default=85.0)
    parser.add_argument("--left-mode", choices=("tripod", "four_finger"), default="tripod")
    parser.add_argument("--right-mode", choices=("tripod", "four_finger"), default="four_finger")
    parser.add_argument("--ssh-key", default=str(Path.home() / ".ssh/id_ed25519_t507"))
    args = parser.parse_args()

    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import JointState

    rclpy.init()
    node = Node("w2_dual_hand_teleop")
    cmd_pub = node.create_publisher(JointState, "/fd_robot/manipulator/joint_state_cmd", 1)
    state_pub = node.create_publisher(JointState, "/fd_robot/manipulator/current_joint_states", 1)

    hands = {
        "left": Eco12HandClient("left", "192.168.2.13", args.ssh_key, mode=args.left_mode, max_deg=args.max_deg),
        "right": Eco12HandClient("right", "192.168.2.14", args.ssh_key, mode=args.right_mode, max_deg=args.max_deg),
    }
    for h in hands.values():
        h.start()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    sock.setblocking(False)
    sock.bind(("127.0.0.1", args.port))
    print(f"[dual-hand] Listening UDP 127.0.0.1:{args.port} | left={args.left_mode}, right={args.right_mode}", flush=True)

    running = True

    def _stop(_sig, _frame):
        nonlocal running
        running = False

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)

    latest = {"left_trigger": 0.0, "right_trigger": 0.0, "left_tracked": False, "right_tracked": False, "emergency": False}
    last_rx = 0.0
    last_reconnect = {"left": 0.0, "right": 0.0}
    last_log = 0.0

    try:
        while running and rclpy.ok():
            now = time.monotonic()
            for _ in range(32):
                try:
                    raw, _ = sock.recvfrom(4096)
                except BlockingIOError:
                    break
                try:
                    msg = json.loads(raw.decode("utf-8"))
                    latest.update(msg)
                    last_rx = now
                except Exception:
                    pass

            fresh = (now - last_rx) < 0.5 and not latest.get("emergency", False)
            cmd_jaws = []
            state_jaws = []
            for side in ("left", "right"):
                h = hands[side]
                if (h.proc is None or h.proc.poll() is not None) and (now - last_reconnect[side] > 4.0):
                    last_reconnect[side] = now
                    print(f"[hand-{side}] reconnecting...", flush=True)
                    h.start()
                trig = float(latest.get(f"{side}_trigger", 0.0))
                trig = max(0.0, min(1.0, trig))
                trig_norm = 0.0 if trig < 0.04 else (trig - 0.04) / 0.96
                active = fresh and bool(latest.get(f"{side}_tracked", False))
                if h.ready:
                    h.send(active, trig_norm)
                cmd_jaws.append(round((1.0 - trig_norm) * 1000.0, 1))
                with h.lock:
                    fb_deg = h.four_avg_deg
                ref_max = 60.0 if h.mode == "tripod" else max(args.max_deg, 1.0)
                state_jaws.append(round(max(0.0, min(1.0, 1.0 - fb_deg / ref_max)) * 1000.0, 1))

            stamp = node.get_clock().now().to_msg()
            if fresh:
                cm = JointState()
                cm.header.stamp = stamp
                cm.name = ["left_jaw", "right_jaw"]
                cm.position = cmd_jaws
                cmd_pub.publish(cm)
            sm = JointState()
            sm.header.stamp = stamp
            sm.name = ["left_jaw", "right_jaw"]
            sm.position = state_jaws
            state_pub.publish(sm)

            if now - last_log >= 2.0:
                last_log = now
                print(
                    f"[dual-hand] fresh={fresh} "
                    f"L({hands['left'].mode}, ready={hands['left'].ready}, trig={latest['left_trigger']:.2f}, deg={hands['left'].fingers_deg}) "
                    f"R({hands['right'].mode}, ready={hands['right'].ready}, trig={latest['right_trigger']:.2f}, deg={hands['right'].fingers_deg})",
                    flush=True,
                )
            rclpy.spin_once(node, timeout_sec=0.0)
            time.sleep(0.02)
    finally:
        for h in hands.values():
            h.stop()
        sock.close()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
