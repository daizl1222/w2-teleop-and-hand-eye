#!/usr/bin/env python3
"""W2 PICO Teleop Visualization & Full-Rate HDF5 Capture Studio.

Passive ROS 2 observer + full-rate HDF5 recorder strictly matching the
`w2_dual_hdf5_v1` schema from `/home/user/下载/w2-dual-capture_20261215`:
  - Never touches UDP 17051 or publishes robot arm motion commands.
  - Subscribes to /tl_driver/current_joint_states (state) and
    /w2_pico/dual_joint_targets (+ /tl_driver/joint_trajectory) (cmd).
  - Reads /dev/shm/w2_rgb_{head,left,right}.npy full-rate camera rings.
  - Encodes exact `w2_dual_hdf5_v1` HDF5 episodes and streams them over
    Gigabit LAN to `.18` (`/home/user/datasets/<session>/`).
  - Supports 0.1s hot-calibration via /w2_pico/set_yaw without restarting teleop.
"""
import argparse
import base64
from collections import deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import socket
import sys
import tempfile
import threading
import time
import urllib.request
from urllib.parse import urlparse

import cv2
import h5py
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

BASE_DIR = Path(__file__).resolve().parent
KINEMATICS_DIR = BASE_DIR / "kinematics"
for _p in (str(BASE_DIR), str(KINEMATICS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from rgb_ring import RgbRing  # noqa: E402
from urdf_kinematics import forward_ee_site_pose_and_geometric_jacobian  # noqa: E402

LEFT_JOINTS = [f"left_tl_robot_joint{i}" for i in range(1, 8)]
RIGHT_JOINTS = [f"right_tl_robot_joint{i}" for i in range(1, 8)]
JOINTS14 = LEFT_JOINTS + RIGHT_JOINTS
GRIP_JOINTS = ["left_jaw", "right_jaw"]

IMAGE_SHAPE = (480, 640, 3)
CAM_H5_MAP = [
    ("head", "global_camera"),
    ("left", "left_wrist_camera"),
    ("right", "right_wrist_camera"),
]

# Exact R_EGO_FROM_BASE from w2-dual-capture/dual_jog_and_record.py
R_EGO_FROM_BASE = {
    "left": np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64),
    "right": np.array([[0.0, 0.0, -1.0], [-1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64),
}


def ordered(names, values, expected):
    if len(names) != len(values):
        raise ValueError("mismatched joint name/value lengths")
    mapping = dict(zip(names, values))
    return np.asarray([float(mapping[n]) for n in expected], dtype=np.float64)


def pack_dual_vector(joints14, grip2):
    out = np.zeros(16, dtype=np.float32)
    out[0:7] = joints14[0:7]
    out[7] = grip2[0]
    out[8:15] = joints14[7:14]
    out[15] = grip2[1]
    return out


def compute_eef_pose_14(joints14, grip2):
    """[left_xyzrpy(6), left_grip(1), right_xyzrpy(6), right_grip(1)] in robot_ego frame."""
    out = np.zeros(14, dtype=np.float32)
    for arm_idx, arm in enumerate(("left", "right")):
        q7 = np.asarray(joints14[arm_idx * 7 : (arm_idx + 1) * 7], dtype=np.float64)
        pose, _ = forward_ee_site_pose_and_geometric_jacobian(q7, arm=arm)
        R_eb = R_EGO_FROM_BASE[arm]
        pos_ego = R_eb @ pose[:3, 3]
        rot_ego = R_eb @ pose[:3, :3]
        rpy = Rotation.from_matrix(rot_ego).as_euler("xyz", degrees=False)
        base_i = arm_idx * 7
        out[base_i : base_i + 3] = pos_ego.astype(np.float32)
        out[base_i + 3 : base_i + 6] = rpy.astype(np.float32)
        out[base_i + 6] = np.float32(grip2[arm_idx])
    return out


def encode_jpegs_to_mp4_base64(jpeg_frames, timestamps, fallback_fps=30.0):
    n = len(jpeg_frames)
    if n == 0:
        return "", 0.0
    if n >= 2 and timestamps[-1] > timestamps[0]:
        actual_fps = float(np.clip((n - 1) / (timestamps[-1] - timestamps[0]), 1.0, 120.0))
    else:
        actual_fps = float(fallback_fps)

    first = cv2.imdecode(np.frombuffer(jpeg_frames[0], dtype=np.uint8), cv2.IMREAD_COLOR)
    h, w = first.shape[:2]
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as tf:
        tmp_path = tf.name
    try:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(tmp_path, fourcc, actual_fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError(f"Failed to open cv2.VideoWriter mp4v ({w}x{h} @ {actual_fps:.2f}fps)")
        try:
            writer.write(first)
            for buf in jpeg_frames[1:]:
                img = cv2.imdecode(np.frombuffer(buf, dtype=np.uint8), cv2.IMREAD_COLOR)
                if img is not None:
                    writer.write(img)
        finally:
            writer.release()
        mp4_bytes = Path(tmp_path).read_bytes()
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
    return base64.b64encode(mp4_bytes).decode("ascii"), round(actual_fps, 3)


def pack_motion_records(records):
    if not records:
        return (
            np.zeros((0, 16), dtype=np.float32),
            np.zeros((0, 14), dtype=np.float32),
            np.zeros((0,), dtype=np.float64),
        )
    n = len(records)
    joints16 = np.zeros((n, 16), dtype=np.float32)
    eef14 = np.zeros((n, 14), dtype=np.float32)
    ts = np.zeros((n,), dtype=np.float64)
    for i, (t, j14, g2) in enumerate(records):
        ts[i] = t
        joints16[i] = pack_dual_vector(j14, g2)
        eef14[i] = compute_eef_pose_14(j14, g2)
    return joints16, eef14, ts


def write_episode_hdf5(out_path, cam_buffers, state_records, cmd_records, language_instruction, instruction_npy_path):
    """Strictly writes `w2_dual_hdf5_v1` matching w2-dual-capture/capture_hdf5.py."""
    str_dtype = h5py.string_dtype(encoding="utf-8")
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    state_j16, state_eef14, state_ts = pack_motion_records(state_records)
    cmd_j16, cmd_eef14, cmd_ts = pack_motion_records(cmd_records)

    cam_stats = {}
    with h5py.File(out_path, "w") as hf:
        hf.attrs["format"] = "w2_dual_hdf5_v1"
        hf.attrs["gripper_scale"] = "0.0 (closed) .. 1.0 (open)"
        hf.attrs["eef_frame"] = "robot_ego (x=forward, y=left, z=up; rpy=xyz_rad)"

        cam_grp = hf.create_group("cameraColor")
        for cam_role, h5_name in CAM_H5_MAP:
            jpegs, ts_list = cam_buffers[cam_role]
            b64_str, actual_fps = encode_jpegs_to_mp4_base64(jpegs, ts_list)
            ds_vid = cam_grp.create_dataset(h5_name, data=b64_str, dtype=str_dtype)
            ds_vid.attrs["fps"] = actual_fps
            ds_vid.attrs["num_frames"] = len(jpegs)
            ds_vid.attrs["codec"] = "mp4v+base64"
            cam_grp.create_dataset(
                f"{h5_name}_timestamps",
                data=np.asarray(ts_list, dtype=np.float64),
                dtype=np.float64,
            )
            cam_stats[h5_name] = {"frames": len(jpegs), "fps": actual_fps}

        mot_grp = hf.create_group("motion")
        st_grp = mot_grp.create_group("state")
        st_grp.create_dataset("joint", data=state_j16, dtype=np.float32)
        st_grp.create_dataset("eef_pose", data=state_eef14, dtype=np.float32)
        st_grp.create_dataset("timestamps", data=state_ts, dtype=np.float64)

        cm_grp = mot_grp.create_group("cmd")
        cm_grp.create_dataset("joint", data=cmd_j16, dtype=np.float32)
        cm_grp.create_dataset("eef_pose", data=cmd_eef14, dtype=np.float32)
        cm_grp.create_dataset("timestamps", data=cmd_ts, dtype=np.float64)

        hf.create_dataset("joint", data=state_j16, dtype=np.float32)
        hf.create_dataset("eef_pose", data=state_eef14, dtype=np.float32)
        hf.create_dataset("timestamps", data=state_ts, dtype=np.float64)

        hf.create_dataset("language_instruction", data=str(language_instruction), dtype=str_dtype)
        inst_val = str(language_instruction)
        try:
            arr = np.load(instruction_npy_path, allow_pickle=True)
            if arr.size > 0:
                inst_val = str(arr.flat[0])
        except Exception:
            pass
        hf.create_dataset("instruction", data=inst_val, dtype=str_dtype)
        hf.create_dataset("cmd_vel", data=np.array([0, 0], dtype=np.int64), dtype=np.int64)
        hf.create_dataset("start_index", data=np.int64(0), dtype=np.int64)
        hf.create_dataset("keyframes", data=np.int64(0), dtype=np.int64)

    dur = float(state_ts[-1] - state_ts[0]) if len(state_ts) >= 2 else 0.0
    return {
        "cameras": cam_stats,
        "state_samples": len(state_records),
        "cmd_samples": len(cmd_records),
        "duration_s": round(dur, 2),
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
    }


def upload_to_remote(local_path, session_name, remote_base, remove_after=False):
    if not remote_base:
        return None
    p = Path(local_path)
    data = p.read_bytes()
    url = f"{remote_base.rstrip('/')}/datasets/{session_name}/{p.name}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    req = urllib.request.Request(
        url, data=data, method="PUT", headers={"Content-Type": "application/octet-stream"}
    )
    with opener.open(req, timeout=30.0) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    if not res.get("ok") or int(res.get("bytes", -1)) != len(data):
        raise RuntimeError(f"Remote upload mismatch: {res}")
    if remove_after:
        try:
            p.unlink()
        except OSError:
            pass
    return res.get("path")


class TeleopCaptureStudio:
    def __init__(self, datasets_dir="/home/user/datasets", remote_upload="http://192.168.2.100:8093"):
        self.datasets_dir = Path(datasets_dir)
        self.datasets_dir.mkdir(parents=True, exist_ok=True)
        self.remote_upload = remote_upload

        self.lock = threading.Lock()
        self.logs = deque(maxlen=100)
        self.rec_state = "READY"  # READY | RECORDING | SAVING
        self.rec_start_t = 0.0
        self.task_desc = "PICO 双臂遥操采集任务"
        self.session_dir = None
        self.episode_index = 0
        self.saved_episodes = []
        self.last_error = None

        self.latest_state_j14 = None
        self.latest_state_t = 0.0
        self.latest_state_g2 = np.array([1.0, 1.0], dtype=np.float32)
        self.latest_cmd_j14 = None
        self.latest_cmd_t = 0.0
        self.latest_cmd_g2 = np.array([1.0, 1.0], dtype=np.float32)
        self.current_yaw_deg = -178.0
        calib_p = BASE_DIR / "pico_calibration.json"
        if calib_p.exists():
            try:
                self.current_yaw_deg = round(float(json.loads(calib_p.read_text()).get("yaw_deg", -178.0)), 2)
            except Exception:
                pass
        self.init_pose_file = BASE_DIR / "init_pose.json"
        if self.init_pose_file.exists():
            try:
                self.init_pose = json.loads(self.init_pose_file.read_text())
            except Exception:
                self.init_pose = None
        else:
            self.init_pose = None
        if not self.init_pose:
            self.init_pose = {
                "left_deg": [-88.6, 60.7, -85.7, -1.9, -114.8, -95.0, -150.6],
                "right_deg": [88.6, 60.7, 85.7, -1.9, 49.5, -95.0, 150.6],
            }
            self.init_pose_file.write_text(json.dumps(self.init_pose, indent=2))

        self.cam_buffers = {role: ([], []) for role, _ in CAM_H5_MAP}
        self.state_records = []
        self.cmd_records = []

        self.cam_lock = threading.Lock()
        self.cameras = {}
        self.last_cam_ns = {}
        self.cam_preview_jpg = {}
        self.cam_preview_t = {}
        self.cam_fps = {"head": 0.0, "left": 0.0, "right": 0.0}
        self._cam_frame_times = {role: deque(maxlen=40) for role, _ in CAM_H5_MAP}

        self._new_session(self.task_desc)
        self._init_ros()

    def log(self, msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        with self.lock:
            self.logs.append(line)
        print(line, flush=True)

    def _new_session(self, task_desc, session_name=None):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        name = (session_name or f"w2_dual_pico_{stamp}").strip().replace("/", "_")
        sdir = self.datasets_dir / name
        sdir.mkdir(parents=True, exist_ok=True)
        inst_npy = sdir / "instructions.npy"
        np.save(inst_npy, np.array([task_desc], dtype=object))
        meta = {
            "repo_id": "local/tlibot_dual_pico",
            "format": "w2_dual_hdf5_v1",
            "task": task_desc,
            "root": f"192.168.111.18:/home/user/datasets/{name}" if self.remote_upload else str(sdir),
            "left_joints": LEFT_JOINTS,
            "right_joints": RIGHT_JOINTS,
            "left_gripper_joint": "left_jaw",
            "right_gripper_joint": "right_jaw",
            "state_topic": "/tl_driver/current_joint_states",
            "action_topic": "/w2_pico/dual_joint_targets",
            "image_shape": list(IMAGE_SHAPE),
            "cameras": {"image": "head", "left_wrist_image": "left", "right_wrist_image": "right"},
        }
        cfg_path = sdir / "capture_config.json"
        cfg_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2))
        if self.remote_upload:
            for mf in (inst_npy, cfg_path):
                try:
                    upload_to_remote(mf, name, self.remote_upload, remove_after=False)
                except Exception as exc:
                    self.log(f"WARN 元数据上传 .18 失败（将保留本地）: {exc}")
        with self.lock:
            self.session_dir = sdir
            self.task_desc = task_desc
            self.episode_index = 0
            self.saved_episodes = []
        self.log(f"新建采集会话: {name} -> 192.168.111.18:/home/user/datasets/{name}")

    def _init_ros(self):
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import JointState
        from std_msgs.msg import String
        from trajectory_msgs.msg import JointTrajectory

        self._String = String
        rclpy.init()
        self.node = Node("w2_teleop_capture_studio")

        def on_joints(msg):
            try:
                j14 = ordered(msg.name, msg.position, JOINTS14)
                now = time.time()
                with self.lock:
                    self.latest_state_j14 = j14
                    self.latest_state_t = now
                    if self.latest_cmd_j14 is None:
                        self.latest_cmd_j14 = j14.copy()
                    if self.rec_state == "RECORDING":
                        self.state_records.append((now, j14.copy(), self.latest_state_g2.copy()))
            except Exception:
                pass

        def on_pico_target(msg):
            try:
                now = time.time()
                with self.lock:
                    if self.latest_cmd_j14 is None:
                        if self.latest_state_j14 is None:
                            return
                        self.latest_cmd_j14 = self.latest_state_j14.copy()
                    mapping = dict(zip(msg.name, msg.position))
                    changed = False
                    for idx, jname in enumerate(JOINTS14):
                        if jname in mapping:
                            self.latest_cmd_j14[idx] = float(mapping[jname])
                            changed = True
                    if changed:
                        self.latest_cmd_t = now
                        if self.rec_state == "RECORDING":
                            self.cmd_records.append((now, self.latest_cmd_j14.copy(), self.latest_cmd_g2.copy()))
            except Exception:
                pass

        def on_traj(msg):
            if not msg.points:
                return
            try:
                j14 = ordered(msg.joint_names, msg.points[0].positions, JOINTS14)
                now = time.time()
                with self.lock:
                    self.latest_cmd_j14 = j14
                    self.latest_cmd_t = now
                    if self.rec_state == "RECORDING":
                        self.cmd_records.append((now, j14.copy(), self.latest_cmd_g2.copy()))
            except Exception:
                pass

        def on_grip_state(msg):
            try:
                vals = ordered(msg.name, msg.position, GRIP_JOINTS)
                with self.lock:
                    self.latest_state_g2 = np.clip(vals / 1000.0, 0.0, 1.0).astype(np.float32)
            except Exception:
                pass

        def on_grip_cmd(msg):
            try:
                mapping = dict(zip(msg.name, msg.position))
                with self.lock:
                    changed = False
                    for idx, gname in enumerate(GRIP_JOINTS):
                        if gname in mapping:
                            self.latest_cmd_g2[idx] = np.float32(np.clip(float(mapping[gname]) / 1000.0, 0.0, 1.0))
                            changed = True
                    if changed and self.rec_state == "RECORDING" and self.latest_cmd_j14 is not None:
                        self.cmd_records.append((time.time(), self.latest_cmd_j14.copy(), self.latest_cmd_g2.copy()))
            except Exception:
                pass

        self.node.create_subscription(JointState, "/tl_driver/current_joint_states", on_joints, qos_profile_sensor_data)
        self.node.create_subscription(JointState, "/w2_pico/dual_joint_targets", on_pico_target, qos_profile_sensor_data)
        self.node.create_subscription(JointTrajectory, "/tl_driver/joint_trajectory", on_traj, qos_profile_sensor_data)
        self.node.create_subscription(JointState, "/fd_robot/manipulator/current_joint_states", on_grip_state, qos_profile_sensor_data)
        self.node.create_subscription(JointState, "/fd_robot/manipulator/joint_state_cmd", on_grip_cmd, qos_profile_sensor_data)
        self.yaw_pub = self.node.create_publisher(String, "/w2_pico/set_yaw", 10)
        self.home_pub = self.node.create_publisher(String, "/w2_pico/go_home", 10)

        def spin_loop():
            while rclpy.ok():
                rclpy.spin_once(self.node, timeout_sec=0.015)

        threading.Thread(target=spin_loop, daemon=True).start()
        threading.Thread(target=self._camera_loop, daemon=True).start()
        self.log("W2 遥操可视化数采服务已启动（只读订阅模式，不干扰遥操控制）")

    def _camera_loop(self):
        while True:
            now = time.time()
            for role, _ in CAM_H5_MAP:
                if role not in self.cameras:
                    try:
                        ring = RgbRing(role, IMAGE_SHAPE)
                        init_u = ring.since(0)
                        self.last_cam_ns[role] = init_u[-1][0] if init_u else 0
                        self.cameras[role] = ring
                    except FileNotFoundError:
                        self.cam_fps[role] = 0.0
                        continue
                    except Exception:
                        continue
                try:
                    updates = self.cameras[role].since(self.last_cam_ns.get(role, 0))
                except FileNotFoundError:
                    try:
                        self.cameras.pop(role).close()
                    except Exception:
                        pass
                    self.cam_fps[role] = 0.0
                    continue
                if not updates:
                    if now - self.cam_preview_t.get(role, 0.0) > 2.0:
                        self.cam_fps[role] = 0.0
                    continue
                recording = self.rec_state == "RECORDING"
                ftimes = self._cam_frame_times[role]
                for ns, rgb in updates:
                    self.last_cam_ns[role] = ns
                    ftimes.append(ns * 1e-9)
                    if recording:
                        bgr = rgb[:, :, ::-1]
                        ok, enc = cv2.imencode(".jpg", bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                        if ok:
                            with self.lock:
                                if self.rec_state == "RECORDING":
                                    self.cam_buffers[role][0].append(enc.tobytes())
                                    self.cam_buffers[role][1].append(ns * 1e-9)
                if len(ftimes) >= 2 and ftimes[-1] > ftimes[0]:
                    self.cam_fps[role] = round((len(ftimes) - 1) / (ftimes[-1] - ftimes[0]), 1)
                if now - self.cam_preview_t.get(role, 0.0) >= 0.06:
                    last_rgb = updates[-1][1]
                    buf = io.BytesIO()
                    Image.fromarray(last_rgb).save(buf, format="JPEG", quality=75)
                    with self.cam_lock:
                        self.cam_preview_jpg[role] = buf.getvalue()
                        self.cam_preview_t[role] = now
            time.sleep(0.012)

    def get_snapshot(self, role):
        with self.cam_lock:
            if time.time() - self.cam_preview_t.get(role, 0.0) > 3.0:
                return None
            return self.cam_preview_jpg.get(role)

    def start_recording(self, task_desc=None):
        with self.lock:
            if self.rec_state != "READY":
                raise RuntimeError(f"当前状态为 {self.rec_state}，无法开始录制")
            if task_desc is not None and task_desc.strip() and task_desc.strip() != self.task_desc:
                self.task_desc = task_desc.strip()
                np.save(self.session_dir / "instructions.npy", np.array([self.task_desc], dtype=object))
            self.cam_buffers = {role: ([], []) for role, _ in CAM_H5_MAP}
            self.state_records = []
            self.cmd_records = []
            self.rec_start_t = time.time()
            self.rec_state = "RECORDING"
            self.last_error = None
            ep = self.episode_index
        self.log(f"开始录制 episode_{ep:06d}.hdf5 | 任务: {self.task_desc}")

    def discard_recording(self):
        with self.lock:
            if self.rec_state != "RECORDING":
                raise RuntimeError("当前未在录制")
            self.cam_buffers = {role: ([], []) for role, _ in CAM_H5_MAP}
            self.state_records = []
            self.cmd_records = []
            self.rec_state = "READY"
        self.log("已作废当前录制片段，随时可重新开始")

    def save_recording(self):
        with self.lock:
            if self.rec_state != "RECORDING":
                raise RuntimeError("当前未在录制")
            cam_buf = self.cam_buffers
            st_rec = self.state_records
            cm_rec = self.cmd_records
            self.cam_buffers = {role: ([], []) for role, _ in CAM_H5_MAP}
            self.state_records = []
            self.cmd_records = []
            self.rec_state = "SAVING"
            ep_idx = self.episode_index
            sdir = self.session_dir
            tdesc = self.task_desc
        self.log(
            f"正在编码保存 episode_{ep_idx:06d}.hdf5 "
            f"(head={len(cam_buf['head'][0])}帧, state={len(st_rec)}, cmd={len(cm_rec)})..."
        )

        def worker():
            out_file = sdir / f"episode_{ep_idx:06d}.hdf5"
            try:
                stats = write_episode_hdf5(
                    out_file, cam_buf, st_rec, cm_rec, tdesc, str(sdir / "instructions.npy")
                )
                entry = {
                    "episode_index": ep_idx,
                    "file": out_file.name,
                    "success": True,
                    "saved_at": time.strftime("%H:%M:%S"),
                    **stats,
                }
                res_jsonl = sdir / "capture_results.jsonl"
                with res_jsonl.open("a") as f:
                    f.write(json.dumps(entry, ensure_ascii=False) + "\n")
                if self.remote_upload:
                    try:
                        rpath = upload_to_remote(out_file, sdir.name, self.remote_upload, remove_after=True)
                        upload_to_remote(res_jsonl, sdir.name, self.remote_upload, remove_after=False)
                        upload_to_remote(sdir / "instructions.npy", sdir.name, self.remote_upload, remove_after=False)
                        entry["remote_path"] = f"192.168.111.18:{rpath}"
                    except Exception as uerr:
                        entry["remote_error"] = str(uerr)
                        self.log(f"WARN 上传 .18 失败，已保留在脑端 {out_file}: {uerr}")
                with self.lock:
                    self.episode_index += 1
                    self.saved_episodes.insert(0, entry)
                    self.rec_state = "READY"
                loc = entry.get("remote_path", str(out_file))
                self.log(f"保存成功 -> {loc} ({stats['size_mb']} MB, {stats['duration_s']}s)")
            except Exception as exc:
                with self.lock:
                    self.last_error = str(exc)
                    self.rec_state = "READY"
                self.log(f"ERROR 保存 HDF5 失败: {exc}")

        threading.Thread(target=worker, daemon=True).start()

    def _send_pico_ctrl(self, payload):
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.sendto(json.dumps(payload).encode("utf-8"), ("127.0.0.1", 17052))
        finally:
            s.close()

    def set_yaw(self, mode_or_val):
        if mode_or_val == "auto":
            self._send_pico_ctrl({"cmd": "set_yaw", "value": "auto"})
            time.sleep(0.25)
            try:
                lines = Path("/tmp/w2_pico_live.log").read_text(errors="ignore").splitlines()
                for line in reversed(lines[-20:]):
                    if "[yaw-calib]" in line and "->" in line:
                        val = float(line.split("->")[1].strip().split()[0])
                        self.current_yaw_deg = round(val, 2)
                        break
            except Exception:
                pass
            self.log(f"瞬时自动标定完成: yaw={self.current_yaw_deg}°")
            return self.current_yaw_deg
        val = float(mode_or_val)
        while val > 180.0:
            val -= 360.0
        while val <= -180.0:
            val += 360.0
        val = round(val, 2)
        self._send_pico_ctrl({"cmd": "set_yaw", "value": str(val)})
        self.current_yaw_deg = val
        self.log(f"航向角热切换为: {val}°")
        return val

    def go_home(self):
        with self.lock:
            if self.rec_state == "RECORDING":
                raise RuntimeError("正在录制中，请先保存或作废后再回初始位置")
            pose = dict(self.init_pose)
        self._send_pico_ctrl({"cmd": "go_home", "left_deg": pose["left_deg"], "right_deg": pose["right_deg"]})
        self.log("已下发平滑回到初始位置指令（速度 25°/s，按握把或点停止归位可随时中断）")

    def stop_home(self):
        self._send_pico_ctrl({"cmd": "stop_home"})
        self.log("已发送停止归位指令")

    def save_current_as_home(self):
        with self.lock:
            j = self.latest_state_j14
            if j is None:
                raise RuntimeError("尚未收到双臂关节反馈，无法保存初始位置")
            left_deg = np.round(np.rad2deg(j[:7]), 1).tolist()
            right_deg = np.round(np.rad2deg(j[7:14]), 1).tolist()
            self.init_pose = {"left_deg": left_deg, "right_deg": right_deg}
            self.init_pose_file.write_text(json.dumps(self.init_pose, indent=2))
        self.log(f"已更新初始位置: L={left_deg}, R={right_deg}")
        return self.init_pose

    def get_status(self):
        now = time.time()
        with self.lock:
            j = self.latest_state_j14
            arms_online = j is not None and (now - self.latest_state_t) < 1.5
            teleop_active = (now - self.latest_cmd_t) < 0.5
            dur = round(now - self.rec_start_t, 1) if self.rec_state == "RECORDING" else 0.0
            return {
                "arms_online": arms_online,
                "teleop_active": teleop_active,
                "rec_state": self.rec_state,
                "rec_duration_s": dur,
                "rec_frames_head": len(self.cam_buffers["head"][0]),
                "rec_frames_left": len(self.cam_buffers["left"][0]),
                "rec_frames_right": len(self.cam_buffers["right"][0]),
                "rec_state_samples": len(self.state_records),
                "rec_cmd_samples": len(self.cmd_records),
                "task_desc": self.task_desc,
                "session_name": self.session_dir.name if self.session_dir else "",
                "output_root": f"192.168.111.18:/home/user/datasets/{self.session_dir.name}" if self.session_dir else "",
                "episode_count": self.episode_index,
                "episodes": list(self.saved_episodes[:30]),
                "yaw_deg": self.current_yaw_deg,
                "init_pose": self.init_pose,
                "left_deg": np.round(np.rad2deg(j[:7]), 1).tolist() if j is not None else [],
                "right_deg": np.round(np.rad2deg(j[7:14]), 1).tolist() if j is not None else [],
                "cam_fps": dict(self.cam_fps),
                "last_error": self.last_error,
                "logs": list(self.logs)[-40:],
            }


def run_server(port=8088):
    studio = TeleopCaptureStudio()
    ui_bytes = (BASE_DIR / "index.html").read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def _json(self, code, data):
            raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            path = urlparse(self.path).path
            if path in ("/", "/index.html"):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(ui_bytes)))
                self.end_headers()
                self.wfile.write(ui_bytes)
                return
            if path == "/api/status":
                self._json(200, studio.get_status())
                return
            if path.startswith("/api/snapshot/"):
                role = path.split("/")[-1]
                jpg = studio.get_snapshot(role)
                if jpg is None:
                    self.send_response(503)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(jpg)
                return
            self._json(404, {"ok": False, "error": "not found"})

        def do_POST(self):
            path = urlparse(self.path).path
            length = int(self.headers.get("Content-Length", "0") or 0)
            body = json.loads(self.rfile.read(length).decode("utf-8")) if length > 0 else {}
            try:
                if path == "/api/record/start":
                    studio.start_recording(body.get("task_desc"))
                    self._json(200, {"ok": True})
                elif path == "/api/record/save":
                    studio.save_recording()
                    self._json(200, {"ok": True})
                elif path == "/api/record/discard":
                    studio.discard_recording()
                    self._json(200, {"ok": True})
                elif path == "/api/session/new":
                    studio._new_session(body.get("task_desc") or studio.task_desc, body.get("session_name"))
                    self._json(200, {"ok": True})
                elif path == "/api/yaw":
                    yaw = studio.set_yaw(body.get("value", "auto"))
                    self._json(200, {"ok": True, "yaw_deg": yaw})
                elif path == "/api/robot/go_home":
                    studio.go_home()
                    self._json(200, {"ok": True})
                elif path == "/api/robot/stop_home":
                    studio.stop_home()
                    self._json(200, {"ok": True})
                elif path == "/api/robot/save_home":
                    pose = studio.save_current_as_home()
                    self._json(200, {"ok": True, "init_pose": pose})
                else:
                    self._json(404, {"ok": False, "error": "unknown endpoint"})
            except Exception as exc:
                self._json(400, {"ok": False, "error": str(exc)})

        def log_message(self, fmt, *args):
            pass

    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"[teleop-capture] Listening on http://0.0.0.0:{port}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=8088)
    args = parser.parse_args()
    run_server(args.port)
