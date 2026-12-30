#!/usr/bin/env python3
"""W2 Right-Arm Eye-to-Hand Calibration & Precision 6D Stamping Studio.

Runs on W2 Brain (192.168.2.201:8090):
  1. Eye-to-Hand Calibration tailored to AprilTag 36h11 (20~30 poses,
     5-frame SE(3) averaging, cv2.calibrateHandEye 5-method auto-select,
     per-sample residual diagnostics for outlier removal).
  2. Stamp 6D TCP Calibration:
     - 4-Point Pivot calibration (pure kinematics least-squares, camera-free)
       for stamp bottom center offset `tcp_in_ee` with mm-level residual check.
     - Flat-table & text-aligned reference orientation recording (`R_stamp_ref`, `n_ref`).
  3. Online RGB-D 3D Vision:
     - Auto-detect red stamp zone / paper marks / AprilTag OR manual click.
     - Local point-cloud RANSAC 3D plane fitting + SVD refit + pixel ray-plane
       intersection to eliminate single-pixel depth noise.
     - Paper normal vector `n_base` + document planar rotation angle `doc_yaw`.
  4. 4-Stage Cartesian Linear Trajectory Planning:
     - Stage 1: Hover 5~8 cm above target along `n_base`, aligned to normal + yaw.
     - Stage 2: Pre-verified 2 mm-step Cartesian linear descent along `-n_base` at 2~4 cm/s.
     - Stage 3: Compliant stationary dwell (0.5~1.0 s) with tunable depth offset.
     - Stage 4: Strict normal-direction Cartesian linear lift back to hover height.
"""
import argparse
import fcntl
import json
import math
from pathlib import Path
import signal
import socket
import sys
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse

import cv2
import numpy as np
import pyrealsense2 as rs
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState

BASE_DIR = Path(__file__).resolve().parent
CAPTURE_DIR = Path("/home/user/Downloads/w2-teleop-capture")
KIN_DIR = CAPTURE_DIR / "kinematics"
for p in (str(BASE_DIR), str(CAPTURE_DIR), str(KIN_DIR)):
    if p not in sys.path:
        sys.path.insert(0, p)

from frames import BASE_TO_RIGHT_LINK0, RIGHT_LINK0_IN_BASE  # noqa: E402
from rgb_ring import RgbRing  # noqa: E402
from so3 import rot_error, rotation  # noqa: E402
from urdf_kinematics import (  # noqa: E402
    SOFT_LIMITS_LOWER_RAD,
    SOFT_LIMITS_UPPER_RAD,
    forward_ee_site_pose_and_geometric_jacobian,
)

CALIB_PATH = BASE_DIR / "hand_eye_right.json"
SAMPLES_PATH = BASE_DIR / "calib_samples_right.json"
TCP_SAMPLES_PATH = BASE_DIR / "tcp_pivot_samples.json"
UP_IN_RIGHT_LINK0 = BASE_TO_RIGHT_LINK0 @ np.array([0.0, 0.0, 1.0])
UP_IN_RIGHT_LINK0 = UP_IN_RIGHT_LINK0 / np.linalg.norm(UP_IN_RIGHT_LINK0)
JOINT_LIMITS_DEG = np.array([178.0, 133.0, 178.0, 133.0, 178.0, 133.0, 178.0])

HAND_EYE_METHODS = {
    "PARK": cv2.CALIB_HAND_EYE_PARK,
    "TSAI": cv2.CALIB_HAND_EYE_TSAI,
    "DANIILIDIS": cv2.CALIB_HAND_EYE_DANIILIDIS,
    "HORAUD": cv2.CALIB_HAND_EYE_HORAUD,
    "ANDREFF": cv2.CALIB_HAND_EYE_ANDREFF,
}


def make_T(R, t):
    T = np.eye(4, dtype=float)
    T[:3, :3] = np.asarray(R, dtype=float).reshape(3, 3)
    T[:3, 3] = np.asarray(t, dtype=float).reshape(3)
    return T


def inv_T(T):
    R = T[:3, :3]
    t = T[:3, 3]
    Ti = np.eye(4, dtype=float)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -(R.T @ t)
    return Ti


def rot_angle_deg(R):
    tr = float(np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0))
    return math.degrees(math.acos(tr))


def rotation_between_vectors(v_from, v_to):
    """Minimal-angle 3x3 rotation matrix mapping unit vector v_from -> v_to."""
    a = np.asarray(v_from, dtype=float)
    b = np.asarray(v_to, dtype=float)
    a = a / max(1e-12, float(np.linalg.norm(a)))
    b = b / max(1e-12, float(np.linalg.norm(b)))
    c = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if c > 1.0 - 1e-9:
        return np.eye(3, dtype=float)
    axis = np.cross(a, b)
    s = float(np.linalg.norm(axis))
    if s < 1e-9:
        return np.eye(3, dtype=float)
    axis = axis / s
    angle = math.acos(c)
    return rotation(axis * angle)


def average_se3(transforms):
    if len(transforms) == 1:
        return transforms[0].copy()
    t_mean = np.mean([T[:3, 3] for T in transforms], axis=0)
    R_sum = np.sum([T[:3, :3] for T in transforms], axis=0)
    U, _, Vt = np.linalg.svd(R_sum)
    R_mean = U @ Vt
    if np.linalg.det(R_mean) < 0:
        U[:, -1] *= -1.0
        R_mean = U @ Vt
    return make_T(R_mean, t_mean)


def solve_right_ik(q_init, target_ee_pos, target_ee_rot, normal_base=None, max_iters=250, pos_tol=1.2e-3, rot_tol=0.015):
    """Active-set weighted 6D IK with soft yaw around paper normal so J1/J7 limits never block pressing."""
    q = np.asarray(q_init, dtype=float).copy()
    lo = np.maximum(SOFT_LIMITS_LOWER_RAD, np.deg2rad(-JOINT_LIMITS_DEG))
    hi = np.minimum(SOFT_LIMITS_UPPER_RAD, np.deg2rad(JOINT_LIMITS_DEG))
    target_ee_pos = np.asarray(target_ee_pos, dtype=float).reshape(3)
    target_ee_rot = np.asarray(target_ee_rot, dtype=float).reshape(3, 3)

    # Build 3x3 orientation weight matrix: strict on tilt (perp to normal), soft on yaw (along normal)
    if normal_base is not None:
        n = np.asarray(normal_base, dtype=float).reshape(3)
        n = n / max(1e-9, float(np.linalg.norm(n)))
        P_yaw = np.outer(n, n)
        P_tilt = np.eye(3) - P_yaw
        W_rot = 0.50 * P_tilt + 0.06 * P_yaw
    else:
        W_rot = 0.40 * np.eye(3)
    W = np.zeros((6, 6), dtype=float)
    W[:3, :3] = np.eye(3)
    W[3:, 3:] = W_rot

    best_q = q.copy()
    best_cost = float("inf")
    for _ in range(max_iters):
        T, J = forward_ee_site_pose_and_geometric_jacobian(q, arm="right")
        ep = target_ee_pos - T[:3, 3]
        er = rot_error(target_ee_rot, T[:3, :3])
        if normal_base is not None:
            er_tilt = er - np.dot(er, n) * n
            tilt_err = float(np.linalg.norm(er_tilt))
        else:
            tilt_err = float(np.linalg.norm(er))
        p_err = float(np.linalg.norm(ep))
        cost = p_err + 0.15 * tilt_err
        if cost < best_cost:
            best_cost = cost
            best_q = q.copy()
        if p_err < pos_tol and tilt_err < rot_tol:
            return q, p_err, tilt_err, True
        err = np.concatenate([ep, W_rot @ er])
        Jw = W @ J
        reg = 1e-4 * np.eye(6)
        dq_raw = Jw.T @ np.linalg.solve(Jw @ Jw.T + reg, err)
        J_eff = Jw.copy()
        eps = 1e-4
        for j in range(7):
            if (q[j] <= lo[j] + eps and dq_raw[j] < 0.0) or (q[j] >= hi[j] - eps and dq_raw[j] > 0.0):
                J_eff[:, j] = 0.0
        JJt_eff = J_eff @ J_eff.T + reg
        dq = J_eff.T @ np.linalg.solve(JJt_eff, err)
        J_pinv = J_eff.T @ np.linalg.inv(JJt_eff)
        null_proj = np.eye(7) - J_pinv @ J_eff
        repel = np.zeros(7, dtype=float)
        margin = math.radians(15.0)
        for j in range(7):
            if q[j] - lo[j] < margin:
                repel[j] += 0.15 * (margin - (q[j] - lo[j])) / margin
            elif hi[j] - q[j] < margin:
                repel[j] -= 0.15 * (margin - (hi[j] - q[j])) / margin
        dq = dq + null_proj @ (0.02 * (q_init - q) + repel)
        step_norm = float(np.max(np.abs(dq)))
        if step_norm > 0.15:
            dq *= 0.15 / step_norm
        q = np.clip(q + dq, lo, hi)

    T, _ = forward_ee_site_pose_and_geometric_jacobian(best_q, arm="right")
    p_err = float(np.linalg.norm(target_ee_pos - T[:3, 3]))
    er = rot_error(target_ee_rot, T[:3, :3])
    tilt_err = float(np.linalg.norm(er - np.dot(er, n) * n)) if normal_base is not None else float(np.linalg.norm(er))
    ok = (p_err < 0.008) and (tilt_err < 0.05)
    return best_q, p_err, tilt_err, ok


def detect_apriltag_pose(gray, K, dist, marker_size_m, target_id=None):
    """Detect AprilTag 36h11 markers and compute 6D pose T_cam_target via IPPE_SQUARE."""
    aruco_dict = cv2.aruco.Dictionary_get(cv2.aruco.DICT_APRILTAG_36h11)
    params = cv2.aruco.DetectorParameters_create()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_APRILTAG
    corners, ids, _ = cv2.aruco.detectMarkers(gray, aruco_dict, parameters=params)
    if ids is None or len(ids) == 0:
        return None, []

    half = marker_size_m * 0.5
    obj_pts = np.array(
        [
            [-half, half, 0.0],
            [half, half, 0.0],
            [half, -half, 0.0],
            [-half, -half, 0.0],
        ],
        dtype=np.float32,
    )
    detections = []
    chosen = None
    for c, mid in zip(corners, ids.flatten().tolist()):
        img_pts = c.reshape(4, 2).astype(np.float32)
        ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            ok, rvec, tvec = cv2.solvePnP(obj_pts, img_pts, K, dist)
        if not ok:
            continue
        R, _ = cv2.Rodrigues(rvec)
        T_cam_target = make_T(R, tvec.reshape(3))
        center = img_pts.mean(axis=0)
        det = {
            "id": int(mid),
            "corners": img_pts,
            "center": [float(center[0]), float(center[1])],
            "rvec": rvec,
            "tvec": tvec,
            "T_cam_target": T_cam_target,
        }
        detections.append(det)
        if target_id is None or int(mid) == int(target_id):
            if chosen is None:
                chosen = det
    return chosen, detections


def ransac_plane_and_ray_intersect(depth_u16, depth_scale, K, u, v, radius_px=45, inlier_thresh_m=0.004):
    """Fit local 3D plane around (u, v) via RANSAC + SVD refit, then intersect pixel ray."""
    h, w = depth_u16.shape
    u_i = int(np.clip(round(u), 0, w - 1))
    v_i = int(np.clip(round(v), 0, h - 1))
    u0, u1 = max(0, u_i - radius_px), min(w, u_i + radius_px + 1)
    v0, v1 = max(0, v_i - radius_px), min(h, v_i + radius_px + 1)

    roi = depth_u16[v0:v1:2, u0:u1:2]
    us = np.arange(u0, u1, 2, dtype=float)
    vs = np.arange(v0, v1, 2, dtype=float)
    uu, vv = np.meshgrid(us, vs)
    z = roi.astype(float) * depth_scale
    valid = (z > 0.15) & (z < 2.2)
    if int(np.count_nonzero(valid)) < 30:
        raise RuntimeError(f"像素 ({u_i},{v_i}) 周边有效深度点云过少 (<30)，无法拟合桌面平面")

    zv = z[valid]
    # Reject gross depth outliers (e.g. robot arm/hand foreground) using median +/- 8cm
    z_med = float(np.median(zv))
    keep = valid & (np.abs(z - z_med) < 0.08)
    if int(np.count_nonzero(keep)) < 25:
        keep = valid
    zv = z[keep]
    xv = (uu[keep] - K[0, 2]) * zv / K[0, 0]
    yv = (vv[keep] - K[1, 2]) * zv / K[1, 1]
    pts = np.stack([xv, yv, zv], axis=1)  # (N, 3)

    # RANSAC plane fitting
    rng = np.random.default_rng(42)
    n_pts = pts.shape[0]
    best_inliers = None
    best_count = -1
    iters = min(150, max(50, n_pts // 2))
    for _ in range(iters):
        idx = rng.choice(n_pts, size=3, replace=False)
        p0, p1, p2 = pts[idx]
        n = np.cross(p1 - p0, p2 - p0)
        norm = float(np.linalg.norm(n))
        if norm < 1e-7:
            continue
        n = n / norm
        d = -float(np.dot(n, p0))
        dist_all = np.abs(pts @ n + d)
        inliers = dist_all < inlier_thresh_m
        cnt = int(np.count_nonzero(inliers))
        if cnt > best_count:
            best_count = cnt
            best_inliers = inliers

    if best_inliers is None or best_count < 15:
        raise RuntimeError("RANSAC 平面拟合失败，周边点云不够平整")

    # SVD least-squares refit on all inliers
    in_pts = pts[best_inliers]
    centroid = np.mean(in_pts, axis=0)
    _, _, Vt = np.linalg.svd(in_pts - centroid, full_matrices=False)
    n_cam = Vt[-1]
    n_cam = n_cam / float(np.linalg.norm(n_cam))
    # Orient normal toward the camera (pointing OUT of the table/paper, so n_cam[2] < 0)
    if n_cam[2] > 0:
        n_cam = -n_cam
    d_cam = -float(np.dot(n_cam, centroid))
    rmse_mm = float(np.sqrt(np.mean((in_pts @ n_cam + d_cam) ** 2)) * 1000.0)

    # Intersect exact camera ray of target pixel (u, v) with fitted plane
    ray = np.array([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], 1.0], dtype=float)
    denom = float(np.dot(n_cam, ray))
    if abs(denom) < 1e-6:
        raise RuntimeError("相机射线与拟合平面平行，无法求交")
    s = -d_cam / denom
    if s < 0.15 or s > 2.5:
        raise RuntimeError(f"射线求交深度异常 ({s:.2f}m)")
    p_cam = s * ray
    return p_cam, n_cam, {
        "inliers": best_count,
        "total_pts": int(n_pts),
        "plane_rmse_mm": round(rmse_mm, 2),
    }


def detect_paper_targets(bgr):
    """Detect white paper, estimate its planar rotation angle (doc_yaw_deg), and find red stamp zone / marks."""
    h, w = bgr.shape[:2]
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    white_mask = cv2.inRange(hsv, np.array([0, 0, 155]), np.array([180, 65, 255]))
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_CLOSE, kernel)
    white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel)

    cnts, _ = cv2.findContours(white_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return None, [], 0.0
    paper_cnt = max(cnts, key=cv2.contourArea)
    paper_area = cv2.contourArea(paper_cnt)
    if paper_area < 4000:
        return None, [], 0.0

    # Estimate document planar rotation angle in [-45, +45] deg from minAreaRect
    rect = cv2.minAreaRect(paper_cnt)
    rw, rh = rect[1]
    raw_ang = float(rect[2])
    if rw < rh:
        doc_yaw_deg = raw_ang
    else:
        doc_yaw_deg = raw_ang - 90.0
    while doc_yaw_deg > 45.0:
        doc_yaw_deg -= 90.0
    while doc_yaw_deg < -45.0:
        doc_yaw_deg += 90.0

    paper_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.drawContours(paper_mask, [paper_cnt], -1, 255, -1)
    paper_inner = cv2.erode(paper_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (10, 10)))

    candidates = []
    # Priority 1: Red stamp zone ("盖章区") inside white paper
    red1 = cv2.inRange(hsv, np.array([0, 40, 80]), np.array([15, 255, 255]))
    red2 = cv2.inRange(hsv, np.array([160, 40, 80]), np.array([180, 255, 255]))
    red_mask = cv2.bitwise_and(cv2.bitwise_or(red1, red2), paper_inner)
    red_dil = cv2.dilate(red_mask, cv2.getStructuringElement(cv2.MORPH_RECT, (21, 21)))
    rcnts, _ = cv2.findContours(red_dil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in sorted(rcnts, key=cv2.contourArea, reverse=True):
        area = cv2.contourArea(c)
        if area < 400 or area > paper_area * 0.6:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        candidates.append(
            {
                "u": int(round(x + bw * 0.5)),
                "v": int(round(y + bh * 0.5)),
                "bbox": [int(x), int(y), int(bw), int(bh)],
                "area": float(area),
                "doc_yaw_deg": round(doc_yaw_deg, 1),
                "label": f"red_stamp_zone({int(bw)}x{int(bh)})",
            }
        )

    # Priority 2: Dark boxes / marks inside white paper
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    adapt = cv2.adaptiveThreshold(
        blur, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 25, 10
    )
    marks = cv2.bitwise_and(adapt, paper_inner)
    marks = cv2.morphologyEx(marks, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5)))
    mcnts, _ = cv2.findContours(marks, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    dark_cands = []
    for c in mcnts:
        area = cv2.contourArea(c)
        if area < 120 or area > paper_area * 0.45:
            continue
        x, y, bw, bh = cv2.boundingRect(c)
        aspect = bw / max(1.0, float(bh))
        if aspect < 0.35 or aspect > 3.0:
            continue
        dark_cands.append(
            {
                "u": int(round(x + bw * 0.5)),
                "v": int(round(y + bh * 0.5)),
                "bbox": [int(x), int(y), int(bw), int(bh)],
                "area": float(area),
                "doc_yaw_deg": round(doc_yaw_deg, 1),
                "label": f"mark({int(bw)}x{int(bh)})",
            }
        )
    dark_cands.sort(key=lambda d: d["area"], reverse=True)
    candidates.extend(dark_cands[:3])

    M = cv2.moments(paper_cnt)
    if M["m00"] > 0:
        pcx, pcy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
        px, py, pbw, pbh = cv2.boundingRect(paper_cnt)
        candidates.append(
            {
                "u": pcx,
                "v": pcy,
                "bbox": [int(px), int(py), int(pbw), int(pbh)],
                "area": float(paper_area),
                "doc_yaw_deg": round(doc_yaw_deg, 1),
                "label": "paper_center",
            }
        )
    return paper_cnt, candidates[:6], round(doc_yaw_deg, 1)


class JointSubscriber(Node):
    def __init__(self):
        super().__init__("w2_hand_eye_studio")
        self.lock = threading.Lock()
        self.left_rad = None
        self.right_rad = None
        self.stamp = 0.0
        self.create_subscription(
            JointState, "/tl_driver/current_joint_states", self._on_js, qos_profile_sensor_data
        )

    def _on_js(self, msg):
        if len(msg.position) < 14:
            return
        with self.lock:
            self.left_rad = np.array(msg.position[:7], dtype=float)
            self.right_rad = np.array(msg.position[7:14], dtype=float)
            self.stamp = time.monotonic()

    def get_joints(self):
        with self.lock:
            if self.left_rad is None or (time.monotonic() - self.stamp) > 1.0:
                return None, None
            return self.left_rad.copy(), self.right_rad.copy()


class HandEyeStudio:
    def __init__(self, serial="335222072372", marker_size_mm=50.0):
        self.serial = serial
        self.marker_size_mm = float(marker_size_mm)
        self.running = True
        self.lock = threading.Lock()
        self.logs = []

        # Camera state
        self.K = None
        self.dist = np.zeros(5, dtype=float)
        self.depth_scale = 0.001
        self.latest_bgr = None
        self.latest_depth = None
        self.latest_jpeg = None
        self.cam_fps = 0.0
        self.latest_det = None
        self.latest_all_dets = []
        self.latest_auto_candidates = []
        self.latest_paper_cnt = None
        self.selected_pixel = None
        self.selected_target_3d = None

        # Calibration data
        self.samples = []
        self.T_base_cam = None
        self.calib_metrics = None

        # Stamp 6D TCP data (4-point pivot + flat-table reference)
        self.tcp_pivot_samples = []  # list of dicts: ts, q_right_deg, T_base_ee
        self.tcp_in_ee = np.zeros(3, dtype=float)
        self.tcp_pivot_metrics = None
        self.stamp_rot_in_base = None  # reference flange orientation flat on horizontal paper
        self.stamp_ref_normal_base = UP_IN_RIGHT_LINK0.copy()

        # 4-stage Cartesian stamping params
        self.approach_height_mm = 60.0  # 50~80 mm
        self.press_speed_mms = 30.0     # 20~40 mm/s (2~4 cm/s)
        self.press_z_offset_mm = 0.0    # fine-tune press depth
        self.dwell_s = 0.7              # 0.5~1.0 s
        self.use_doc_yaw = True
        self.park_right_deg = None      # out-of-view standby pose (7 joints deg)
        self.auto_park_after_stamp = False

        # Motion state
        self.action_busy = False
        self.action_abort = False
        self.action_status = "IDLE"

        self._load_state()

        rclpy.init(args=None)
        self.ros_node = JointSubscriber()
        self.ros_thread = threading.Thread(target=self._spin_ros, daemon=True)
        self.ros_thread.start()

        self.cam_thread = threading.Thread(target=self._camera_loop, daemon=True)
        self.cam_thread.start()
        self.det_thread = threading.Thread(target=self._detect_loop, daemon=True)
        self.det_thread.start()
        self.log("W2 右臂手眼标定 & 6D 精准盖章系统已启动 (AprilTag 36h11)")

    def log(self, msg):
        ts = time.strftime("%H:%M:%S")
        line = f"[{ts}] {msg}"
        print(line, flush=True)
        with self.lock:
            self.logs.append(line)
            if len(self.logs) > 60:
                self.logs = self.logs[-60:]

    def _spin_ros(self):
        while self.running and rclpy.ok():
            try:
                rclpy.spin_once(self.ros_node, timeout_sec=0.05)
            except Exception:
                time.sleep(0.05)

    def _load_state(self):
        if CALIB_PATH.exists():
            try:
                data = json.loads(CALIB_PATH.read_text())
                if data.get("T_base_cam") is not None:
                    self.T_base_cam = np.array(data["T_base_cam"], dtype=float)
                self.calib_metrics = data.get("metrics")
                if data.get("tcp_in_ee") is not None:
                    self.tcp_in_ee = np.array(data["tcp_in_ee"], dtype=float)
                self.tcp_pivot_metrics = data.get("tcp_pivot_metrics")
                if data.get("stamp_rot_in_base") is not None:
                    self.stamp_rot_in_base = np.array(data["stamp_rot_in_base"], dtype=float)
                if data.get("stamp_ref_normal_base") is not None:
                    v = np.array(data["stamp_ref_normal_base"], dtype=float)
                    self.stamp_ref_normal_base = v / max(1e-9, float(np.linalg.norm(v)))
                self.marker_size_mm = float(data.get("marker_size_mm", self.marker_size_mm))
                self.approach_height_mm = float(data.get("approach_height_mm", self.approach_height_mm))
                self.press_speed_mms = float(data.get("press_speed_mms", self.press_speed_mms))
                self.press_z_offset_mm = float(data.get("press_z_offset_mm", self.press_z_offset_mm))
                self.dwell_s = float(data.get("dwell_s", self.dwell_s))
                self.use_doc_yaw = bool(data.get("use_doc_yaw", self.use_doc_yaw))
                if data.get("park_right_deg") is not None:
                    self.park_right_deg = [float(x) for x in data["park_right_deg"]]
                self.auto_park_after_stamp = bool(data.get("auto_park_after_stamp", self.auto_park_after_stamp))
            except Exception as exc:
                print(f"[warn] failed to load {CALIB_PATH}: {exc}", flush=True)
        if SAMPLES_PATH.exists():
            try:
                self.samples = json.loads(SAMPLES_PATH.read_text())
            except Exception:
                self.samples = []
        if TCP_SAMPLES_PATH.exists():
            try:
                self.tcp_pivot_samples = json.loads(TCP_SAMPLES_PATH.read_text())
            except Exception:
                self.tcp_pivot_samples = []

    def _save_calib(self):
        payload = {
            "saved_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "arm": "right",
            "camera_serial": self.serial,
            "dict_name": "DICT_APRILTAG_36h11",
            "marker_size_mm": self.marker_size_mm,
            "T_base_cam": self.T_base_cam.tolist() if self.T_base_cam is not None else None,
            "metrics": self.calib_metrics,
            "tcp_in_ee": self.tcp_in_ee.tolist(),
            "tcp_pivot_metrics": self.tcp_pivot_metrics,
            "stamp_rot_in_base": self.stamp_rot_in_base.tolist() if self.stamp_rot_in_base is not None else None,
            "stamp_ref_normal_base": self.stamp_ref_normal_base.tolist(),
            "approach_height_mm": self.approach_height_mm,
            "press_speed_mms": self.press_speed_mms,
            "press_z_offset_mm": self.press_z_offset_mm,
            "dwell_s": self.dwell_s,
            "use_doc_yaw": self.use_doc_yaw,
            "park_right_deg": self.park_right_deg,
            "auto_park_after_stamp": self.auto_park_after_stamp,
        }
        CALIB_PATH.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    def _save_samples(self):
        SAMPLES_PATH.write_text(json.dumps(self.samples, indent=2))

    def _save_tcp_samples(self):
        TCP_SAMPLES_PATH.write_text(json.dumps(self.tcp_pivot_samples, indent=2))

    def _camera_loop(self):
        pipeline = rs.pipeline()
        config = rs.config()
        if self.serial:
            config.enable_device(self.serial)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
        config.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
        profile = pipeline.start(config)
        align = rs.align(rs.stream.color)

        depth_sensor = profile.get_device().first_depth_sensor()
        self.depth_scale = float(depth_sensor.get_depth_scale())
        color_prof = profile.get_stream(rs.stream.color).as_video_stream_profile()
        intr = color_prof.get_intrinsics()
        self.K = np.array(
            [[intr.fx, 0.0, intr.ppx], [0.0, intr.fy, intr.ppy], [0.0, 0.0, 1.0]],
            dtype=float,
        )
        self.dist = np.array(intr.coeffs[:5], dtype=float)
        self.log(f"RealSense D435 已就绪: fx={intr.fx:.1f}, fy={intr.fy:.1f}, cx={intr.ppx:.1f}, cy={intr.ppy:.1f}")

        ring = None
        ring_fd = None
        try:
            ring = RgbRing("head", (480, 640, 3), create=True)
            ring_fd = ring.file.fileno()
        except Exception as exc:
            self.log(f"提示: 共享内存镜像初始化跳过 ({exc})")

        seq = 0
        fps_t0 = time.monotonic()
        fps_cnt = 0
        try:
            while self.running:
                frames = pipeline.wait_for_frames(timeout_ms=2000)
                aligned = align.process(frames)
                color = aligned.get_color_frame()
                depth = aligned.get_depth_frame()
                if not color or not depth:
                    continue
                bgr = np.asanyarray(color.get_data())
                depth_u16 = np.asanyarray(depth.get_data())

                if ring is not None and ring_fd is not None:
                    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                    now_ns = time.time_ns()
                    slot = seq % len(ring.slots)
                    try:
                        fcntl.lockf(ring_fd, fcntl.LOCK_EX | fcntl.LOCK_NB, 1, slot)
                        try:
                            ring.slots[slot]["stamp"] = now_ns
                            ring.slots[slot]["number"] = color.get_frame_number()
                            ring.slots[slot]["sequence"] = seq
                            ring.slots[slot]["capture_ns"] = now_ns
                            ring.slots[slot]["rgb"] = rgb
                        finally:
                            fcntl.lockf(ring_fd, fcntl.LOCK_UN, 1, slot)
                    except OSError:
                        pass
                seq += 1

                with self.lock:
                    self.latest_bgr = bgr
                    self.latest_depth = depth_u16
                    msize_m = self.marker_size_mm / 1000.0
                    sel_px = self.selected_pixel
                    auto_cands = list(self.latest_auto_candidates)
                    paper_cnt = self.latest_paper_cnt
                    all_dets = list(self.latest_all_dets)

                if seq % 2 == 0:
                    vis = bgr.copy()
                    if paper_cnt is not None:
                        cv2.drawContours(vis, [paper_cnt], -1, (255, 200, 0), 1)
                    for i, c in enumerate(auto_cands):
                        x, y, bw, bh = c["bbox"]
                        col = (0, 255, 180) if i == 0 else (180, 180, 0)
                        cv2.rectangle(vis, (x, y), (x + bw, y + bh), col, 2 if i == 0 else 1)
                        cv2.circle(vis, (c["u"], c["v"]), 4, col, -1)
                        cv2.putText(vis, f"#{i+1} {c['label']}", (x, max(14, y - 5)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)

                    for det in all_dets:
                        pts = det["corners"].astype(int)
                        cv2.polylines(vis, [pts], True, (0, 255, 0), 2)
                        cv2.drawFrameAxes(vis, self.K, self.dist, det["rvec"], det["tvec"], msize_m * 0.7)
                        cx, cy = int(det["center"][0]), int(det["center"][1])
                        z_mm = float(det["tvec"].reshape(3)[2] * 1000.0)
                        cv2.putText(
                            vis, f"ID:{det['id']} Z={z_mm:.0f}mm",
                            (cx - 45, max(18, cy - 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 2,
                        )

                    if sel_px is not None:
                        u, v = sel_px
                        cv2.drawMarker(vis, (u, v), (0, 60, 255), cv2.MARKER_CROSS, 22, 2)
                        cv2.circle(vis, (u, v), 10, (0, 60, 255), 2)
                        cv2.putText(vis, f"TARGET ({u},{v})", (u + 12, max(18, v - 8)),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 60, 255), 2)

                    # Project live Stamp TCP onto image so user can visually verify hand-eye + TCP accuracy
                    if self.T_base_cam is not None and self.K is not None:
                        _, qr_vis = self.ros_node.get_joints()
                        if qr_vis is not None:
                            try:
                                T_be_vis, _ = forward_ee_site_pose_and_geometric_jacobian(qr_vis, arm="right")
                                p_tcp_b = T_be_vis[:3, :3] @ self.tcp_in_ee + T_be_vis[:3, 3]
                                T_cb_vis = inv_T(self.T_base_cam)
                                p_tcp_c = T_cb_vis[:3, :3] @ p_tcp_b + T_cb_vis[:3, 3]
                                if p_tcp_c[2] > 0.15:
                                    uv_t = self.K @ p_tcp_c
                                    tu, tv = int(round(uv_t[0] / uv_t[2])), int(round(uv_t[1] / uv_t[2]))
                                    if 0 <= tu < 640 and 0 <= tv < 480:
                                        cv2.circle(vis, (tu, tv), 7, (255, 255, 0), 2)
                                        cv2.putText(vis, f"STAMP Z={p_tcp_c[2]*1000:.0f}mm", (tu - 55, max(18, tv - 12)),
                                                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 0), 2)
                            except Exception:
                                pass

                    ok_jpg, jpg = cv2.imencode(".jpg", vis, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
                else:
                    ok_jpg, jpg = False, None

                fps_cnt += 1
                now = time.monotonic()
                if now - fps_t0 >= 1.0:
                    fps = fps_cnt / (now - fps_t0)
                    fps_t0 = now
                    fps_cnt = 0
                else:
                    fps = None

                with self.lock:
                    if ok_jpg:
                        self.latest_jpeg = jpg.tobytes()
                    if fps is not None:
                        self.cam_fps = round(fps, 1)
        finally:
            pipeline.stop()
            if ring is not None:
                ring.close()

    def _detect_loop(self):
        while self.running:
            with self.lock:
                bgr = None if self.latest_bgr is None else self.latest_bgr.copy()
                K = self.K
                dist = self.dist
                msize_m = self.marker_size_mm / 1000.0
            if bgr is None or K is None:
                time.sleep(0.05)
                continue
            gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
            chosen, all_dets = detect_apriltag_pose(gray, K, dist, msize_m)
            with self.lock:
                self.latest_det = chosen
                self.latest_all_dets = all_dets
            time.sleep(0.03)

    # ---------- Step 1: Eye-to-Hand Calibration ----------
    def capture_calib_sample(self):
        _, q_right = self.ros_node.get_joints()
        if q_right is None:
            raise RuntimeError("未收到右臂实时关节状态 (/tl_driver/current_joint_states)")
        T_base_ee, _ = forward_ee_site_pose_and_geometric_jacobian(q_right, arm="right")

        poses = []
        mid = None
        for _ in range(15):
            with self.lock:
                det = self.latest_det
            if det is not None:
                poses.append(det["T_cam_target"].copy())
                mid = det["id"]
                if len(poses) >= 5:
                    break
            time.sleep(0.04)
        if len(poses) < 3:
            raise RuntimeError("未检测到 AprilTag 36h11 标定码，请确保清晰无遮挡")

        T_cam_target = average_se3(poses)
        sample = {
            "ts": time.strftime("%H:%M:%S"),
            "marker_id": mid,
            "q_right_deg": [round(math.degrees(x), 2) for x in q_right],
            "T_base_ee": T_base_ee.tolist(),
            "T_cam_target": T_cam_target.tolist(),
        }
        with self.lock:
            self.samples.append(sample)
            self._save_samples()
            n = len(self.samples)
        self.log(f"已采集第 {n} 组手眼样本 (ID={mid}, Z={T_cam_target[2,3]*1000:.0f}mm)")
        return sample, n

    def solve_hand_eye(self):
        with self.lock:
            samples = list(self.samples)
        if len(samples) < 6:
            raise RuntimeError(f"至少需要 6 组不同姿态样本（建议 20~30 组含充分旋转），当前 {len(samples)} 组")

        R_ee2base_inv, t_ee2base_inv, R_t2c, t_t2c = [], [], [], []
        Ts_base_ee, Ts_cam_t = [], []
        for s in samples:
            T_be = np.array(s["T_base_ee"], dtype=float)
            T_ct = np.array(s["T_cam_target"], dtype=float)
            T_eb = inv_T(T_be)
            R_ee2base_inv.append(T_eb[:3, :3])
            t_ee2base_inv.append(T_eb[:3, 3].reshape(3, 1))
            R_t2c.append(T_ct[:3, :3])
            t_t2c.append(T_ct[:3, 3].reshape(3, 1))
            Ts_base_ee.append(T_be)
            Ts_cam_t.append(T_ct)

        best = None
        all_results = {}
        for name, method in HAND_EYE_METHODS.items():
            try:
                R_cb, t_cb = cv2.calibrateHandEye(
                    R_ee2base_inv, t_ee2base_inv, R_t2c, t_t2c, method=method
                )
                T_bc = make_T(R_cb, t_cb.reshape(3))
                Ts_et = [inv_T(T_be) @ T_bc @ T_ct for T_be, T_ct in zip(Ts_base_ee, Ts_cam_t)]
                T_et_mean = average_se3(Ts_et)
                pos_errs_mm = [float(np.linalg.norm(T[:3, 3] - T_et_mean[:3, 3]) * 1000.0) for T in Ts_et]
                rot_errs_deg = [rot_angle_deg(T[:3, :3].T @ T_et_mean[:3, :3]) for T in Ts_et]
                mean_pos = float(np.mean(pos_errs_mm))
                max_pos = float(np.max(pos_errs_mm))
                mean_rot = float(np.mean(rot_errs_deg))
                max_rot = float(np.max(rot_errs_deg))
                score = mean_pos + 2.0 * mean_rot
                all_results[name] = {
                    "mean_pos_mm": round(mean_pos, 2),
                    "max_pos_mm": round(max_pos, 2),
                    "mean_rot_deg": round(mean_rot, 2),
                    "max_rot_deg": round(max_rot, 2),
                }
                if best is None or score < best["score"]:
                    best = {
                        "method": name,
                        "score": score,
                        "T_base_cam": T_bc,
                        "per_sample_pos_mm": [round(x, 2) for x in pos_errs_mm],
                        "per_sample_rot_deg": [round(x, 2) for x in rot_errs_deg],
                        "mean_pos_mm": round(mean_pos, 2),
                        "max_pos_mm": round(max_pos, 2),
                        "mean_rot_deg": round(mean_rot, 2),
                        "max_rot_deg": round(max_rot, 2),
                    }
            except Exception as exc:
                all_results[name] = {"error": str(exc)}

        if best is None:
            raise RuntimeError("手眼标定求解失败，请检查样本姿态多样性")

        with self.lock:
            self.T_base_cam = best["T_base_cam"]
            self.calib_metrics = {
                "best_method": best["method"],
                "num_samples": len(samples),
                "mean_pos_mm": best["mean_pos_mm"],
                "max_pos_mm": best["max_pos_mm"],
                "mean_rot_deg": best["mean_rot_deg"],
                "max_rot_deg": best["max_rot_deg"],
                "per_sample_pos_mm": best["per_sample_pos_mm"],
                "per_sample_rot_deg": best["per_sample_rot_deg"],
                "all_methods": all_results,
            }
            self._save_calib()

        self.log(
            f"手眼标定完成 ({best['method']}, {len(samples)}组): "
            f"平均位置残差 {best['mean_pos_mm']:.2f}mm (最大 {best['max_pos_mm']:.2f}mm), "
            f"旋转残差 {best['mean_rot_deg']:.2f}°"
        )
        return self.calib_metrics

    # ---------- Step 2: 4-Point Pivot TCP & Flat-Table Orientation ----------
    def capture_tcp_pivot_sample(self):
        _, q_right = self.ros_node.get_joints()
        if q_right is None:
            raise RuntimeError("未收到右臂关节反馈")
        T_base_ee, _ = forward_ee_site_pose_and_geometric_jacobian(q_right, arm="right")
        s = {
            "ts": time.strftime("%H:%M:%S"),
            "q_right_deg": [round(math.degrees(x), 2) for x in q_right],
            "T_base_ee": T_base_ee.tolist(),
        }
        with self.lock:
            self.tcp_pivot_samples.append(s)
            self._save_tcp_samples()
            n = len(self.tcp_pivot_samples)
        self.log(f"已采集四点法 TCP 第 {n} 组触点位姿")
        return n

    def solve_tcp_pivot(self):
        """Pure-kinematics 4-point pivot TCP solver: R_i @ p_tcp - p_pivot = -t_i."""
        with self.lock:
            samples = list(self.tcp_pivot_samples)
        if len(samples) < 4:
            raise RuntimeError(f"四点法至少需要 4 组不同倾斜姿态顶住同一点，当前只有 {len(samples)} 组")

        A_rows = []
        b_rows = []
        Ts = [np.array(s["T_base_ee"], dtype=float) for s in samples]
        for T in Ts:
            row = np.hstack([T[:3, :3], -np.eye(3, dtype=float)])
            A_rows.append(row)
            b_rows.append(-T[:3, 3])
        A = np.vstack(A_rows)
        b = np.concatenate(b_rows)
        sol, _, rank, _ = np.linalg.lstsq(A, b, rcond=None)
        if rank < 6:
            raise RuntimeError("四点法姿态旋转变化不足（矩阵秩不足），请换更大倾斜角度重采")
        p_tcp = sol[:3]
        p_pivot = sol[3:6]

        errs_mm = [
            float(np.linalg.norm((T[:3, :3] @ p_tcp + T[:3, 3]) - p_pivot) * 1000.0)
            for T in Ts
        ]
        metrics = {
            "num_samples": len(samples),
            "mean_err_mm": round(float(np.mean(errs_mm)), 2),
            "max_err_mm": round(float(np.max(errs_mm)), 2),
            "tcp_in_ee_mm": [round(float(x) * 1000.0, 1) for x in p_tcp],
        }
        with self.lock:
            self.tcp_in_ee = p_tcp
            self.tcp_pivot_metrics = metrics
            self._save_calib()
        self.log(
            f"四点法 TCP 标定完成 ({len(samples)}组): 偏置={metrics['tcp_in_ee_mm']}mm, "
            f"平均残差={metrics['mean_err_mm']}mm (最大={metrics['max_err_mm']}mm)"
        )
        return metrics

    def calibrate_flat_with_target(self):
        """1-click 6D TCP calibration: user clicks an UNOCCLUDED mark on paper first,
        then presses the stamp flat & upright onto that exact mark and clicks this button."""
        if self.T_base_cam is None:
            raise RuntimeError("请先完成第 1 步：手眼标定")
        if self.selected_target_3d is None or "p_base_m" not in self.selected_target_3d:
            raise RuntimeError("请先抬开右臂不挡住纸面，在画面上点击纸面上的标记点，再平贴印章压上去")
        _, q_right = self.ros_node.get_joints()
        if q_right is None:
            raise RuntimeError("未收到右臂关节反馈")
        T_base_ee, _ = forward_ee_site_pose_and_geometric_jacobian(q_right, arm="right")
        p_mark_base = np.array(self.selected_target_3d["p_base_m"], dtype=float)
        p_tcp = T_base_ee[:3, :3].T @ (p_mark_base - T_base_ee[:3, 3])
        n_ref = np.array(self.selected_target_3d.get("n_base", UP_IN_RIGHT_LINK0.tolist()), dtype=float)
        n_ref = n_ref / max(1e-9, float(np.linalg.norm(n_ref)))
        with self.lock:
            self.tcp_in_ee = p_tcp
            self.stamp_rot_in_base = T_base_ee[:3, :3].copy()
            self.stamp_ref_normal_base = n_ref
            self.tcp_pivot_metrics = {
                "num_samples": 1,
                "mean_err_mm": self.selected_target_3d.get("plane", {}).get("plane_rmse_mm", 0.0),
                "max_err_mm": self.selected_target_3d.get("plane", {}).get("plane_rmse_mm", 0.0),
                "tcp_in_ee_mm": [round(float(x) * 1000.0, 1) for x in p_tcp],
                "mode": "flat_1click",
            }
            self._save_calib()
        self.log(
            f"一键平贴 6D TCP 标定完成! TCP偏置={self.tcp_pivot_metrics['tcp_in_ee_mm']}mm, 基准姿态与纸面法向已锁定"
        )
        return self.tcp_pivot_metrics

    def record_flat_stamp_pose(self):
        """Record current right-arm orientation when stamp is flat on horizontal paper with text upright."""
        _, q_right = self.ros_node.get_joints()
        if q_right is None:
            raise RuntimeError("未收到右臂关节反馈")
        T_base_ee, _ = forward_ee_site_pose_and_geometric_jacobian(q_right, arm="right")
        with self.lock:
            self.stamp_rot_in_base = T_base_ee[:3, :3].copy()
            # Use current target's fitted paper normal if available, else world UP
            if self.selected_target_3d and "n_base" in self.selected_target_3d:
                n_ref = np.array(self.selected_target_3d["n_base"], dtype=float)
                self.stamp_ref_normal_base = n_ref / max(1e-9, float(np.linalg.norm(n_ref)))
            else:
                self.stamp_ref_normal_base = UP_IN_RIGHT_LINK0.copy()
            self._save_calib()
        self.log("已记录平贴桌面且对齐文字方向的基准盖章姿态 (6D TCP 就绪)")
        return {"ok": True}

    # ---------- Step 3: Online Vision + RANSAC Plane Fitting + Ray Intersection ----------
    def resolve_target_3d(self, u, v, doc_yaw_deg=0.0, source="click"):
        with self.lock:
            depth = None if self.latest_depth is None else self.latest_depth.copy()
            K = None if self.K is None else self.K.copy()
            T_bc = None if self.T_base_cam is None else self.T_base_cam.copy()
        if depth is None or K is None:
            raise RuntimeError("相机尚未就绪")

        p_cam, n_cam, plane_info = ransac_plane_and_ray_intersect(depth, self.depth_scale, K, u, v)
        res = {
            "source": source,
            "u": int(round(u)),
            "v": int(round(v)),
            "depth_m": round(float(p_cam[2]), 4),
            "p_cam_m": p_cam.tolist(),
            "n_cam": n_cam.tolist(),
            "doc_yaw_deg": round(float(doc_yaw_deg), 1),
            "plane": plane_info,
        }
        if T_bc is not None:
            p_base = (T_bc[:3, :3] @ p_cam) + T_bc[:3, 3]
            n_base = T_bc[:3, :3] @ n_cam
            n_base = n_base / max(1e-9, float(np.linalg.norm(n_base)))
            # Sanity check: paper normal should point roughly upward (+Z_world)
            cos_up = float(np.dot(n_base, UP_IN_RIGHT_LINK0))
            if cos_up < 0.0:
                n_base = -n_base
                cos_up = -cos_up
            tilt_deg = math.degrees(math.acos(float(np.clip(cos_up, -1.0, 1.0))))
            if tilt_deg > 55.0:
                self.log(f"警告: 拟合纸面法向倾角 {tilt_deg:.1f}° 异常，已自动回退到世界竖直方向")
                n_base = UP_IN_RIGHT_LINK0.copy()
                tilt_deg = 0.0
            res["p_base_m"] = p_base.tolist()
            res["n_base"] = n_base.tolist()
            res["tilt_deg"] = round(tilt_deg, 2)
        return res

    def auto_detect_target(self, detect_mode="paper_box"):
        with self.lock:
            bgr = None if self.latest_bgr is None else self.latest_bgr.copy()
            all_dets = list(self.latest_all_dets)
        if bgr is None:
            raise RuntimeError("相机画面尚未就绪")

        if detect_mode == "apriltag":
            if not all_dets:
                raise RuntimeError("当前画面未检测到 AprilTag 36h11 目标")
            det = all_dets[0]
            u, v = float(det["center"][0]), float(det["center"][1])
            with self.lock:
                self.latest_auto_candidates = []
                self.latest_paper_cnt = None
                self.selected_pixel = (int(round(u)), int(round(v)))
            res = self.resolve_target_3d(u, v, doc_yaw_deg=0.0, source=f"apriltag_id_{det['id']}")
            with self.lock:
                self.selected_target_3d = res
            self.log(
                f"自动识别 AprilTag ID={det['id']} @ ({res['u']},{res['v']}), "
                f"RANSAC平面RMSE={res['plane']['plane_rmse_mm']}mm"
            )
            return res

        paper_cnt, cands, doc_yaw_deg = detect_paper_targets(bgr)
        with self.lock:
            self.latest_paper_cnt = paper_cnt
            self.latest_auto_candidates = cands
        if not cands:
            raise RuntimeError("未在桌面识别到白纸或盖章目标区域，可改用鼠标直接点击画面")
        top = cands[0]
        with self.lock:
            self.selected_pixel = (top["u"], top["v"])
        res = self.resolve_target_3d(top["u"], top["v"], doc_yaw_deg=doc_yaw_deg, source=top["label"])
        res["candidates"] = cands
        with self.lock:
            self.selected_target_3d = res
        self.log(
            f"自动识别 {top['label']} @ ({top['u']},{top['v']}), 文档转角={doc_yaw_deg:+.1f}°, "
            f"RANSAC平面RMSE={res['plane']['plane_rmse_mm']}mm, 倾角={res.get('tilt_deg', 0):.1f}°"
        )
        return res

    # ---------- Step 4: 4-Stage Cartesian Linear Trajectory Planning ----------
    def _send_right_deg(self, right_deg):
        q_left, _ = self.ros_node.get_joints()
        if q_left is None:
            raise RuntimeError("未收到双臂关节状态")
        left_deg = [round(math.degrees(x), 2) for x in q_left]
        payload = {"cmd": "go_home", "action": "go", "left_deg": left_deg, "right_deg": [round(x, 2) for x in right_deg]}
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.sendto(json.dumps(payload).encode("utf-8"), ("127.0.0.1", 17052))
        finally:
            s.close()

    def stop_motion(self):
        self.action_abort = True
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.sendto(json.dumps({"cmd": "go_home", "action": "stop"}).encode("utf-8"), ("127.0.0.1", 17052))
        finally:
            s.close()
        self.action_status = "STOPPED"
        self.log("已下发急停/中断运动指令")

    def _compute_stamp_rot(self, n_base, doc_yaw_deg, q_cur):
        if self.stamp_rot_in_base is None:
            T_cur, _ = forward_ee_site_pose_and_geometric_jacobian(q_cur, arm="right")
            return T_cur[:3, :3].copy()
        R_tilt = rotation_between_vectors(self.stamp_ref_normal_base, n_base)
        if self.use_doc_yaw and abs(doc_yaw_deg) > 0.5:
            R_yaw = rotation(n_base * math.radians(-doc_yaw_deg))
        else:
            R_yaw = np.eye(3, dtype=float)
        return R_yaw @ R_tilt @ self.stamp_rot_in_base

    def _plan_linear_cartesian(self, q_start, p_tcp_start, p_tcp_end, rot_base, normal_base, step_m=0.002):
        """Pre-plan & verify every 2 mm waypoint along a strict Cartesian line."""
        dist = float(np.linalg.norm(p_tcp_end - p_tcp_start))
        n_steps = max(2, int(math.ceil(dist / step_m)))
        qs = []
        q_prev = q_start.copy()
        for k in range(1, n_steps + 1):
            alpha = k / float(n_steps)
            p_tcp = (1.0 - alpha) * p_tcp_start + alpha * p_tcp_end
            p_ee = p_tcp - (rot_base @ self.tcp_in_ee)
            q_sol, p_err, r_err, ok = solve_right_ik(q_prev, p_ee, rot_base, normal_base=normal_base)
            if not ok:
                raise RuntimeError(
                    f"笛卡尔直线第 {k}/{n_steps} 点逆解不可达 (err={p_err*1000:.1f}mm/{math.degrees(r_err):.1f}°)"
                )
            max_jump_deg = float(np.max(np.abs(np.rad2deg(q_sol - q_prev))))
            if max_jump_deg > 12.0:
                raise RuntimeError(f"笛卡尔直线第 {k}/{n_steps} 点关节跳变过大 ({max_jump_deg:.1f}°)，已拒绝执行")
            qs.append(q_sol)
            q_prev = q_sol
        return qs

    def _wait_joint_settled(self, target_deg, tol_deg=2.0, timeout_s=15.0):
        target_arr = np.array(target_deg, dtype=float)
        t0 = time.monotonic()
        prev_q = None
        still_cnt = 0
        while time.monotonic() - t0 < timeout_s:
            if self.action_abort:
                raise RuntimeError("动作已被用户中断")
            _, qr = self.ros_node.get_joints()
            if qr is not None:
                cur_deg = np.rad2deg(qr)
                err = float(np.max(np.abs(cur_deg - target_arr)))
                if err < tol_deg:
                    return
                if prev_q is not None and float(np.max(np.abs(cur_deg - prev_q))) < 0.08:
                    still_cnt += 1
                    if still_cnt >= 8 and err < 4.0:
                        return
                else:
                    still_cnt = 0
                prev_q = cur_deg
            time.sleep(0.06)
        raise RuntimeError("机械臂到位超时")

    def _stream_cartesian_qs(self, qs, total_dist_m, speed_mms, label):
        """Stream pre-verified Cartesian waypoints smoothly at `speed_mms` (20~40 mm/s)."""
        speed_ms = max(0.015, min(0.050, speed_mms / 1000.0))
        total_t = max(0.3, total_dist_m / speed_ms)
        dt = total_t / max(1, len(qs))
        self.log(f"{label}: 直线距离 {total_dist_m*1000:.1f}mm, {len(qs)}点, 速度 {speed_mms:.0f}mm/s (约 {total_t:.1f}s)")
        for q_wp in qs:
            if self.action_abort:
                raise RuntimeError("动作已被用户中断")
            self._send_right_deg([math.degrees(x) for x in q_wp])
            time.sleep(dt)
        self._wait_joint_settled([math.degrees(x) for x in qs[-1]], tol_deg=2.0, timeout_s=10.0)

    def record_park_pose(self):
        """Save current right-arm joint pose as out-of-camera-view standby position."""
        _, q_right = self.ros_node.get_joints()
        if q_right is None:
            raise RuntimeError("未收到右臂实时关节状态")
        deg = [round(math.degrees(x), 2) for x in q_right]
        with self.lock:
            self.park_right_deg = deg
            self._save_calib()
        self.log(f"已记录避让视野待机位: {deg}")
        return {"park_right_deg": deg}

    def start_park(self):
        """Smoothly retract right arm to saved out-of-view standby position."""
        if self.park_right_deg is None:
            raise RuntimeError("尚未记录避让待机位：请先将右臂移到相机视野外，再点「记录当前为避让待机位」")
        if self.action_busy:
            raise RuntimeError("当前正在执行动作，请等待完成或先点击急停")
        park_deg = list(self.park_right_deg)
        self.action_busy = True
        self.action_abort = False

        def _worker():
            try:
                self.action_status = "退回避让待机位"
                self.log("正在平稳退回避让视野待机位...")
                self._send_right_deg(park_deg)
                self._wait_joint_settled(park_deg, tol_deg=2.0, timeout_s=25.0)
                self.log("已退回避让待机位（视野已清空）")
                self.action_status = "DONE"
            except Exception as exc:
                self.action_status = f"ERROR: {exc}"
                self.log(f"退回待机位停止: {exc}")
            finally:
                self.action_busy = False

        threading.Thread(target=_worker, daemon=True).start()

    def start_action(self, mode):
        """mode: 'move_above' or 'stamp'"""
        if self.T_base_cam is None:
            raise RuntimeError("请先完成第 1 步：手眼标定")
        if self.selected_target_3d is None or "p_base_m" not in self.selected_target_3d:
            raise RuntimeError("请先点击目标点或执行自动识别")
        if self.action_busy:
            raise RuntimeError("当前正在执行动作，请等待完成或先点击急停")

        target_base = np.array(self.selected_target_3d["p_base_m"], dtype=float)
        n_base = np.array(self.selected_target_3d.get("n_base", UP_IN_RIGHT_LINK0.tolist()), dtype=float)
        n_base = n_base / max(1e-9, float(np.linalg.norm(n_base)))
        doc_yaw_deg = float(self.selected_target_3d.get("doc_yaw_deg", 0.0))

        _, q_cur = self.ros_node.get_joints()
        if q_cur is None:
            raise RuntimeError("未收到右臂实时关节状态")
        rot_base = self._compute_stamp_rot(n_base, doc_yaw_deg, q_cur)

        above_pos = target_base + (self.approach_height_mm / 1000.0) * n_base
        press_pos = target_base + (self.press_z_offset_mm / 1000.0) * n_base

        # Pre-verify Stage 1 Hover IK (with automatic multi-seed fallback if arm starts near boot singularity)
        above_ee = above_pos - (rot_base @ self.tcp_in_ee)
        seeds = [q_cur]
        if self.park_right_deg is not None:
            seeds.append(np.deg2rad(self.park_right_deg))
        seeds.extend([
            np.deg2rad([-145.0, 80.0, -45.0, -55.0, 130.0, -50.0, 160.0]),
            np.deg2rad([-170.0, 85.0, -35.0, -55.0, 120.0, -45.0, 160.0]),
            np.deg2rad([-120.0, 75.0, -50.0, -45.0, 145.0, -65.0, 160.0]),
        ])
        q_above, p_err, r_err, ok = None, 9.9, 9.9, False
        for seed in seeds:
            qs, pe, re, s_ok = solve_right_ik(seed, above_ee, rot_base, normal_base=n_base, max_iters=250)
            if s_ok:
                q_above, p_err, r_err, ok = qs, pe, re, True
                break
            if pe < p_err:
                q_above, p_err, r_err = qs, pe, re
        if not ok:
            dist_mm = float(np.linalg.norm(above_ee) * 1000.0)
            hint = "（目标离右肩过远，请把纸往机器人胸前/右侧挪近 8~10 cm）" if dist_mm > 685.0 else ""
            raise RuntimeError(
                f"预定位点不可达: 法兰距肩 {dist_mm:.0f}mm, err={p_err*1000:.1f}mm/{math.degrees(r_err):.1f}° {hint}"
            )

        qs_down, qs_up = [], []
        if mode == "stamp":
            qs_down = self._plan_linear_cartesian(q_above, above_pos, press_pos, rot_base, n_base, step_m=0.002)
            qs_up = self._plan_linear_cartesian(qs_down[-1], press_pos, above_pos, rot_base, n_base, step_m=0.002)

        self.action_busy = True
        self.action_abort = False

        def _worker():
            try:
                # Stage 1: Hover
                self.action_status = "1/4 预定位悬停"
                self.log(f"阶段 1/4 预定位悬停 (+{self.approach_height_mm:.0f}mm 沿纸面法向)")
                self._send_right_deg([math.degrees(x) for x in q_above])
                self._wait_joint_settled([math.degrees(x) for x in q_above], tol_deg=2.0, timeout_s=25.0)

                if mode == "stamp":
                    dist_m = float(np.linalg.norm(above_pos - press_pos))
                    # Stage 2: Slow Cartesian linear descent
                    self.action_status = "2/4 法向直线慢压"
                    self._stream_cartesian_qs(qs_down, dist_m, self.press_speed_mms, "阶段 2/4 慢速法向直线下压")

                    # Stage 3: Compliant dwell
                    self.action_status = "3/4 静止保压"
                    self.log(f"阶段 3/4 静止保压 {self.dwell_s:.2f}s")
                    t_end = time.monotonic() + self.dwell_s
                    while time.monotonic() < t_end:
                        if self.action_abort:
                            raise RuntimeError("动作已被用户中断")
                        time.sleep(0.05)

                    # Stage 4: Strict normal vertical lift
                    self.action_status = "4/4 垂直法向抬起"
                    self._stream_cartesian_qs(qs_up, dist_m, min(40.0, self.press_speed_mms * 1.2), "阶段 4/4 严格法向直线抬起")
                    if self.auto_park_after_stamp and self.park_right_deg is not None:
                        self.action_status = "自动退回避让位"
                        self.log("自动退回避让视野待机位...")
                        self._send_right_deg(self.park_right_deg)
                        self._wait_joint_settled(self.park_right_deg, tol_deg=2.0, timeout_s=25.0)
                    self.log("四阶段精准盖章动作完成！")
                else:
                    self.log("已到达目标正上方安全预定位点")
                self.action_status = "DONE"
            except Exception as exc:
                self.action_status = f"ERROR: {exc}"
                self.log(f"动作停止: {exc}")
            finally:
                self.action_busy = False

        threading.Thread(target=_worker, daemon=True).start()

    def status_dict(self):
        _, q_right = self.ros_node.get_joints()
        right_deg = [round(math.degrees(x), 1) for x in q_right] if q_right is not None else None
        ee_pos_mm = None
        if q_right is not None:
            T_be, _ = forward_ee_site_pose_and_geometric_jacobian(q_right, arm="right")
            ee_pos_mm = [round(x * 1000.0, 1) for x in T_be[:3, 3]]
        with self.lock:
            det = self.latest_det
            det_info = None
            if det is not None:
                det_info = {
                    "id": det["id"],
                    "t_mm": [round(float(x) * 1000.0, 1) for x in det["tvec"].reshape(3)],
                }
            per_pos = (self.calib_metrics or {}).get("per_sample_pos_mm", [])
            per_rot = (self.calib_metrics or {}).get("per_sample_rot_deg", [])
            sample_list = []
            for i, s in enumerate(self.samples):
                item = {"idx": i, "ts": s["ts"], "id": s["marker_id"]}
                if i < len(per_pos):
                    item["err_mm"] = per_pos[i]
                    item["err_deg"] = per_rot[i]
                sample_list.append(item)

            return {
                "cam_fps": self.cam_fps,
                "arms_online": q_right is not None,
                "right_deg": right_deg,
                "right_ee_mm": ee_pos_mm,
                "marker_size_mm": self.marker_size_mm,
                "marker_detected": det_info,
                "num_samples": len(self.samples),
                "samples": sample_list,
                "calibrated": self.T_base_cam is not None,
                "calib_metrics": self.calib_metrics,
                "tcp_pivot_count": len(self.tcp_pivot_samples),
                "tcp_pivot_metrics": self.tcp_pivot_metrics,
                "tcp_in_ee_mm": [round(float(x) * 1000.0, 1) for x in self.tcp_in_ee],
                "has_stamp_rot": self.stamp_rot_in_base is not None,
                "approach_height_mm": self.approach_height_mm,
                "press_speed_mms": self.press_speed_mms,
                "press_z_offset_mm": self.press_z_offset_mm,
                "dwell_s": self.dwell_s,
                "use_doc_yaw": self.use_doc_yaw,
                "park_right_deg": self.park_right_deg,
                "auto_park_after_stamp": self.auto_park_after_stamp,
                "selected_target": self.selected_target_3d,
                "action_busy": self.action_busy,
                "action_status": self.action_status,
                "logs": self.logs[-15:],
            }


STUDIO = None


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _json(self, code, data):
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self):
        n = int(self.headers.get("Content-Length", "0"))
        if n <= 0:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8"))

    def do_GET(self):
        path = urlparse(self.path).path
        if path in ("/", "/index.html"):
            html = (BASE_DIR / "index.html").read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        if path == "/api/status":
            self._json(HTTPStatus.OK, STUDIO.status_dict())
            return
        if path == "/video/head.mjpg":
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while STUDIO.running:
                    with STUDIO.lock:
                        jpg = STUDIO.latest_jpeg
                    if jpg is not None:
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                            + str(len(jpg)).encode()
                            + b"\r\n\r\n"
                            + jpg
                            + b"\r\n"
                        )
                    time.sleep(0.05)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        self._json(HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self):
        path = urlparse(self.path).path
        try:
            body = self._read_json()
            if path == "/api/config":
                with STUDIO.lock:
                    if "marker_size_mm" in body:
                        STUDIO.marker_size_mm = max(5.0, min(300.0, float(body["marker_size_mm"])))
                    if "approach_height_mm" in body:
                        STUDIO.approach_height_mm = max(30.0, min(200.0, float(body["approach_height_mm"])))
                    if "press_speed_mms" in body:
                        STUDIO.press_speed_mms = max(15.0, min(50.0, float(body["press_speed_mms"])))
                    if "press_z_offset_mm" in body:
                        STUDIO.press_z_offset_mm = max(-30.0, min(50.0, float(body["press_z_offset_mm"])))
                    if "dwell_s" in body:
                        STUDIO.dwell_s = max(0.2, min(3.0, float(body["dwell_s"])))
                    if "use_doc_yaw" in body:
                        STUDIO.use_doc_yaw = bool(body["use_doc_yaw"])
                    if "auto_park_after_stamp" in body:
                        STUDIO.auto_park_after_stamp = bool(body["auto_park_after_stamp"])
                    STUDIO._save_calib()
                STUDIO.log(
                    f"参数已更新: 边长={STUDIO.marker_size_mm:.1f}mm, 预定位={STUDIO.approach_height_mm:.0f}mm, "
                    f"下压速度={STUDIO.press_speed_mms:.0f}mm/s, 微调={STUDIO.press_z_offset_mm:+.1f}mm, 保压={STUDIO.dwell_s:.1f}s"
                )
                self._json(HTTPStatus.OK, {"ok": True})
                return
            if path == "/api/calib/capture":
                sample, n = STUDIO.capture_calib_sample()
                self._json(HTTPStatus.OK, {"ok": True, "count": n, "sample": sample})
                return
            if path == "/api/calib/delete":
                idx = int(body.get("idx", -1))
                with STUDIO.lock:
                    if 0 <= idx < len(STUDIO.samples):
                        STUDIO.samples.pop(idx)
                        STUDIO._save_samples()
                self._json(HTTPStatus.OK, {"ok": True})
                return
            if path == "/api/calib/clear":
                with STUDIO.lock:
                    STUDIO.samples = []
                    STUDIO._save_samples()
                STUDIO.log("已清空手眼标定样本")
                self._json(HTTPStatus.OK, {"ok": True})
                return
            if path == "/api/calib/solve":
                metrics = STUDIO.solve_hand_eye()
                self._json(HTTPStatus.OK, {"ok": True, "metrics": metrics})
                return
            if path == "/api/tcp/pivot_capture":
                n = STUDIO.capture_tcp_pivot_sample()
                self._json(HTTPStatus.OK, {"ok": True, "count": n})
                return
            if path == "/api/tcp/pivot_clear":
                with STUDIO.lock:
                    STUDIO.tcp_pivot_samples = []
                    STUDIO._save_tcp_samples()
                STUDIO.log("已清空四点法 TCP 样本")
                self._json(HTTPStatus.OK, {"ok": True})
                return
            if path == "/api/tcp/pivot_solve":
                metrics = STUDIO.solve_tcp_pivot()
                self._json(HTTPStatus.OK, {"ok": True, "metrics": metrics})
                return
            if path == "/api/tcp/record_flat":
                res = STUDIO.record_flat_stamp_pose()
                self._json(HTTPStatus.OK, res)
                return
            if path == "/api/tcp/calibrate_flat":
                res = STUDIO.calibrate_flat_with_target()
                self._json(HTTPStatus.OK, {"ok": True, **res})
                return
            if path == "/api/target/pick":
                u, v = float(body["u"]), float(body["v"])
                with STUDIO.lock:
                    STUDIO.selected_pixel = (int(round(u)), int(round(v)))
                res = STUDIO.resolve_target_3d(u, v, doc_yaw_deg=0.0, source="click")
                with STUDIO.lock:
                    STUDIO.selected_target_3d = res
                STUDIO.log(
                    f"点击目标 ({res['u']},{res['v']}), RANSAC平面RMSE={res['plane']['plane_rmse_mm']}mm, "
                    f"倾角={res.get('tilt_deg', 0):.1f}°"
                )
                self._json(HTTPStatus.OK, {"ok": True, "target": res})
                return
            if path == "/api/target/auto_detect":
                mode = body.get("mode", "paper_box")
                res = STUDIO.auto_detect_target(mode)
                self._json(HTTPStatus.OK, {"ok": True, "target": res})
                return
            if path == "/api/action/move_above":
                STUDIO.start_action("move_above")
                self._json(HTTPStatus.OK, {"ok": True})
                return
            if path == "/api/action/stamp":
                STUDIO.start_action("stamp")
                self._json(HTTPStatus.OK, {"ok": True})
                return
            if path == "/api/park/record":
                res = STUDIO.record_park_pose()
                self._json(HTTPStatus.OK, {"ok": True, **res})
                return
            if path == "/api/action/park":
                STUDIO.start_park()
                self._json(HTTPStatus.OK, {"ok": True})
                return
            if path == "/api/action/stop":
                STUDIO.stop_motion()
                self._json(HTTPStatus.OK, {"ok": True})
                return
            self._json(HTTPStatus.NOT_FOUND, {"error": "unknown endpoint"})
        except Exception as exc:
            self._json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})


def main():
    global STUDIO
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--serial", default="335222072372")
    ap.add_argument("--marker-mm", type=float, default=50.0)
    args = ap.parse_args()

    STUDIO = HandEyeStudio(serial=args.serial, marker_size_mm=args.marker_mm)
    server = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)

    def _stop(_sig, _frame):
        STUDIO.running = False
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, _stop)
    signal.signal(signal.SIGTERM, _stop)
    print(f"[hand-eye] Serving on http://0.0.0.0:{args.port}", flush=True)
    try:
        server.serve_forever()
    finally:
        STUDIO.running = False
        try:
            rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
