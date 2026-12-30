"""VR robot-frame deltas to the right-arm link0 frame.

The UDP stream uses x forward, y left, z up in the XR tracking space. Its
heading can differ from ``base_link``. ``torso_lift_joint`` and ``body_joint`` are identity
rotations in ``cahnghong.urdf``, so the only fixed rotation into
``right_tl_robot_link0`` is ``right_tl_robot_joint0``:
``rpy = -pi/2 0 -pi`` (the URDF writes the rounded values -1.5708 0 -3.1416).

Waist pitch is a separate live joint and is not in that fixed chain. Directions
are correct while the waist is at the modeled orientation.
"""

import numpy as np


def rpy_xyz(roll, pitch, yaw):
    """URDF fixed-axis roll-pitch-yaw, ``R = Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


# Column vectors in link0 are mapped into base_link by this matrix.
RIGHT_LINK0_IN_BASE = rpy_xyz(-np.pi / 2.0, 0.0, -np.pi)
BASE_TO_RIGHT_LINK0 = RIGHT_LINK0_IN_BASE.T
LEFT_LINK0_IN_BASE = rpy_xyz(np.pi / 2.0, 0.0, np.pi)

# cahnghong.urdf fixed chain base_link -> torso_lift_link -> body_link -> link0.
# Translations only; both of those joints have zero rpy.
_TORSO_IN_BASE_M = np.array([-0.10688, -1.4283e-05, 0.41713])
_BODY_IN_TORSO_M = np.array([0.162500000024063, 0.0, -0.0359999999987211])
_BODY_IN_BASE_M = _TORSO_IN_BASE_M + _BODY_IN_TORSO_M
RIGHT_LINK0_ORIGIN_IN_BASE = _BODY_IN_BASE_M + np.array([0.015073, -0.015, 0.315])
LEFT_LINK0_ORIGIN_IN_BASE = _BODY_IN_BASE_M + np.array([0.0150727614277847, 0.015, 0.315])


def xr_to_link0(arm, xr_yaw_deg):
    mount = LEFT_LINK0_IN_BASE if arm == "left" else RIGHT_LINK0_IN_BASE
    return mount.T @ rpy_xyz(0.0, 0.0, np.deg2rad(xr_yaw_deg))


def xr_to_right_link0(xr_yaw_deg):
    """XR +X expressed in base has heading xr_yaw_deg, positive toward base +Y."""
    return xr_to_link0("right", xr_yaw_deg)


def clamp_translation(target_position_m, anchor_position_m, max_translation_m):
    """Keep the clutched target within ``max_translation_m`` of the anchor TCP."""
    target = np.asarray(target_position_m, dtype=float)
    anchor = np.asarray(anchor_position_m, dtype=float)
    delta = target - anchor
    distance = float(np.linalg.norm(delta))
    if distance > max_translation_m:
        delta = delta * (max_translation_m / distance)
    return anchor + delta
