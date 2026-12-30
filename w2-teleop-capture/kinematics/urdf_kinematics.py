"""Flange kinematics from the running robot's TCB710 model."""

from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from frames import rpy_xyz
from so3 import rotation

model = ET.parse(Path(__file__).with_name('TCB710_06N.urdf'))
axes = [model.find(f"./joint[@name='tl_robot_joint{i}']") for i in range(1, 8)]
for i, joint in enumerate(axes):
    if joint is None or joint.get('type') != 'revolute':
        raise ValueError(f'missing revolute joint {i + 1}')
    if joint.find('parent').get('link') != f'tl_robot_link{i}':
        raise ValueError(f'wrong parent for joint {i + 1}')

SOFT_LIMITS_LOWER_RAD = np.array([float(j.find('limit').get('lower')) for j in axes])
SOFT_LIMITS_UPPER_RAD = np.array([float(j.find('limit').get('upper')) for j in axes])
chain = []
for joint in axes:
    origin = joint.find('origin')
    xyz = np.fromstring(origin.get('xyz'), sep=' ')
    angles = np.fromstring(origin.get('rpy'), sep=' ')
    axis = np.fromstring(joint.find('axis').get('xyz'), sep=' ')
    chain.append((xyz, rpy_xyz(*angles), axis / np.linalg.norm(axis)))


# Verified per-arm hardware-to-URDF calibration (Tianlian 2403 vs w2.urdf):
# Left:  J4 +90 deg, J5 +120 deg, J6 +90 deg
# Right: J4 +90 deg, J5   0 deg,  J6 +90 deg
ARM_OFFSETS_RAD = {
    'left': np.deg2rad([0.0, 0.0, 0.0, 90.0, 120.0, 90.0, 0.0]),
    'right': np.deg2rad([0.0, 0.0, 0.0, 90.0, 0.0, 90.0, 0.0]),
}


def forward_ee_site_pose_and_geometric_jacobian(q, arm='right'):
    if np.shape(q) != (7,) or not np.isfinite(q).all():
        raise ValueError('expected seven finite joint angles')
    offset = ARM_OFFSETS_RAD.get(arm, ARM_OFFSETS_RAD['right'])
    q_urdf = np.asarray(q, dtype=float) + offset
    position, orientation = np.zeros(3), np.eye(3)
    origins, directions = [], []
    for angle, (xyz, fixed_rotation, axis) in zip(q_urdf, chain):
        position = position + orientation @ xyz
        orientation = orientation @ fixed_rotation
        origins.append(position.copy())
        directions.append(orientation @ axis)
        orientation = orientation @ rotation(axis * angle)
    pose = np.eye(4)
    pose[:3, :3], pose[:3, 3] = orientation, position
    jacobian = np.vstack((np.cross(directions, position - np.array(origins)).T, np.array(directions).T))
    return pose, jacobian
