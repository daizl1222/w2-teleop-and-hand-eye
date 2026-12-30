"""SO(3) helpers shared by the clutch filter and the damped IK."""

import numpy as np


def rotation(rotvec):
    """Rodrigues map from a rotation vector to a matrix."""
    vector = np.asarray(rotvec, dtype=float)
    angle = np.linalg.norm(vector)
    if angle < 1e-12:
        return np.eye(3)
    x, y, z = vector / angle
    skew = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])
    return np.eye(3) + np.sin(angle) * skew + (1.0 - np.cos(angle)) * (skew @ skew)


def rot_error(target, current):
    """Rotation vector of ``target @ current.T``."""
    relative = np.asarray(target, dtype=float) @ np.asarray(current, dtype=float).T
    cosine = float(np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0))
    angle = float(np.arccos(cosine))
    if angle < 1e-12:
        return np.zeros(3)
    axis = np.array(
        [
            relative[2, 1] - relative[1, 2],
            relative[0, 2] - relative[2, 0],
            relative[1, 0] - relative[0, 1],
        ]
    )
    sine = np.sin(angle)
    if abs(sine) < 1e-12:
        return np.zeros(3)
    return axis * (angle / (2.0 * sine))
