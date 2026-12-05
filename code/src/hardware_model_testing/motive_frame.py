"""Convert Motive Y-up poses into the Z-up frame used by the trained policy.

Motive (OptiTrack) and the policy do not use the same "up" axis:

    Motive:  Y is up     point = (x, y, z)
    Policy:  Z is up     point = (x, y, z)   # MuJoCo / training

Two steps, always applied (not a flight flag):

  1. Swap Motive Y and Z so policy Z is up.
       Motive (x, y, z)  ->  (x, z, y)
  2. Negate policy Y so left/right are not mirrored.
       (x, z, y)  ->  (x, -z, y)

Swapping two axes alone is a mirror. Without the Y flip, "turn left" in
training becomes "turn right" on the real drone.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial.transform import Rotation as R


# _P is "swap Y and Z", written as a matrix so we can write new = _P @ old.
# It is not a drone rotation. It only renames the axes:
#   new_x = old_x
#   new_y = old_z
#   new_z = old_y
_P = np.array(
    [
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)

# Always negate policy Y after the swap (the old --mocap-flip-y behaviour).
_F = np.diag([1.0, -1.0, 1.0])


def motive_to_policy_position(xyz_motive: np.ndarray) -> np.ndarray:
    """Where the rigid body is, in policy metres.

    xyz_motive: Motive (x, y-up, z).
    Returns:    policy (x, -z, y) i.e. Z-up with Y un-mirrored, float32.
    """
    v = _P @ np.asarray(xyz_motive, dtype=np.float64).reshape(3)
    v[1] *= -1.0
    return v.astype(np.float32)


def motive_to_policy_quaternion(quat_xyzw_motive: np.ndarray) -> np.ndarray:
    """Which way the rigid body is facing, in the policy world.

    A quaternion is a rotation, not a point, so we cannot swap Y/Z on the four
    numbers the way we do for position. Convert to a 3x3 matrix, apply the same
    axis change as position, then convert back.

    NatNet 4.x already gives (qx, qy, qz, qw), which is SciPy xyzw order.
    """
    r_m = R.from_quat(np.asarray(quat_xyzw_motive, dtype=np.float64).reshape(4))
    # Same map as position: R_p = F P R_m P F. (_P is its own inverse.)
    r_p = _F @ _P @ r_m.as_matrix() @ _P @ _F
    q = R.from_matrix(r_p).as_quat()
    n = np.linalg.norm(q)
    if n < 1e-8:
        return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    return (q / n).astype(np.float32)
