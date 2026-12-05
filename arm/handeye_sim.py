import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation as R

rng = np.random.default_rng(0)

def make_T(rotvec, t):
    T = np.eye(4)
    T[:3, :3] = R.from_rotvec(rotvec).as_matrix()
    T[:3, 3] = t
    return T

def inv(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti

# the true camera-on-gripper transform: the answer the solver must find
X_true = make_T([0.0, 0.0, 0.0], [0.0, 0.0, 0.10])

# the marker's pose in the base frame (assumed known here)
M = make_T([0.1, 0.2, 0.0], [0.4, 0.0, 0.0])

# simulate 15 gripper poses and the camera's view of the marker, with 1 mm noise
poses, obs = [], []
for _ in range(15):
    G = make_T(rng.normal(0, 0.3, 3), rng.uniform([0.2, -0.2, 0.1], [0.5, 0.2, 0.4]))
    C = inv(X_true) @ inv(G) @ M
    C[:3, 3] += rng.normal(0, 0.001, 3)
    poses.append(G)
    obs.append(C)

def residuals(p):
    X = make_T(p[:3], p[3:])
    res = []
    for G, C in zip(poses, obs):
        pred = inv(X) @ inv(G) @ M
        res.append(pred[:3, 3] - C[:3, 3])                         # position mismatch
        res.append(R.from_matrix(pred[:3, :3] @ C[:3, :3].T).as_rotvec())  # rotation mismatch
    return np.concatenate(res)

sol = least_squares(residuals, np.zeros(6))
X_est = make_T(sol.x[:3], sol.x[3:])

t_err = np.linalg.norm(X_est[:3, 3] - X_true[:3, 3]) * 1000
r_err = np.degrees(R.from_matrix(X_est[:3, :3].T @ X_true[:3, :3]).magnitude())
print("estimated translation (m):", np.round(X_est[:3, 3], 4))
print("translation error (mm):", round(t_err, 2))
print("rotation error (deg):", round(r_err, 3))
