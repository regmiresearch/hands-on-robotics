import numpy as np
import cv2
import matplotlib.pyplot as plt
from scipy.spatial.transform import Rotation as R
from mycobot_kin import fk, STAGING

rng = np.random.default_rng(1)

def make_T(rotvec_deg, t):
    T = np.eye(4)
    T[:3, :3] = R.from_rotvec(np.radians(rotvec_deg)).as_matrix()
    T[:3, 3] = t
    return T

def inv(T):
    Ti = np.eye(4)
    Ti[:3, :3] = T[:3, :3].T
    Ti[:3, 3] = -T[:3, :3].T @ T[:3, 3]
    return Ti

# ---- The truth we pretend not to know ----
# Overhead camera: 450 mm above the base, 180 mm forward, looking straight down (x-axis flip)
T_base_cam_true = make_T([180, 0, 0], [180, 0, 450])
# ArUco marker taped to the gripper: 40 mm past the flange, turned 15 degrees
T_grip_marker_true = make_T([0, 0, 15], [0, 0, 40])

def collect(n, noise_mm=1.0, noise_deg=0.3):
    """Move the arm to n poses near staging; the camera reports where it sees the marker."""
    grip, seen = [], []
    for _ in range(n):
        q = STAGING + rng.uniform([-25, -15, -15, -20, -25, -40], [25, 15, 15, 20, 25, 40])
        T_base_grip, _ = fk(q)                       # the arm reports this (get_coords)
        T_cam_marker = inv(T_base_cam_true) @ T_base_grip @ T_grip_marker_true
        T_cam_marker = T_cam_marker @ make_T(rng.normal(0, noise_deg, 3), rng.normal(0, noise_mm, 3))
        grip.append(T_base_grip); seen.append(T_cam_marker)
    return grip, seen

def solve(grip, seen, method):
    """Eye-to-hand trick: give OpenCV base-to-gripper (the INVERSE of the arm's pose).
    It then returns camera-to-base instead of camera-to-gripper."""
    g_inv = [inv(T) for T in grip]
    R_c, t_c = cv2.calibrateHandEye(
        [T[:3, :3] for T in g_inv], [T[:3, 3] for T in g_inv],
        [T[:3, :3] for T in seen], [T[:3, 3] for T in seen], method=method)
    T = np.eye(4); T[:3, :3] = R_c; T[:3, 3] = t_c.ravel()
    return T

def errors(T_est):
    t_err = np.linalg.norm(T_est[:3, 3] - T_base_cam_true[:3, 3])
    r_err = np.degrees(R.from_matrix(T_est[:3, :3].T @ T_base_cam_true[:3, :3]).magnitude())
    return t_err, r_err

# 1. One calibration with 15 poses, every OpenCV method
grip, seen = collect(15)
methods = {"Tsai": cv2.CALIB_HAND_EYE_TSAI, "Park": cv2.CALIB_HAND_EYE_PARK,
           "Horaud": cv2.CALIB_HAND_EYE_HORAUD, "Andreff": cv2.CALIB_HAND_EYE_ANDREFF,
           "Daniilidis": cv2.CALIB_HAND_EYE_DANIILIDIS}
print("15 poses, 1 mm and 0.3 degree noise on each marker reading:")
for name, m in methods.items():
    t_e, r_e = errors(solve(grip, seen, m))
    print("   %-10s camera position error %5.2f mm, rotation error %.3f deg" % (name, t_e, r_e))

# 2. How many poses are enough? 20 repeats per count, Park method
counts = [4, 6, 8, 10, 15, 20, 30]
median_err = []
for n in counts:
    errs = [errors(solve(*collect(n), cv2.CALIB_HAND_EYE_PARK))[0] for _ in range(20)]
    median_err.append(np.median(errs))
    print("   %2d poses: median position error %.2f mm" % (n, median_err[-1]))

plt.figure(figsize=(5.5, 4))
plt.plot(counts, median_err, "o-")
plt.xlabel("number of arm poses"); plt.ylabel("median camera position error (mm)")
plt.title("Overhead camera calibration: more poses, less error")
plt.grid(alpha=0.3)
plt.savefig("fig-15-02-handeye-poses.png", dpi=300, bbox_inches="tight")
plt.show()