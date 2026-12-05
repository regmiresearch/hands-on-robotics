"""myCobot 280 kinematic model, shared by every arm lesson (M11 onward)."""
import numpy as np

def rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0, 0], [0, c, -s, 0], [0, s, c, 0], [0, 0, 0, 1]])

def rot_z(t):
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0, 0], [s, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])

def trans_x(a):
    T = np.eye(4); T[0, 3] = a; return T

def trans_z(d):
    T = np.eye(4); T[2, 3] = d; return T

# Modified DH (Craig), mm. Recalled from Elephant Robotics docs; checked to 3.6 mm at staging.
#      alpha(i-1)   a(i-1)   d(i)     theta offset(i)
DH = [(0.0,         0.0,    131.22,  0.0),
      (np.pi / 2,   0.0,    0.0,    -np.pi / 2),
      (0.0,        -110.4,  0.0,     0.0),
      (0.0,        -96.0,   63.4,   -np.pi / 2),
      (np.pi / 2,   0.0,    75.05,   np.pi / 2),
      (-np.pi / 2,  0.0,    45.6,    0.0)]

STAGING = np.array([18.63, 5.39, -83.49, -10.37, -0.08, -13.44])
LIMIT_DEG = 165.0

def fk(q_deg):
    """Gripper flange pose (4x4) and the origin of every frame, for joint angles in degrees."""
    T = np.eye(4)
    origins = [T[:3, 3].copy()]
    for (alpha, a, d, offset), q in zip(DH, np.radians(q_deg)):
        T = T @ rot_x(alpha) @ trans_x(a) @ rot_z(q + offset) @ trans_z(d)
        origins.append(T[:3, 3].copy())
    return T, np.array(origins)

def down_error(q_deg, target):
    """6 numbers: position error (mm), and how far the gripper is from pointing straight down."""
    T, _ = fk(q_deg)
    e_pos = target - T[:3, 3]
    e_dir = np.cross(T[:3, 2], [0, 0, -1]) * 100   # zero when the tool z-axis points down
    return np.concatenate([e_pos, e_dir])

def ik_down(target, q0, iters=150, lam=1.0):
    """Damped least squares IK for 'gripper down at target'. Returns (angles, success)."""
    q = np.array(q0, dtype=float)
    for _ in range(iters):
        e = down_error(q, target)
        if np.linalg.norm(e[:3]) < 1.0 and np.linalg.norm(e[3:]) < 2.0:
            return q, True
        J = np.zeros((6, 6))
        for k in range(6):                     # numerical Jacobian: nudge each joint 0.1 degree
            dq = np.zeros(6); dq[k] = 0.1
            J[:, k] = (down_error(q + dq, target) - e) / -0.1
        step = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(6), e)
        q = np.clip(q + step, -LIMIT_DEG, LIMIT_DEG)
    return q, False




# ---- Tool transform (M13b): from the flange to the gripper fingertips ----
def tool_T(length_mm):
    """Fingertips sit length_mm along the flange's z-axis (straight out of the flange)."""
    return trans_z(length_mm)

def fk_tool(q_deg, length_mm):
    """Fingertip position for joint angles q_deg and a gripper of the given length."""
    T, _ = fk(q_deg)
    return (T @ tool_T(length_mm))[:3, 3]