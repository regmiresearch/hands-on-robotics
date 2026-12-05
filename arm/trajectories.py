import numpy as np
import matplotlib.pyplot as plt
from mycobot_kin import fk, ik_down, STAGING

READY = np.array([0.61, 45.87, -92.37, -41.3, 2.02, 9.58])   # AiKit crouched "init" pose

def cubic(q0, qf, T, t):
    """Cubic time scaling: starts and ends at rest. s goes 0 -> 1."""
    s = np.clip(t / T, 0, 1)
    return q0 + (qf - q0) * (3 * s**2 - 2 * s**3)

def gripper_path(joint_path):
    return np.array([fk(q)[0][:3, 3] for q in joint_path])

t = np.linspace(0, 3.0, 61)          # a 3-second move, 61 samples

# --- Part A: a joint-1 swing sweeps an arc with EVERY part of the arm ---
# Joint 1 from 47 to 0 degrees, like quick_move.py on Dec 1. The arm's other joints that day
# were not logged, so this uses the AiKit crouched pose as an example, not a reconstruction.
start = READY.copy(); start[0] = 47.0
end = READY.copy();   end[0] = 0.0
swing = np.array([cubic(start, end, 3.0, ti) for ti in t])
p_swing = gripper_path(swing)
_, parts = fk(start)                       # origins of every frame along the arm
radii = np.hypot(parts[:, 0], parts[:, 1])
print("A. joint-1 swing of 47 degrees from the crouched pose")
for name, r, z in zip(["base", "shoulder", "joint 2", "elbow", "wrist 1", "wrist 2", "flange"],
                      radii, parts[:, 2]):
    print("   %-8s  %4.0f mm from the base axis, %4.0f mm high, sweeps %4.0f mm of arc"
          % (name, r, z, r * np.radians(47)))

# --- Part B: staging to a second point, joint-space vs Cartesian ---
p0 = fk(STAGING)[0][:3, 3]
p1 = np.array([60.0, 180.0, p0[2]])              # a point 200 mm away at the same height
q1, ok = ik_down(p1, STAGING)
print("B. IK for the second point:", ok)

joint_move = np.array([cubic(STAGING, q1, 3.0, ti) for ti in t])
p_joint = gripper_path(joint_move)

p_cart, q = [], STAGING.copy()
for ti in t:
    target = p0 + (p1 - p0) * (3 * (ti / 3.0)**2 - 2 * (ti / 3.0)**3)   # same timing, straight line
    q, _ = ik_down(target, q)                                           # last answer seeds the next
    p_cart.append(fk(q)[0][:3, 3])
p_cart = np.array(p_cart)

def off_line(p):    # largest distance from the straight line p0 -> p1
    d = (p1 - p0) / np.linalg.norm(p1 - p0)
    v = p - p0
    return np.max(np.linalg.norm(v - np.outer(v @ d, d), axis=1))

print("   joint-space move: strays up to %.0f mm from the straight line, height %.0f to %.0f mm"
      % (off_line(p_joint), p_joint[:, 2].min(), p_joint[:, 2].max()))
print("   Cartesian move:   strays up to %.1f mm from the straight line" % off_line(p_cart))

# --- Figure for Chapter 13 ---
fig, ax = plt.subplots(1, 3, figsize=(13, 4))
for k in range(6):
    ax[0].plot(t, joint_move[:, k], label=f"joint {k + 1}")
ax[0].set_xlabel("time (s)"); ax[0].set_ylabel("angle (deg)")
ax[0].set_title("Cubic time scaling, staging to point"); ax[0].legend(fontsize=8)

ax[1].plot(p_joint[:, 0], p_joint[:, 1], "b-", label="joint-space move")
ax[1].plot(p_cart[:, 0], p_cart[:, 1], "g--", label="Cartesian move")
ax[1].plot(0, 0, "ks", label="robot base")
ax[1].set_aspect("equal"); ax[1].set_xlabel("x (mm)"); ax[1].set_ylabel("y (mm)")
ax[1].set_title("Gripper path seen from above"); ax[1].legend(fontsize=8)

ax[2].plot(p_swing[:, 0], p_swing[:, 1], "r-", linewidth=2, label="flange path, joint-1 swing")
ax[2].plot(0, 0, "ks", label="robot base")
ax[2].set_aspect("equal"); ax[2].set_xlabel("x (mm)"); ax[2].set_ylabel("y (mm)")
ax[2].set_title("A base swing sweeps an arc"); ax[2].legend(fontsize=8)
plt.tight_layout()
plt.savefig("fig-13-01-trajectories.png", dpi=300, bbox_inches="tight")
plt.show()