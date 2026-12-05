import numpy as np
import matplotlib.pyplot as plt
from mycobot_kin import fk, ik_down, STAGING

Z_TRAVEL = 219.0      # travel height in mm (the staging height)

# 1. Check the IK on a known answer: start from all zeros, ask for the staging position
T_st, _ = fk(STAGING)
q_sol, ok = ik_down(T_st[:3, 3], np.zeros(6))
print("IK found staging position:", ok)
print("  logged staging angles:", STAGING)
print("  IK solution angles:   ", np.round(q_sol, 1))

# 2. Which (x, y) can the gripper reach, pointing down, at travel height?
xs = np.arange(-300, 301, 20)
ys = np.arange(-300, 301, 20)
reach = np.zeros((len(ys), len(xs)), dtype=bool)
for i, y in enumerate(ys):
    for j, x in enumerate(xs):
        seed = STAGING.copy()
        seed[0] = np.degrees(np.arctan2(y, x))   # turn the base toward the target first
        reach[i, j] = ik_down(np.array([x, y, Z_TRAVEL]), seed)[1]

X, Y = np.meshgrid(xs, ys)
r = np.hypot(X, Y)[reach]
print("reachable grid points:", int(reach.sum()), "of", reach.size)
print("reach at travel height: %.0f to %.0f mm from the base axis" % (r.min(), r.max()))

plt.figure(figsize=(5.5, 5))
plt.pcolormesh(xs, ys, reach, cmap="Greens", shading="nearest", alpha=0.6)
plt.plot(0, 0, "ks", label="robot base")
plt.plot(T_st[0, 3], T_st[1, 3], "r*", markersize=12, label="staging (over Bin D)")
plt.gca().set_aspect("equal")
plt.xlabel("x (mm)"); plt.ylabel("y (mm)")
plt.title(f"Reachable with gripper down at z = {Z_TRAVEL:.0f} mm")
plt.legend(loc="lower left")
plt.savefig("fig-12-01-workspace-travel-height.png", dpi=300, bbox_inches="tight")
plt.show()