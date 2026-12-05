import numpy as np
import matplotlib.pyplot as plt
from mycobot_kin import fk, fk_tool, ik_down, STAGING

# 1. Where are the fingertips at staging, for a few possible gripper lengths?
print("Fingertips at staging (gripper pointing down):")
for L in [0, 60, 100]:
    print("   gripper length %3d mm -> fingertips at %s mm" % (L, np.round(fk_tool(STAGING, L), 1)))

# 2. How far out can the flange reach, gripper down, at each height?
heading = np.radians(-30)                 # search along one direction from the base
direction = np.array([np.cos(heading), np.sin(heading), 0.0])
heights = np.arange(80, 361, 20)
max_reach = []
for z in heights:
    q = STAGING.copy(); q[0] = np.degrees(heading)
    best = np.nan
    for r in np.arange(100, 330, 5):      # walk outward from 100 mm (inside is a dead zone)
        q_new, ok = ik_down(direction * r + [0, 0, z], q)
        if ok:
            q, best = q_new, r            # warm start: last answer seeds the next point
        elif not np.isnan(best):
            break                         # reachable before, not now: this is the edge
    max_reach.append(best)
    print("   flange height %3d mm: reach out to %s mm" % (z, best))

# 3. Figure: reach against height, with the fingertip height for a 100 mm gripper
plt.figure(figsize=(6, 4.5))
plt.plot(max_reach, heights, "o-", label="flange")
plt.plot(max_reach, heights - 100, "s--", label="fingertips, 100 mm gripper (example)")
plt.axhline(219, color="gray", linestyle=":", label="staging height (flange)")
plt.xlabel("farthest reach from base axis (mm)"); plt.ylabel("height (mm)")
plt.title("Lower means farther: reach with gripper pointing down")
plt.legend(fontsize=8)
plt.savefig("fig-12-02-reach-vs-height.png", dpi=300, bbox_inches="tight")
plt.show()