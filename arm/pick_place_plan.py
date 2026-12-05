import json
import os
import numpy as np
import matplotlib.pyplot as plt
from mycobot_kin import fk, fk_tool, ik_down, STAGING

np.set_printoptions(suppress=True)     # print 3.79 instead of 3.790e+00

# ---- Settings. Every value marked MEASURE is a placeholder until measured at the lab ----
GRIPPER_LEN = 100.0    # mm, flange face to fingertip centre             (MEASURE)
TABLE_Z     = 0.0      # mm, table surface in the robot base frame        (MEASURE)
BLOCK_H     = 30.0     # mm, block height                                 (MEASURE)
TRAVEL_TIP  = 120.0    # mm above the table: fingertips travel at this height
PICK_XY     = (180.0, 60.0)    # block position in the camera zone         (MEASURE)
BIN_XY      = (130.0, -150) #(130.0, -150.0)  # centre of the target bin                  (MEASURE)

grip_z  = TABLE_Z + BLOCK_H / 2           # close the fingers at the block's middle
drop_z  = TABLE_Z + BLOCK_H + 40          # open the fingers 40 mm above the bin floor
above_z = TABLE_Z + TRAVEL_TIP

# ---- The plan: a list of (name, fingertip target, how to move there, gripper action) ----
steps = [
    ("above_pick", (*PICK_XY, above_z), "joint",     None),
    ("at_pick",    (*PICK_XY, grip_z),  "cartesian", "close"),
    ("lift",       (*PICK_XY, above_z), "cartesian", None),
    ("above_bin",  (*BIN_XY,  above_z), "joint",     None),
    ("at_drop",    (*BIN_XY,  drop_z),  "cartesian", "open"),
    ("leave_bin",  (*BIN_XY,  above_z), "cartesian", None),
]

def flange_target(tip):
    """Gripper points down, so the flange sits GRIPPER_LEN straight above the fingertips."""
    return np.array(tip) + [0, 0, GRIPPER_LEN]

q = STAGING.copy()
plan, path_tips, problems = [{"name": "staging", "angles": STAGING.tolist()}], [], []
for name, tip, mode, action in steps:
    q_prev = q.copy()
    q, ok = ik_down(flange_target(tip), q)
    if not ok:
        problems.append(f"{name}: no IK solution (out of reach with gripper down)")
    if mode == "cartesian":                   # check every point along the straight segment
        start = fk_tool(q_prev, GRIPPER_LEN)
        qs = q_prev.copy()
        for s in np.linspace(0, 1, 11)[1:]:
            qs, ok_s = ik_down(flange_target(start + s * (np.array(tip) - start)), qs)
            path_tips.append(fk_tool(qs, GRIPPER_LEN))
            if not ok_s:
                problems.append(f"{name}: straight segment leaves the workspace at {s:.0%}")
                break
    else:                                     # joint move: sample the curved path it will take
        for s in np.linspace(0, 1, 11)[1:]:
            qs = q_prev + (q - q_prev) * (3 * s**2 - 2 * s**3)
            path_tips.append(fk_tool(qs, GRIPPER_LEN))
    tip_now = fk_tool(q, GRIPPER_LEN)
    plan.append({"name": name, "angles": np.round(q, 2).tolist(), "mode": mode, "gripper": action,
                 "tip_mm": np.round(tip_now, 1).tolist()})
    print(f"{name:11s} {mode:9s} tip {np.round(tip_now, 1)}  angles {np.round(q, 1)}"
          + (f"  gripper: {action}" if action else ""))

path_tips = np.array(path_tips)
low = path_tips[:, 2].min() - TABLE_Z
print("\nlowest fingertip point on the whole path: %.0f mm above the table" % low)
print("problems:", problems if problems else "none")

if problems:
    if os.path.exists("pick_plan.json"):
        os.remove("pick_plan.json")      # never leave an old plan behind to be run by mistake
    print("PLAN NOT SAVED: fix the problems above first. The arm never gets an unsafe plan.")
else:
    json.dump({"gripper_len_mm": GRIPPER_LEN, "steps": plan}, open("pick_plan.json", "w"), indent=2)
    print("plan saved to pick_plan.json")

# ---- Figure for Chapter 14: the plan from above and from the side ----
fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
ax[0].plot(path_tips[:, 0], path_tips[:, 1], "b-")
ax[0].plot(*PICK_XY, "go", markersize=10, label="block")
ax[0].plot(*BIN_XY, "rs", markersize=10, label="bin")
ax[0].plot(0, 0, "ks", label="robot base")
ax[0].set_aspect("equal"); ax[0].set_xlabel("x (mm)"); ax[0].set_ylabel("y (mm)")
ax[0].set_title("Fingertip path from above"); ax[0].legend(fontsize=8)
ax[1].plot(np.arange(len(path_tips)), path_tips[:, 2] - TABLE_Z, "b.-")
ax[1].axhline(0, color="k", linewidth=1); ax[1].axhline(BLOCK_H, color="g", linestyle=":", label="block top")
ax[1].set_xlabel("sample along the plan"); ax[1].set_ylabel("fingertip height above table (mm)")
ax[1].set_title("Fingertip height through the pick"); ax[1].legend(fontsize=8)
plt.tight_layout()
plt.savefig("fig-14-01-pick-place-plan.png", dpi=300, bbox_inches="tight")
plt.show()