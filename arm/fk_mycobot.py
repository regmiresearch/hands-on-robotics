import numpy as np
import matplotlib.pyplot as plt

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

# myCobot 280, modified DH (Craig). Lengths in mm.
# Recalled from Elephant Robotics documentation; this lab checks it against the real arm.
#      alpha(i-1)   a(i-1)   d(i)     theta offset(i)
DH = [(0.0,         0.0,    131.22,  0.0),
      (np.pi / 2,   0.0,    0.0,    -np.pi / 2),
      (0.0,        -110.4,  0.0,     0.0),
      (0.0,        -96.0,   63.4,   -np.pi / 2),
      (np.pi / 2,   0.0,    75.05,   np.pi / 2),
      (-np.pi / 2,  0.0,    45.6,    0.0)]

def fk(q_deg):
    T = np.eye(4)
    origins = [T[:3, 3].copy()]
    for (alpha, a, d, offset), q in zip(DH, np.radians(q_deg)):
        T = T @ rot_x(alpha) @ trans_x(a) @ rot_z(q + offset) @ trans_z(d)
        origins.append(T[:3, 3].copy())
    return T, np.array(origins)

poses = {
    "staging": ([18.63, 5.39, -83.49, -10.37, -0.08, -13.44], [173, -12, 219]),  # measured Dec 1
    "zero":    ([0.87, -0.61, 0.0, -0.79, 0.0, -0.87], None),                     # measure next lab visit
}

for name, (q, measured) in poses.items():
    T, _ = fk(q)
    p = T[:3, 3]
    line = f"{name:8s} predicted (mm): {np.round(p, 1)}"
    if measured is not None:
        line += f"   measured: {measured}   distance: {np.linalg.norm(p - np.array(measured)):.1f} mm"
    print(line)

fig = plt.figure(figsize=(9, 4.5))
for i, name in enumerate(poses):
    _, pts = fk(poses[name][0])
    ax = fig.add_subplot(1, 2, i + 1, projection="3d")
    ax.plot(pts[:, 0], pts[:, 1], pts[:, 2], "-o", linewidth=2, markersize=4)
    ax.set_title(f"{name} pose")
    ax.set_xlabel("x (mm)"); ax.set_ylabel("y (mm)"); ax.set_zlabel("z (mm)")
    ax.set_xlim(-250, 250); ax.set_ylim(-250, 250); ax.set_zlim(0, 450)
    ax.set_box_aspect((1, 1, 0.9))
plt.tight_layout()
plt.savefig("fig-11-02-fk-stick-model.png", dpi=300, bbox_inches="tight")
plt.show()