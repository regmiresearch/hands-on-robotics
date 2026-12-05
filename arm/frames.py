import numpy as np

def trans(x, y, z):
    """Move by (x, y, z) metres."""
    T = np.eye(4)
    T[:3, 3] = [x, y, z]
    return T

def rot_z(theta):
    """Turn by theta radians about the z axis."""
    c, s = np.cos(theta), np.sin(theta)
    T = np.eye(4)
    T[:2, :2] = [[c, -s], [s, c]]
    return T

# how the gripper sits in the base frame: 30 cm forward, 20 cm up, turned 90 degrees
T_base_gripper = trans(0.30, 0.0, 0.20) @ rot_z(np.pi / 2)

# how the camera sits on the gripper: 10 cm above it
T_gripper_camera = trans(0.0, 0.0, 0.10)

# an object the camera sees, in the camera's frame (2 cm right, 13 cm ahead)
p_camera = np.array([0.02, 0.0, 0.13, 1.0])

# chain the frames: camera -> gripper -> base
p_base = T_base_gripper @ T_gripper_camera @ p_camera
print("object in base frame (m):", np.round(p_base[:3], 3))

# the same chain in the wrong order gives a different answer
wrong = T_gripper_camera @ T_base_gripper @ p_camera
print("wrong order (m):          ", np.round(wrong[:3], 3))