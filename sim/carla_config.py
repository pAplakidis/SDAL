import math


IMG_WIDTH = 1164
IMG_HEIGHT = 874

# EON-like intrinsics: 910 px focal length at 1164 px image width.
CAMERA_FOCAL_LENGTH_PX = 910.0
CAMERA_FOV_DEG = 2.0 * math.degrees(
  math.atan(IMG_WIDTH / (2.0 * CAMERA_FOCAL_LENGTH_PX))
)
CAMERA_MOUNT_XYZ_M = (0.4, 0.0, 1.6)
CAMERA_MOUNT_RPY_DEG = (0.0, -4.0, 0.0)

FPS = 20
FIXED_DELTA_SECONDS = 1.0 / FPS

REC_TIME = 60

N_VEHICLES = 100
N_PEDESTRIANS = 100
TRAFFIC_SPAWN_FRACTION = 0.35
CAMERA_YAWS_DEG = {"front": 0.0, "left": -45.0, "right": 45.0}
