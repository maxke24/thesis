# pyright: reportAttributeAccessIssue=false
import os
import time
import math
import random
from contextlib import suppress
from typing import Tuple, Union

import numpy as np
from PIL import Image
import carla

# =======================
# --- Configuration -----
# =======================
PARENT_DIR = 'simulations'
RUN_COUNT = 25
FRAMES_PER_RUN = 600
IMAGE_SIZE_X, IMAGE_SIZE_Y = 800, 600
CAMERA_FOV = 90.0
SAFE_SPAWN_MIN_DIST = 6.0
EXTRA_CAR_IDS = range(3, 11)  # spawn extra cars with IDs 3..10
CLIENT_HOST, CLIENT_PORT, CLIENT_TIMEOUT = 'localhost', 2000, 10.0
SYNCHRONOUS_FIXED_DELTA = 0.05  # 20 ticks per second
DRAW_BBOXES = False  # Toggle simple point drawing at projected center
PROJ_DEBUG = False   # Enable debug for failed projections

# =======================
# --- Carla Setup -------
# =======================
client = carla.Client(CLIENT_HOST, CLIENT_PORT)
client.set_timeout(CLIENT_TIMEOUT)
world = client.get_world()
spectator = world.get_spectator()
carla_map = world.get_map()
blueprint_library = world.get_blueprint_library()

allowed_makes = [
    'audi','citroen','chevrolet','dodge','jeep','mercedes','lincoln',
    'mini','seat','volkswagen','tesla','nissan','ford','bmw'
]
allowed_vehicles = [
    bp for bp in blueprint_library.filter('vehicle.*')
    if any(make in bp.id for make in allowed_makes)
]

# =======================
# --- Utility Functions -
# =======================
def contains_make(bp_id: str) -> bool:
    return any(m in bp_id.lower() for m in allowed_makes)

def intrinsics_from_fov(width: int, height: int, fov_deg: float):
    fx = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    fy = fx  # square pixels assumption
    cx, cy = width / 2.0, height / 2.0
    return fx, fy, cx, cy

def carla_image_to_pil(carla_image):
    """Convert Carla image (BGRA) to PIL RGB."""
    array = np.frombuffer(carla_image.raw_data, dtype=np.uint8)
    array = array.reshape((carla_image.height, carla_image.width, 4))
    rgb = array[:, :, :3][:, :, ::-1]
    return Image.fromarray(rgb)

def clear_vehicles(world):
    for a in world.get_actors().filter('vehicle.*'):
        with suppress(Exception):
            a.destroy()

# =======================
# --- Camera Projection -
# =======================
def world_point_to_image(
    point, spectator, image_width: int, image_height: int,
    fov_deg: float = CAMERA_FOV, near_plane: float = 0.05
) -> Tuple[str, Union[Tuple[int, int], str]]:
    """Project a world point into spectator camera pixel coordinates."""
    tf = spectator.get_transform()
    cam_loc = tf.location
    forward, right, up = tf.get_forward_vector(), tf.get_right_vector(), tf.get_up_vector()

    dx, dy, dz = point.x - cam_loc.x, point.y - cam_loc.y, point.z - cam_loc.z
    X_cam = dx * right.x + dy * right.y + dz * right.z
    Y_cam = dx * up.x + dy * up.y + dz * up.z
    Z_cam = dx * forward.x + dy * forward.y + dz * forward.z

    if Z_cam <= 0:
        return 'behind', f'point has non-positive depth (Z_cam={Z_cam:.4f})'
    if Z_cam < near_plane:
        return 'too_close', f'point closer than near plane (Z_cam={Z_cam:.4f})'

    fx, fy, cx, cy = intrinsics_from_fov(image_width, image_height, fov_deg)
    half_fov_h = math.radians(fov_deg) / 2.0
    aspect = image_width / image_height
    half_fov_v = math.atan(math.tan(half_fov_h) / aspect)

    ang_x, ang_y = math.atan2(X_cam, Z_cam), math.atan2(Y_cam, Z_cam)
    if abs(ang_x) > half_fov_h or abs(ang_y) > half_fov_v:
        return 'out_of_fov', 'angles outside frustum'

    u = (fx * (X_cam / Z_cam)) + cx
    v = cy - (fy * (Y_cam / Z_cam))
    if not (0 <= u < image_width and 0 <= v < image_height):
        return 'out_of_image', 'pixel outside image bounds'

    return 'valid', (int(round(u)), int(round(v)))

# =======================
# --- Vehicle Helpers ---
# =======================
def control_pure_pursuit(vehicle_transform, waypoint_transform, max_steer, wheelbase):
    """Simple pure pursuit steering control."""
    dx = waypoint_transform.location.x - vehicle_transform.location.x
    dy = waypoint_transform.location.y - vehicle_transform.location.y
    angle_to_waypoint = math.atan2(dy, dx)
    vehicle_yaw = vehicle_transform.rotation.yaw * (math.pi / 180.0)
    steer = angle_to_waypoint - vehicle_yaw
    steer = (steer + math.pi) % (2 * math.pi) - math.pi
    return max(-max_steer, min(max_steer, steer))

def get_safe_spawn_point(spawn_points, existing_actors, min_dist=SAFE_SPAWN_MIN_DIST):
    random.shuffle(spawn_points)
    for p in spawn_points:
        ok = True
        for a in existing_actors:
            try:
                if not a.is_alive:
                    continue
                if p.location.distance(a.get_location()) <= min_dist:
                    ok = False
                    break
            except Exception:
                continue
        if ok:
            return p
    return None

def try_spawn_actor(world, blueprint, spawn_points, spawned_actors, max_retries=6):
    for _ in range(max_retries):
        safe_point = get_safe_spawn_point(spawn_points, spawned_actors)
        if not safe_point:
            return None
        actor = world.try_spawn_actor(blueprint, safe_point)
        if actor:
            return actor
    return None

# =======================
# --- Lane Markings -----
# =======================
def line_from_two_points(p1, p2):
    """Return line coefficients A,B,C from two points."""
    (x1, y1), (x2, y2) = p1, p2
    A, B, C = y1 - y2, x2 - x1, x1 * y2 - x2 * y1
    return (A, B, C)

def get_road_lane_markings(wp):
    """Project lane markings into spectator image and return line coefficients."""
    loc1 = wp.transform.location
    loc1.y += (-1 * wp.lane_id * wp.lane_width/2)
    wp_next = wp.next(10)[-1]
    loc2 = wp_next.transform.location
    loc2.y += (-1 * wp_next.lane_id * wp_next.lane_width/2)

    world.debug.draw_line(loc1, loc2, thickness=0.2, color=carla.Color(255,0,0), life_time=5.0)
    status1, result1 = world_point_to_image(loc1, spectator, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)
    status2, result2 = world_point_to_image(loc2, spectator, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)

    if status1 == "valid" and status2 == "valid":
        return line_from_two_points(result1, result2)
    return (float('nan'), float('nan'), float('nan'))

# =======================
# --- Simulation --------
# =======================
def capture_spectator_image(world, save_path, frame_num):
    """Capture an image from the spectator's point of view."""
    transform = spectator.get_transform()
    camera_bp = world.get_blueprint_library().find('sensor.camera.rgb')
    camera_bp.set_attribute('image_size_x', str(IMAGE_SIZE_X))
    camera_bp.set_attribute('image_size_y', str(IMAGE_SIZE_Y))
    camera_bp.set_attribute('fov', str(CAMERA_FOV))

    camera = world.spawn_actor(camera_bp, transform)
    camera.listen(lambda img: img.save_to_disk(os.path.join(save_path, f'image_{frame_num:04d}.png')))
    time.sleep(0.1)
    camera.stop()
    camera.destroy()

def simulation(save_path, spawn_transform, run, vehicle_blueprints, spawn_points):
    """Run one simulation episode."""
    waypoint1 = world.get_map().get_waypoint(carla.Location(x=49.977486, y=-64.417389, z=2.5))
    if random.choice([True, False]):
        violation, waypoint2 = 0, world.get_map().get_waypoint(carla.Location(x=9.932357, y=-64.901031, z=0))
    else:
        violation, waypoint2 = 1, world.get_map().get_waypoint(carla.Location(x=9.932357, y=-61.901031, z=0))
    waypoint3 = world.get_map().get_waypoint(carla.Location(x=-20.018469, y=-64.978981, z=0))
    curvy_waypoints = [waypoint1, waypoint2, waypoint3]

    vehicle_bp = random.choice(allowed_vehicles)
    spawned, actor_ids_and_objs = [], []
    vehicle = world.spawn_actor(vehicle_bp, spawn_transform)
    spawned.append(vehicle)

    current_wp = carla_map.get_waypoint(spawn_transform.location)
    a, b, c = get_road_lane_markings(current_wp)

    # spawn extra cars
    for cid in EXTRA_CAR_IDS:
        bp = random.choice(vehicle_blueprints)
        extra = try_spawn_actor(world, bp, spawn_points, spawned)
        if extra:
            spawned.append(extra)
            actor_ids_and_objs.append((cid, extra))
            with suppress(Exception):
                extra.set_autopilot(True)

    if str(current_wp.left_lane_marking.lane_change) == 'NONE':
        print("Lane change is not allowed on the left lane marking.")

    current_index, threshold_distance, frame_num = 0, 2.0, 0
    os.makedirs(save_path, exist_ok=True)

    with open(f'{save_path}/label.txt', 'w') as f:
        f.write(str(violation))
    with open(f'simulations/facts_{run}.lp', 'w', buffering=1) as facts_file:
        facts_file.write(f"line({run}, {a}, {b}, {c}).\n")
        while current_index < len(curvy_waypoints):
            target_wp = curvy_waypoints[current_index]
            vehicle_transform = vehicle.get_transform()
            vehicle_loc = vehicle_transform.location
            status, result = world_point_to_image(vehicle_loc, spectator, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)
            if status == "valid":
                u, v = result
                facts_file.write(f"pos({run},{frame_num},1,{u},{v}).\n")

            distance = vehicle_loc.distance(target_wp.transform.location)
            if distance < threshold_distance:
                capture_spectator_image(world, save_path, current_index)
                current_index += 1
                if current_index >= len(curvy_waypoints):
                    print("Reached final waypoint.")
                    break
                continue

            steer = control_pure_pursuit(vehicle_transform, target_wp.transform, max_steer=0.5, wheelbase=2.5)
            vehicle.apply_control(carla.VehicleControl(throttle=0.60, steer=steer))
            frame_num += 1
            time.sleep(0.1)

    vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))
    print("Vehicle stopped.")

# =======================
# --- Main Loop ---------
# =======================
spawn_rotation = carla.Rotation(pitch=0, yaw=180, roll=0)
spawn_transform = carla.Transform(carla.Location(x=49.977486, y=-64.417389, z=1), spawn_rotation)
clear_vehicles(world)
spectator.set_transform(carla.Transform(carla.Location(x=9.932357, y=-61.901031, z=40),
                                        carla.Rotation(pitch=-90, yaw=90, roll=0)))
vehicle_blueprints = [bp for bp in blueprint_library.filter('vehicle.*') if contains_make(bp.id)]
all_spawn_points = carla_map.get_spawn_points()

for i in range(RUN_COUNT):
    sim_dir = os.path.join(PARENT_DIR, f'simulation_{i}')
    os.makedirs(sim_dir, exist_ok=True)
    simulation(sim_dir, spawn_transform, i, vehicle_blueprints, all_spawn_points)
    clear_vehicles(world)
