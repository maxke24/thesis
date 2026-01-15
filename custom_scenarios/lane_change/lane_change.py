# pyright: reportAttributeAccessIssue=false

import time
import os
import math
import random
import logging
from contextlib import suppress
import queue as _queue
import numpy as np
from PIL import Image, ImageDraw
from itertools import combinations
import carla
from typing import Tuple, Union

EXTRA_CAR_IDS = range(3, 11) 
SAFE_SPAWN_MIN_DIST = 6.0

PARENT_DIR = 'simulations'
RUN_COUNT = 25
FRAMES_PER_RUN = 600
IMAGE_SIZE_X = 800
IMAGE_SIZE_Y = 600
CAMERA_FOV = 90.0
SAFE_SPAWN_MIN_DIST = 6.0
EXTRA_CAR_IDS = range(3, 11)  # spawn 3..7 as extra cars
CLIENT_HOST = 'localhost'
CLIENT_PORT = 2000
CLIENT_TIMEOUT = 10.0
SYNCHRONOUS_FIXED_DELTA = 0.05  # seconds per tick -> 20 ticks per second

# Toggle simple point drawing (yellow square) at the projected center
DRAW_BBOXES = False

# Enable debug facts for failed projections
PROJ_DEBUG = False

header = ['run', 'frame', 'x', 'y', 'line_x1', 'line_x2', 'line_y1', 'line_y2', 'violation']
data = []
parent_dir = 'simulations'
if not os.path.exists(parent_dir):
    os.makedirs(parent_dir)

def control_pure_pursuit(vehicle_transform, waypoint_transform, max_steer, wheelbase):
    vehicle_location = vehicle_transform.location
    waypoint_location = waypoint_transform.location

    dx = waypoint_location.x - vehicle_location.x
    dy = waypoint_location.y - vehicle_location.y
    angle_to_waypoint = math.atan2(dy, dx)

    vehicle_yaw = vehicle_transform.rotation.yaw * (math.pi / 180.0)
    steer = angle_to_waypoint - vehicle_yaw
    steer = (steer + math.pi) % (2 * math.pi) - math.pi
    steer = max(-max_steer, min(max_steer, steer))

    return steer

client = carla.Client('localhost', 2000)
client.set_timeout(10.0)
world = client.get_world()
spectator = world.get_spectator()
carla_map = world.get_map()
blueprint_library = world.get_blueprint_library()

allowed_makes = [
    'audi',
    'citroen',
    'chevrolet',
    'dodge',
    'jeep',
    'mercedes',
    'lincoln',
    'mini',
    'seat',
    'volkswagen',
    'tesla',
    'nissan',
    'ford',
    'bmw'
]

blueprint_library = world.get_blueprint_library().filter('vehicle.*')

allowed_vehicles = [
    bp for bp in blueprint_library
    if any(make in bp.id for make in allowed_makes)
]
simulation_data = []

def capture_spectator_image(world, save_path, frame_num):
    # Get spectator camera
    transform = spectator.get_transform()
    
    # Create an RGB camera (you can reuse it if you want)
    blueprint_library = world.get_blueprint_library()
    camera_bp = blueprint_library.find('sensor.camera.rgb')
    camera_bp.set_attribute('image_size_x', '800')
    camera_bp.set_attribute('image_size_y', '600')
    camera_bp.set_attribute('fov', '90')

    # Spawn the camera at the spectator position
    camera = world.spawn_actor(camera_bp, transform)

    # Define callback to save image
    def save_image(image):
        image.save_to_disk(os.path.join(save_path, f'image_{frame_num:04d}.png'))

    camera.listen(save_image)

    # Let the camera capture for a short while
    time.sleep(0.1)

    # Clean up
    camera.stop()
    camera.destroy()

def contains_make(bp_id):
    return any(m in bp_id.lower() for m in allowed_makes)

def get_lane_marking_points_along_lane(start_wp, side='right'):
    points = []

    # Collect waypoints forward along lane (e.g., up to some distance)
    wp = start_wp
    max_distance = 100  # meters ahead, adjust as needed
    distance_covered = 0.0

    offset = wp.lane_width / 2.0
    if side == 'left':
        offset = -offset

    right_vector = wp.transform.get_right_vector()

    last_location = wp.transform.location

    while wp is not None and distance_covered < max_distance:
        right_vector = wp.transform.get_right_vector()
        edge_location = wp.transform.location + offset * right_vector
        points.append(np.array([edge_location.x, edge_location.y, edge_location.z]))

        next_wp = wp.next(1.0)
        if next_wp:
            distance_covered += next_wp[0].transform.location.distance(last_location)
            last_location = next_wp[0].transform.location
            wp = next_wp[0]
        else:
            break

    return points

def clear_vehicles(world):
    for a in world.get_actors().filter('vehicle.*'):
        with suppress(Exception):
            a.destroy()

def try_spawn_actor(world, blueprint, spawn_points, spawned_actors, max_retries=6):
    for _ in range(max_retries):
        safe_point = get_safe_spawn_point(spawn_points, spawned_actors)
        if not safe_point:
            return None
        actor = world.try_spawn_actor(blueprint, safe_point)
        if actor:
            return actor
    return None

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

def debug_projection(point, cam_actor, label="pt"):
    from math import degrees, atan2
    status, result = world_point_to_image(point, cam_actor, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV, near_plane=0.05)

    tf = cam_actor.get_transform()
    f = tf.get_forward_vector(); r = tf.get_right_vector(); u = tf.get_up_vector()
    dx = point.x - tf.location.x
    dy = point.y - tf.location.y
    dz = point.z - tf.location.z

    X_cam = dx * r.x + dy * r.y + dz * r.z
    Y_cam = dx * u.x + dy * u.y + dz * u.z
    Z_cam = dx * f.x + dy * f.y + dz * f.z

    fx, fy, cx, cy = intrinsics_from_fov(IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)
    half_fov_h = math.radians(CAMERA_FOV) / 2.0
    aspect = IMAGE_SIZE_X / IMAGE_SIZE_Y
    half_fov_v = math.atan(math.tan(half_fov_h) / aspect)

    ang_x = degrees(math.atan2(X_cam, Z_cam)) if Z_cam != 0 else float('nan')
    ang_y = degrees(math.atan2(Y_cam, Z_cam)) if Z_cam != 0 else float('nan')

    try:
        u_proj = (fx * (X_cam / Z_cam)) + cx
        v_proj = cy - (fy * (Y_cam / Z_cam))
    except Exception:
        u_proj, v_proj = float('nan'), float('nan')

    print("=== DEBUG PROJ:", label)
    print("  status:", status, "result:", result)
    print(f"  cam tf: loc={tf.location} rot={tf.rotation}")
    print(f"  point: loc={point} dx={dx:.3f} dy={dy:.3f} dz={dz:.3f}")
    print(f"  cam-space: X={X_cam:.3f} Y={Y_cam:.3f} Z={Z_cam:.3f}")
    print(f"  angles (deg): x={ang_x:.2f} y={ang_y:.2f}  half_fov_h={math.degrees(half_fov_h):.2f} half_fov_v={math.degrees(half_fov_v):.2f}")
    print(f"  proj: u={u_proj:.2f} v={v_proj:.2f}  image_size=({IMAGE_SIZE_X},{IMAGE_SIZE_Y})")
    return status, result

# ---------- Persistent Camera ----------
class PersistentCamera:
    def __init__(self, world, parent_transform, size_x=IMAGE_SIZE_X, size_y=IMAGE_SIZE_Y, fov=CAMERA_FOV):
        self.world = world
        self.bp = world.get_blueprint_library().find('sensor.camera.rgb')
        self.bp.set_attribute('image_size_x', str(size_x))
        self.bp.set_attribute('image_size_y', str(size_y))
        self.bp.set_attribute('fov', str(fov))
        self.transform = parent_transform
        self.sensor = None
        self.queue = _queue.Queue()

    def spawn(self):
        if self.sensor:
            return
        # spawn at the requested transform
        self.sensor = self.world.spawn_actor(self.bp, self.transform)
        def _on_image(img):
            try:
                self.queue.put(img)
            except Exception:
                return
            # keep only latest few
            while self.queue.qsize() > 5:
                with suppress(Exception):
                    self.queue.get_nowait()
        self.sensor.listen(_on_image)

    def set_transform(self, transform):
        self.transform = transform
        if self.sensor:
            with suppress(Exception):
                self.sensor.set_transform(transform)

    def pop_latest_image(self):
        latest = None
        while True:
            try:
                latest = self.queue.get_nowait()
            except _queue.Empty:
                break
        return latest

    def destroy(self):
        if self.sensor:
            with suppress(Exception):
                self.sensor.stop()
                self.sensor.destroy()
            self.sensor = None

def _dot(a, b):
    return a.x * b.x + a.y * b.y + a.z * b.z

def intrinsics_from_fov(width: int, height: int, fov_deg: float):
    fx = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    fy = fx  # square pixels assumption
    cx = width / 2.0
    cy = height / 2.0
    return fx, fy, cx, cy

def world_point_to_image(
    point, spectator, image_width: int, image_height: int,
    fov_deg: float = 90.0, near_plane: float = 0.05
) -> Tuple[str, Union[Tuple[int, int], str]]:
    """
    Map a Carla world point to pixel coordinates in the spectator image.

    Returns (status, data):
      - 'valid'      -> data = (u, v)
      - 'behind'     -> data = reason
      - 'too_close'  -> data = reason
      - 'out_of_fov' -> data = reason
      - 'out_of_image' -> data = reason
    """

    tf = spectator.get_transform()
    cam_loc = tf.location

    forward = tf.get_forward_vector()
    right = tf.get_right_vector()
    up = tf.get_up_vector()

    # relative vector from camera to point
    dx = point.x - cam_loc.x
    dy = point.y - cam_loc.y
    dz = point.z - cam_loc.z

    # coordinates in camera frame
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

    ang_x = math.atan2(X_cam, Z_cam)
    ang_y = math.atan2(Y_cam, Z_cam)
    if abs(ang_x) > half_fov_h or abs(ang_y) > half_fov_v:
        return 'out_of_fov', f'angles outside frustum (x={math.degrees(ang_x):.2f}, y={math.degrees(ang_y):.2f})'

    # Note: v axis flips because image origin is top-left
    u = (fx * (X_cam / Z_cam)) + cx
    v = cy - (fy * (Y_cam / Z_cam))

    if not (0 <= u < image_width and 0 <= v < image_height):
        return 'out_of_image', f'pixel outside image bounds (u={u:.1f}, v={v:.1f})'

    return 'valid', (int(round(u)), int(round(v)))

def get_road_lane_markings(wp):
    loc1 = wp.transform.location
    loc1.y = wp.transform.location.y + (-1 * wp.lane_id * wp.lane_width/2)
    wp_next = wp.next(10)[-1]
    loc2 = wp_next.transform.location
    loc2.y = wp_next.transform.location.y + (-1 * wp_next.lane_id * wp_next.lane_width/2)
    world.debug.draw_line(loc1, loc2, thickness=0.2, color=carla.Color(255,0,0), life_time=5.0)
    status, result = world_point_to_image(loc1, spectator, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)
    status2, result2 = world_point_to_image(loc2, spectator, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)
    a = b = c = float('nan')
    if status == "valid" and status2 == "valid":
        u, v = result
        u2, v2 = result2
        a, b, c = line_from_two_points((u, v), (u2, v2))
        print(f"Lane marking projected to pixels: ({u}, {v}) to ({u2}, {v2})")
        print(f"Line equation coefficients: a={a}, b={b}, c={c}")
    return (a, b, c)
        
def line_from_two_points(p1, p2, eps=1e-12):
    """
    Given p1=(x1,y1), p2=(x2,y2), return a, b and c
    """
    (x1, y1), (x2, y2) = p1, p2
    dx = x2 - x1
    dy = y2 - y1

    # general form coefficients (always valid)
    A = y1 - y2
    B = x2 - x1
    C = x1 * y2 - x2 * y1
    return (A, B, C)
# ---------- Image helpers ----------
def carla_image_to_pil(carla_image):
    array = np.frombuffer(carla_image.raw_data, dtype=np.uint8)
    array = array.reshape((carla_image.height, carla_image.width, 4))
    bgr = array[:, :, :3]
    rgb = bgr[:, :, ::-1]
    return Image.fromarray(rgb)

def simulation(save_path, spawn_transform, run, vehicle_blueprints, spawn_points):
    waypoint1 = world.get_map().get_waypoint(carla.Location(x=49.977486, y=-64.417389, z=2.5))
    if random.choice([True, False]):
        violation = 0
        waypoint2 = world.get_map().get_waypoint(carla.Location(x=9.932357, y=-64.901031, z=0.000000))
    else:
        violation = 1
        waypoint2 = world.get_map().get_waypoint(carla.Location(x=9.932357, y=-61.901031, z=0.000000))
    waypoint3 = world.get_map().get_waypoint(carla.Location(x=-20.018469, y=-64.978981, z=0.000000))
    curvy_waypoints = [waypoint1, waypoint2, waypoint3]
    temp = {}
    frame_num = 0
    max_steer = 0.5
    wheelbase = 2.5
    vehicle_bp = random.choice(allowed_vehicles)
    spawned = []
    actor_ids_and_objs = []
    vehicle = world.spawn_actor(vehicle_bp, spawn_transform)
    spawned.append(vehicle)
    current_wp = carla_map.get_waypoint(spawn_transform.location)
    a, b, c = get_road_lane_markings(current_wp)
    # Extra cars (autopilot)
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

    current_index = 0
    threshold_distance = 2.0  # meters
    
    spectator = world.get_spectator()
    os.makedirs(save_path, exist_ok=True)

    label_filename = f'simulations/simulation_{run}/label.txt'
    with open(label_filename, 'w') as f:
        f.write(str(violation))
    facts_path = f'simulations/facts_{run}.lp'
    with open(facts_path, 'w', buffering=1) as facts_file:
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
            
            # Apply pure pursuit control
            steer = control_pure_pursuit(vehicle_transform, target_wp.transform, max_steer, wheelbase)
            control = carla.VehicleControl(throttle=0.60, steer=steer)
            vehicle.apply_control(control)

            frame_num += 1
            time.sleep(0.1)
    # Stop the vehicle at the end
    vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0))
    print("Vehicle stopped.")

spawn_rotation = carla.Rotation(pitch=0, yaw=180, roll=0)
spawn_transform = carla.Transform(carla.Location(x=49.977486, y=-64.417389, z=1), spawn_rotation)

spectator = world.get_spectator()
clear_vehicles(world)
save_path = 'spectator_images'
spectator.set_transform(carla.Transform(carla.Location(x=9.932357, y=-61.901031, z=40), carla.Rotation(pitch=-90, yaw=90, roll=0)))
vehicle_blueprints = [bp for bp in blueprint_library.filter('vehicle.*') if contains_make(bp.id)]
all_spawn_points = carla_map.get_spawn_points()
for i in range(5):
    sim_dir = os.path.join(parent_dir, f'simulation_{i}')
    if not os.path.exists(sim_dir):
        os.makedirs(sim_dir)
    simulation(sim_dir, spawn_transform, i, vehicle_blueprints, all_spawn_points)
    clear_vehicles(world)