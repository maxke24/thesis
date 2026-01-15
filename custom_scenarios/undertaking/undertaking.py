import carla
import time
import math
import random
import os
from contextlib import suppress
from typing import Tuple, Union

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

mp = world.get_map()
spawn_points = world.get_map().get_spawn_points()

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

equal_speed = 0.25
slow_speed = 0.2
fast_speed = 0.3

rotation = carla.Rotation(pitch=-90, yaw=-90, roll=0)
spectator = world.get_spectator()
cam_location = carla.Location(x=-7.8, y=24.471, z=30)
cam_transform = carla.Transform(cam_location, rotation)
spectator.set_transform(cam_transform)

camera_bp = world.get_blueprint_library().find('sensor.camera.rgb')
camera_bp.set_attribute('image_size_x', '800')
camera_bp.set_attribute('image_size_y', '600')
camera_bp.set_attribute('fov', '90')

def get_safe_spawn_point(spawn_points, existing_actors, min_dist=5.0):
    random.shuffle(spawn_points)
    for point in spawn_points:
        location = point.location
        if all(location.distance(actor.get_location()) > min_dist for actor in existing_actors):
            return point
    return None

def try_spawn_actor(world, blueprint, spawn_points, spawned_actors, max_retries=10):
    for _ in range(max_retries):
        safe_point = get_safe_spawn_point(spawn_points, spawned_actors, min_dist=6.0)
        if safe_point:
            actor = world.try_spawn_actor(blueprint, safe_point)
            if actor:
                return actor
    return None

def get_forward_vector(yaw_degrees):
    yaw_rad = math.radians(yaw_degrees)
    return carla.Vector3D(x=math.cos(yaw_rad), y=math.sin(yaw_rad))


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


os.makedirs(PARENT_DIR, exist_ok=True)

for sim in range(5):
    vehicle_bp_1 = random.choice(allowed_vehicles)
    vehicle_bp_2 = random.choice(allowed_vehicles)

    extra_cars = []
    next_id = 3  # IDs 1 and 2 are taken by vehicle1 and vehicle2

    for i in range(50):
        vehicle_bp = random.choice(allowed_vehicles)
        base_transform = carla.Transform(
            carla.Location(x=random.randint(-40, 40), y=random.randint(-50, 50), z=0.3)
        )
        car = try_spawn_actor(world, vehicle_bp, spawn_points, [actor for _, actor in extra_cars])
        if car:
            extra_cars.append((next_id, car))
            next_id += 1
        else:
            print(f"Failed to spawn extra car {i}")

    # Scenario setup
    scenario = random.randint(0, 5)
    speed1 = speed2 = equal_speed
    spawn_x1, spawn_y1 = -40.0, 24.5
    spawn_x2, spawn_y2 = -55.0, 27.9

    if scenario == 2:
        speed1, speed2 = fast_speed, slow_speed
    elif scenario == 3:
        speed1, speed2 = slow_speed, fast_speed
    elif scenario == 4:
        spawn_x1, spawn_x2 = -55.0, -40.0
        speed1, speed2 = fast_speed, slow_speed
    elif scenario == 5:
        spawn_x1, spawn_x2 = -55.0, -40.0
        speed1, speed2 = slow_speed, fast_speed

    print(f"Running scenario {scenario} in simulation {sim}")

    # Spawn actors
    spectator = world.get_spectator()
    spectator.set_transform(cam_transform)

    vehicle1 = world.spawn_actor(
        vehicle_bp_1, carla.Transform(carla.Location(x=spawn_x1, y=spawn_y1, z=0.3))
    )
    vehicle2 = world.spawn_actor(
        vehicle_bp_2, carla.Transform(carla.Location(x=spawn_x2, y=spawn_y2, z=0.3))
    )
    camera = world.spawn_actor(camera_bp, cam_transform)

    # Logging
    sim_dir = os.path.join(PARENT_DIR, f"simulation_{sim}")
    os.makedirs(sim_dir, exist_ok=True)
    lp_file = os.path.join(PARENT_DIR, f"facts_{sim}.lp")

    with open(lp_file, "w") as f:
        frame_number = 0
        try:
            for t in range(300):
                # Move vehicles
                for car_id, car, speed in [(1, vehicle1, speed1), (2, vehicle2, speed2)]:
                    loc = car.get_location()
                    loc.x += speed
                    wp = carla_map.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
                    print(wp.lane_id, wp.road_id, wp.section_id)
                    car.set_transform(carla.Transform(loc, car.get_transform().rotation))
                    status, result = world_point_to_image(loc, spectator, IMAGE_SIZE_X, IMAGE_SIZE_Y)
                    if status == 'valid':
                        u, v = result
                        f.write(f'pos({sim}, {t}, {car_id}, {u}, {v}).\n')

                # Move extra cars
                for car_id, vehicle in extra_cars:
                    transform = vehicle.get_transform()
                    yaw = transform.rotation.yaw
                    forward = get_forward_vector(yaw)
                    jittered_speed = slow_speed + random.uniform(-0.1, 0.1)

                    loc = transform.location
                    loc.x += forward.x * jittered_speed
                    loc.y += forward.y * jittered_speed

                    vehicle.set_transform(carla.Transform(loc, transform.rotation))
                    status, result = world_point_to_image(loc, spectator, IMAGE_SIZE_X, IMAGE_SIZE_Y)
                    if status == 'valid':
                        u, v = result
                        f.write(f'pos({sim}, {t}, {car_id}, {u}, {v}).\n')

                frame_number += 1
                time.sleep(0.1)

        finally:
            camera.stop()
            camera.destroy()
            vehicle1.destroy()
            vehicle2.destroy()
            for _, car in extra_cars:
                if car.is_alive:
                    car.destroy()