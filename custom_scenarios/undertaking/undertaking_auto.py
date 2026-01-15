import carla
import time
import random
import os
from contextlib import suppress
from typing import Tuple, Union
import math
from math import sin, cos, radians

PARENT_DIR = 'simulations'
RUN_COUNT = 25
FRAMES_PER_RUN = 600
CLIENT_HOST, CLIENT_PORT, CLIENT_TIMEOUT = 'localhost', 2000, 10.0
SYNCHRONOUS_FIXED_DELTA = 0.05  # 20 ticks per second
IMAGE_SIZE_X, IMAGE_SIZE_Y = 800, 600
CAMERA_FOV = 90.0

spectator_loc = carla.Location(x=0, y=24.471, z=20)
spectator_rot = carla.Rotation(pitch=-90, yaw=-90, roll=0)
spectator_transform = carla.Transform(spectator_loc, spectator_rot)

hero1_coordinates = carla.Transform(carla.Location(x=-20.0, y=24.5, z=0.3), carla.Rotation(yaw=0))
hero2_coordinates = carla.Transform(carla.Location(x=-30.0, y=27.9, z=0.3), carla.Rotation(yaw=0))

client = carla.Client(CLIENT_HOST, CLIENT_PORT)
client.set_timeout(CLIENT_TIMEOUT)
world = client.get_world()
carla_map = world.get_map()
hero1_spawn = carla_map.get_waypoint(hero1_coordinates.location, project_to_road=True, lane_type=carla.LaneType.Driving).transform
hero2_spawn = carla_map.get_waypoint(hero2_coordinates.location, project_to_road=True, lane_type=carla.LaneType.Driving).transform

hero1_spawn.location.z = hero1_coordinates.location.z
hero2_spawn.location.z = hero2_coordinates.location.z

# Traffic Manager desired speeds (m/s)
HERO_SPEED_1 = 10.0
HERO_SPEED_2 = 30.0

EXTRA_CAR_COUNT = 8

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

def line_from_two_points(p1, p2):
    """Return line coefficients A,B,C from two points."""
    (x1, y1), (x2, y2) = p1, p2
    A, B, C = y1 - y2, x2 - x1, x1 * y2 - x2 * y1
    return (A, B, C)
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

def clear_vehicles(world):
    for a in world.get_actors().filter('vehicle.*'):
        with suppress(Exception):
            a.destroy()

def calculate_car_line(car):
    transform = car.get_transform()
    loc = transform.location
    yaw = transform.rotation.yaw  # degrees
    extent = car.bounding_box.extent  # half-lengths

    yaw_rad = radians(yaw)

    # front-right corner offset
    dx = extent.x
    dy = extent.y
    x1 = loc.x + dx * cos(yaw_rad) - dy * sin(yaw_rad)
    y1 = loc.y + dx * sin(yaw_rad) + dy * cos(yaw_rad)

    # front-left corner offset
    dy = -extent.y
    x2 = loc.x + dx * cos(yaw_rad) - dy * sin(yaw_rad)
    y2 = loc.y + dx * sin(yaw_rad) + dy * cos(yaw_rad)
    return carla.Location(x1, y1, 0), carla.Location(x2, y2, 0)

def main():
    clear_vehicles(world)
    # set spectator
    spectator = world.get_spectator()
    spectator.set_transform(spectator_transform)

    # synchronous mode
    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = SYNCHRONOUS_FIXED_DELTA
    world.apply_settings(settings)

    tm = client.get_trafficmanager()
    tm.set_synchronous_mode(True)
    tm.set_global_distance_to_leading_vehicle(6.0)

    blueprint_library = world.get_blueprint_library()
    vehicle_blueprints = [bp for bp in blueprint_library.filter('vehicle.*') if contains_make(bp.id)]
    spawn_points = world.get_map().get_spawn_points()

    os.makedirs(PARENT_DIR, exist_ok=True)

    for sim in range(RUN_COUNT):
        print(f"Starting simulation {sim}")
        clear_vehicles(world)
        time.sleep(0.5)

        # spawn hero cars at original coordinates
        hero_bp1 = random.choice(vehicle_blueprints)
        hero_bp2 = random.choice(vehicle_blueprints)

        hero1 = world.spawn_actor(hero_bp1, hero1_spawn)
        hero2 = world.spawn_actor(hero_bp2, hero2_spawn)

        hero1.set_autopilot(True, tm.get_port())
        hero2.set_autopilot(True, tm.get_port())

        tm.auto_lane_change(hero1, False)
        tm.auto_lane_change(hero2, False)
        if random.choice([True, False]):
            tm.set_desired_speed(hero1, HERO_SPEED_1)
            tm.set_desired_speed(hero2, HERO_SPEED_2)
        else:
            tm.set_desired_speed(hero1, HERO_SPEED_2)
            tm.set_desired_speed(hero2, HERO_SPEED_1)

        # spawn some background traffic
        extra_cars = []
        extra_cars.append((1, hero1))
        extra_cars.append((2, hero2))
        for i in range(EXTRA_CAR_COUNT):
            bp = random.choice(vehicle_blueprints)
            sp = random.choice(spawn_points)
            car = world.try_spawn_actor(bp, sp)
            if car:
                car.set_autopilot(True, tm.get_port())
                tm.auto_lane_change(car, False)
                tm.set_desired_speed(car, random.uniform(10.0, 20.0))
                extra_cars.append((2+i, car))

        sim_dir = os.path.join(PARENT_DIR, f"simulation_{sim}")
        os.makedirs(sim_dir, exist_ok=True)
        lp_file = os.path.join(PARENT_DIR, f"facts_{sim}.lp")
        with open(lp_file, "w") as f:
            # spawn camera once per simulation
            cam_bp = world.get_blueprint_library().find('sensor.camera.rgb')
            cam_bp.set_attribute('image_size_x', str(IMAGE_SIZE_X))
            cam_bp.set_attribute('image_size_y', str(IMAGE_SIZE_Y))
            cam_bp.set_attribute('fov', str(CAMERA_FOV))
            cam_bp.set_attribute('sensor_tick', str(SYNCHRONOUS_FIXED_DELTA))

            camera = world.spawn_actor(cam_bp, spectator_transform)

            # Hold reference so GC never kills it
            active_sensors = [camera]

            def camera_callback(image, sim_dir=sim_dir, sim=sim):
                # Save every second frame
                if image.frame % 2 == 0:
                    filename = os.path.join(sim_dir, f"sim{sim}_frame_{image.frame:06d}.png")
                    image.save_to_disk(filename)

            camera.listen(camera_callback)

            # small tick to initialize sensors
            world.tick()

            try:
                for frame_num in range(FRAMES_PER_RUN):
                    for car_id, vehicle in extra_cars:
                        loc1, loc2 = calculate_car_line(vehicle)
                        wp = carla_map.get_waypoint(loc1, project_to_road=True, lane_type=carla.LaneType.Driving)
                        status1, result1 = world_point_to_image(loc1, spectator, IMAGE_SIZE_X, IMAGE_SIZE_Y)
                        status2, result2 = world_point_to_image(loc2, spectator, IMAGE_SIZE_X, IMAGE_SIZE_Y)
                        if status1 == 'valid' and status2 == 'valid':
                            u1, v1 = result1
                            u2, v2 = result2
                            a, b, c = line_from_two_points(result1, result2)
                            x = int((float(u1) + float(u2)) / 2)
                            y = int((float(v1) + float(v2)) / 2)
                            f.write(f'pos({sim}, {frame_num}, {car_id}, {x}, {y}, {a}, {b}, {c}, {wp.lane_id}, {wp.road_id}).\n')

                    # Tick the world – all sensors must respond
                    world.tick()

            finally:
                # ensure cleanup happens no matter what
                for s in active_sensors:
                    with suppress(Exception):
                        s.stop()
                        s.destroy()
                active_sensors.clear()

        # cleanup
        with suppress(Exception): hero1.destroy()
        with suppress(Exception): hero2.destroy()
        for car in extra_cars:
            with suppress(Exception): car.destroy()

    settings.synchronous_mode = False
    world.apply_settings(settings)


if __name__ == "__main__":
    main()
