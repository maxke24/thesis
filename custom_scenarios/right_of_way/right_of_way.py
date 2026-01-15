import time
import carla
import random
from contextlib import suppress
from typing import Tuple, Union
from math import sin, cos, radians
import queue as _queue
import math
import os
import sys

# Add carla agents path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'carla'))
from agents.navigation.behavior_agent import BehaviorAgent

# ================= Configuration =================
PARENT_DIR = 'simulations'
RUN_COUNT = 25                # just one run to test
IMAGE_SIZE_X, IMAGE_SIZE_Y = 800, 600
CAMERA_FOV = 90.0
EXTRA_CARS_COUNT = 5
CLIENT_HOST = 'localhost'
CLIENT_PORT = 2000
SYNC_DELTA = 0.05
CONFLICT_RADIUS = 5.0
SPEED1 = 15.0
SPEED2 = 10.0

WP6_X, WP6_Y, WP6_Z = 60.700333, 28.391592, 0.0

# ================= Helper Functions =================
def line_from_two_points(p1, p2):
    (x1, y1), (x2, y2) = p1, p2
    A, B, C = y1 - y2, x2 - x1, x1 * y2 - x2 * y1
    return (A, B, C)

def get_waypoint(world, x, y, z=0.0):
    return world.get_map().get_waypoint(
        carla.Location(x=x, y=y, z=z),
        project_to_road=True,
        lane_type=carla.LaneType.Driving
    )

def wait_ticks(world, n):
    for _ in range(n):
        world.tick()

def safe_spawn_vehicle(world, blueprint, spawn_obj, offset_range=2.0, max_tries=10):
    for _ in range(max_tries):
        if isinstance(spawn_obj, carla.Waypoint):
            base_loc = spawn_obj.transform.location
            base_rot = spawn_obj.transform.rotation
        elif isinstance(spawn_obj, carla.Transform):
            base_loc = spawn_obj.location
            base_rot = spawn_obj.rotation
        else:
            raise TypeError("spawn_obj must be a Waypoint or Transform")

        tf = carla.Transform(
            carla.Location(
                x=base_loc.x + random.uniform(-offset_range, offset_range),
                y=base_loc.y + random.uniform(-offset_range, offset_range),
                z=base_loc.z + 0.5
            ),
            base_rot
        )

        vehicle = world.try_spawn_actor(blueprint, tf)
        if vehicle:
            return vehicle
    return None

def spawn_extra_traffic(world, blueprint_library, count=5):
    traffic_vehicles = []
    spawn_points = world.get_map().get_spawn_points()
    random.shuffle(spawn_points)
    for i in range(min(count, len(spawn_points))):
        bp = random.choice(blueprint_library)
        vehicle = safe_spawn_vehicle(world, bp, spawn_points[i])
        if vehicle:
            vehicle.set_autopilot(True)  # full traffic manager control
            traffic_vehicles.append((i + 2, vehicle))
    return traffic_vehicles

def intrinsics_from_fov(width: int, height: int, fov_deg: float):
    fx = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    fy = fx
    cx = width / 2.0
    cy = height / 2.0
    return fx, fy, cx, cy

def world_point_to_image(point, spectator, image_width, image_height, fov_deg=90.0, near_plane=0.05):
    tf = spectator.get_transform()
    cam_loc = tf.location

    forward = tf.get_forward_vector()
    right = tf.get_right_vector()
    up = tf.get_up_vector()

    dx = point.x - cam_loc.x
    dy = point.y - cam_loc.y
    dz = point.z - cam_loc.z

    X_cam = dx * right.x + dy * right.y + dz * right.z
    Y_cam = dx * up.x + dy * up.y + dz * up.z
    Z_cam = dx * forward.x + dy * forward.y + dz * forward.z

    if Z_cam <= 0:
        return 'behind', 'non-positive depth'
    if Z_cam < near_plane:
        return 'too_close', 'near plane'

    fx, fy, cx, cy = intrinsics_from_fov(image_width, image_height, fov_deg)

    half_fov_h = math.radians(fov_deg) / 2.0
    aspect = image_width / image_height
    half_fov_v = math.atan(math.tan(half_fov_h) / aspect)

    ang_x = math.atan2(X_cam, Z_cam)
    ang_y = math.atan2(Y_cam, Z_cam)
    if abs(ang_x) > half_fov_h or abs(ang_y) > half_fov_v:
        return 'out_of_fov', 'angles outside frustum'

    u = (fx * (X_cam / Z_cam)) + cx
    v = cy - (fy * (Y_cam / Z_cam))

    if not (0 <= u < image_width and 0 <= v < image_height):
        return 'out_of_image', 'pixel outside image'

    return 'valid', (int(round(u)), int(round(v)))

def calculate_car_line(car):
    transform = car.get_transform()
    loc = transform.location
    yaw = transform.rotation.yaw
    extent = car.bounding_box.extent

    yaw_rad = radians(yaw)
    dx = extent.x
    dy = extent.y
    x1 = loc.x + dx * cos(yaw_rad) - dy * sin(yaw_rad)
    y1 = loc.y + dx * sin(yaw_rad) + dy * cos(yaw_rad)

    dy = -extent.y
    x2 = loc.x + dx * cos(yaw_rad) - dy * sin(yaw_rad)
    y2 = loc.y + dx * sin(yaw_rad) + dy * cos(yaw_rad)
    return carla.Location(x1, y1, 0.019199), carla.Location(x2, y2, 0.019199)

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
        self.sensor = self.world.spawn_actor(self.bp, self.transform)
        def _on_image(img):
            try:
                self.queue.put(img)
            except Exception:
                return
            while self.queue.qsize() > 5:
                with suppress(Exception):
                    self.queue.get_nowait()
        self.sensor.listen(_on_image)

    def destroy(self):
        if self.sensor:
            with suppress(Exception):
                self.sensor.stop()
                self.sensor.destroy()
            self.sensor = None

# ================= Main Scenario =================
def main():
    client = carla.Client(CLIENT_HOST, CLIENT_PORT)
    client.set_timeout(10.0)
    world = client.get_world()
    tm = client.get_trafficmanager()
    tm.set_synchronous_mode(True)

    carla_map = world.get_map()

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = SYNC_DELTA
    world.apply_settings(settings)

    blueprint_library = world.get_blueprint_library().filter('vehicle.*')

    spawned_actors = []

    for run in range(RUN_COUNT):
        print(f"\n===== Starting simulation run {run} =====")
        actors = world.get_actors().filter('vehicle.*')
        for a in actors:
            if a.is_alive:
                with suppress(Exception):
                    a.destroy()
        spawned_actors.clear()
        wait_ticks(world, 5)

        wp6 = get_waypoint(world, WP6_X, WP6_Y, WP6_Z)
        CONFLICT_POINT = wp6.transform.location

        start_wp1 = get_waypoint(world, 45.509636, 50.998722, 0)
        start_wp2 = get_waypoint(world, -20.700333, 28.391592, 0)

        spectator = world.get_spectator()
        spectator.set_transform(carla.Transform(
            carla.Location(x=45.509636, y=30.998722, z=30),
            carla.Rotation(pitch=-90, yaw=-90, roll=0)
        ))

        cam = PersistentCamera(world, spectator.get_transform())
        cam.spawn()

        hero1 = safe_spawn_vehicle(world, random.choice(blueprint_library), start_wp1)
        wait_ticks(world, 2)
        hero2 = safe_spawn_vehicle(world, random.choice(blueprint_library), start_wp2)
        wait_ticks(world, 2)

        if hero1 is None or hero2 is None:
            print("Failed to spawn hero vehicles.")
            continue

        spawned_actors.extend([(0, hero1), (1, hero2)])
        extra_cars = spawn_extra_traffic(world, blueprint_library, EXTRA_CARS_COUNT)
        spawned_actors.extend(extra_cars)

        sim_dir = os.path.join(PARENT_DIR, f"simulation_{run}")
        os.makedirs(sim_dir, exist_ok=True)
        lp_file = os.path.join(PARENT_DIR, f"facts_{run}.lp")

        with open(lp_file, 'w') as f:
            try:
                agent1 = BehaviorAgent(hero1, behavior='cautious')
                agent2 = BehaviorAgent(hero2, behavior='aggressive')

                dest_wp1 = wp6.next(50.0)[0]
                dest_wp2 = wp6.next(50.0)[0]
                agent1.set_destination(dest_wp1.transform.location)
                agent2.set_destination(dest_wp2.transform.location)

                for _ in range(3):
                    world.tick()

                # Compute routes to conflict point
                route1 = list(agent1._local_planner._waypoints_queue)
                route2 = list(agent2._local_planner._waypoints_queue)

                # for i, (wp, _) in enumerate(route1):
                #     world.debug.draw_point(wp.transform.location, size=0.1, color=carla.Color(0, 255, 255), life_time=10)
                for i, (wp, _) in enumerate(route1):
                    world.debug.draw_point(wp.transform.location, size=0.1, color=carla.Color(0, 0, 255), life_time=30)
                for i, (wp, _) in enumerate(route2):
                    world.debug.draw_point(wp.transform.location, size=0.1, color=carla.Color(255, 0, 0), life_time=30)

                def dist_to_conflict(queue):
                    for i, wp_tuple in enumerate(queue):
                        wp = wp_tuple[0]
                        if wp.transform.location.distance(CONFLICT_POINT) <= CONFLICT_RADIUS:
                            return i
                    return None

                idx1_conflict = dist_to_conflict(route1)
                idx2_conflict = dist_to_conflict(route2)

                if idx1_conflict is None or idx2_conflict is None:
                    print("One of the vehicles does not reach the conflict zone, skipping run.")
                    continue

                # Estimate distances to conflict
                dist1_conflict = sum([route1[i][0].transform.location.distance(route1[i+1][0].transform.location)
                                    for i in range(idx1_conflict)])
                dist2_conflict = sum([route2[i][0].transform.location.distance(route2[i+1][0].transform.location)
                                    for i in range(idx2_conflict)])

                time1 = dist1_conflict / SPEED1
                time2 = dist2_conflict / SPEED2
                DELAY1 = max(0.0, time2 - time1)
                DELAY2 = max(0.0, time1 - time2)
                delay_ticks1 = int(DELAY1 / SYNC_DELTA)
                delay_ticks2 = int(DELAY2 / SYNC_DELTA)
                print(f"Delays in ticks: {delay_ticks1}, {delay_ticks2}")

                tick = 0

                while True:
                    world.tick()
                    tick += 1

                    loc1 = hero1.get_transform().location
                    loc2 = hero2.get_transform().location
                    d1 = loc1.distance(dest_wp1.transform.location)
                    d2 = loc2.distance(dest_wp2.transform.location)

                    if tick > delay_ticks1:
                        control1 = agent1.run_step()
                        hero1.apply_control(control1)

                    # Hero 2 control via BehaviorAgent
                    if tick > delay_ticks2:
                        control2 = agent2.run_step()
                        hero2.apply_control(control2)

                    if d1 < CONFLICT_RADIUS or d2 < CONFLICT_RADIUS:
                        print(f"Violation possible at tick {tick}")
                        break

                    for car_id, vehicle in extra_cars:
                        loc1, loc2 = calculate_car_line(vehicle)
                        vehicle_transform = vehicle.get_transform()
                        vehicle_loc = vehicle_transform.location
                        #print(vehicle_loc, loc1, loc2)
                        wp = carla_map.get_waypoint(loc1, project_to_road=True, lane_type=carla.LaneType.Driving)
                        status1, result1 = world_point_to_image(vehicle_loc, spectator, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)
                        status2, result2 = world_point_to_image(loc2, spectator, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)
                        if status1 == 'valid' and status2 == 'valid':
                            u1, v1 = result1
                            u2, v2 = result2
                            a, b, c = line_from_two_points(result1, result2)
                            x = int((float(u1) + float(u2)) / 2)
                            y = int((float(v1) + float(v2)) / 2)
                            f.write(f'pos({run}, {tick}, {car_id}, {x}, {y}, {a}, {b}, {c}, {wp.lane_id}, {wp.road_id}).\n')
                

                # (rest of control loop omitted for brevity)

                print("Simulation run complete.")

            finally:
                for _, v in spawned_actors:
                    if v is not None and v.is_alive:
                        v.set_autopilot(False)
                        with suppress(Exception):
                            v.destroy()

    settings.synchronous_mode = False
    world.apply_settings(settings)

if __name__ == "__main__":
    main()
