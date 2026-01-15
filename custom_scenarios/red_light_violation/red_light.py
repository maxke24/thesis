#!/usr/bin/env python3
"""
CARLA simulation with world -> image projection and facts output.

Saves:
 - facts: driving(run, frame, id, road_id, x, y)
 - image facts: driving_img(run, frame, id, u, v, depth)  # -1,-1,-1 if not visible
 - proj_debug(...) facts when an actor is not visible (camera-space coords)
 - images: one .png per simulated second with traffic light overlay + vehicle pixel markers
"""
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

# ---------- Configuration ----------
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

ALLOWED_MAKES = {
    'audi', 'citroen', 'chevrolet', 'dodge', 'jeep', 'mercedes',
    'lincoln', 'mini', 'seat', 'volkswagen', 'tesla', 'nissan', 'ford', 'bmw'
}

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')

# ---------- Helpers ----------
def ensure_dir(path):
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def contains_make(bp_id):
    return any(m in bp_id.lower() for m in ALLOWED_MAKES)


def clear_vehicles(world):
    for a in world.get_actors().filter('vehicle.*'):
        with suppress(Exception):
            a.destroy()

def euclidean(a, b):
    """Compute Euclidean distance between two points of any dimension."""
    return math.sqrt(sum((ai - bi)**2 for ai, bi in zip(a, b)))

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

# ---------- Image helpers ----------
def carla_image_to_pil(carla_image):
    array = np.frombuffer(carla_image.raw_data, dtype=np.uint8)
    array = array.reshape((carla_image.height, carla_image.width, 4))
    bgr = array[:, :, :3]
    rgb = bgr[:, :, ::-1]
    return Image.fromarray(rgb)

def save_with_light_overlay(carla_image, filename, light_state, vehicle_pixels=None, circle_pos=(50, 50), radius=20):
    img = carla_image_to_pil(carla_image)
    draw = ImageDraw.Draw(img)

    # traffic light indicator
    color = (0, 255, 0) if light_state == carla.TrafficLightState.Green else (255, 0, 0)
    x, y = circle_pos
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)

    # draw vehicle projections if enabled
    if DRAW_BBOXES and vehicle_pixels:
        for (u, v, cid) in vehicle_pixels:
            # safety-check bounds before drawing
            if u is None or v is None:
                continue
            if 0 <= u < IMAGE_SIZE_X and 0 <= v < IMAGE_SIZE_Y:
                r = 3
                draw.rectangle([u - r, v - r, u + r, v + r], outline=(255, 255, 0), width=2)

    img.save(filename)

# Temporary debug helper — paste above your static traffic-light loop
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

# ---------- Main simulation ----------
def run_simulation(run_idx, save_dir, world, mp, vehicle_blueprints, spawn_points, traffic_lights):
    ensure_dir(save_dir)
    logging.info(f"Starting run {run_idx} -> {save_dir}")

    spawned = []
    actor_ids_and_objs = []

    # fixed transforms (car1 manual at t_a, car2 autopilot at t_b)
    t_a = carla.Transform(carla.Location(x=24.2, y=-67.6, z=1), carla.Rotation(pitch=0, yaw=180, roll=0))
    t_b = carla.Transform(carla.Location(x=24.2, y=-64.6, z=1), carla.Rotation(pitch=0, yaw=180, roll=0))

    bp1 = random.choice(vehicle_blueprints)
    bp2 = random.choice(vehicle_blueprints)

    car1 = world.try_spawn_actor(bp1, t_a)
    car2 = world.try_spawn_actor(bp2, t_b)

    if car1:
        spawned.append(car1)
        actor_ids_and_objs.append((1, car1))
    if car2:
        spawned.append(car2)
        actor_ids_and_objs.append((2, car2))

    # Extra cars (autopilot)
    for cid in EXTRA_CAR_IDS:
        bp = random.choice(vehicle_blueprints)
        extra = try_spawn_actor(world, bp, spawn_points, spawned)
        if extra:
            spawned.append(extra)
            actor_ids_and_objs.append((cid, extra))
            with suppress(Exception):
                extra.set_autopilot(True)

    # car2 autopilot
    if car2:
        with suppress(Exception):
            car2.set_autopilot(True)

    # Prepare camera (attached to spectator transform)
    spectator = world.get_spectator()
    spec_transform = spectator.get_transform()
    cam = PersistentCamera(world, spec_transform)
    cam.spawn()

    # Facts file path
    facts_path = os.path.join(save_dir, f"run_{run_idx}.lp")
    # frames per saved image -> one per simulated second
    frames_per_image = 5 #max(1, int(round(1.0 / SYNCHRONOUS_FIXED_DELTA)))

    # Controls
    manual_control = carla.VehicleControl(throttle=0.65, steer=0.0, brake=0.0)
    stop_control = carla.VehicleControl(throttle=0.0, brake=1.0)

    with open(facts_path, 'w', buffering=1) as facts_file:
        # static traffic light facts for this run
        points = []
        for light in traffic_lights:
            wps = light.get_affected_lane_waypoints()
            for wp in wps:
                if light.id != 9:
                    continue

                # First waypoint (slightly above ground / traffic light height)
                loc = wp.transform.location
                loc.z = max(loc.z, 0.5)   # avoid putting it underground

                # Project both points
                status1, res1 = world_point_to_image(loc, world.get_spectator(), IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)

                if status1 == "valid":
                    points.append(res1)
                else:   
                    # log reasons for later inspection
                    print("TrafficLight %s projection failed: wp=%s status1=%s res1=%s status2=%s res2=%s cam_tf=%s", light.id, wp.transform.location, status1, res1, status2, res2, (cam.sensor.get_transform() if getattr(cam, 'sensor', None) else cam.transform)
                )
                    if PROJ_DEBUG:
                        facts_file.write(f'proj_debug_light({light.id},"{status1}","{res1}","{status2}","{res2}").\n')
        pairs = [((a, b), euclidean(a, b)) for a, b in combinations(points, 2)]
        farthest_pair, _ = max(pairs, key=lambda p: p[1])
        info = line_from_two_points(farthest_pair[0], farthest_pair[1])
        facts_file.write(f"traffic_light({run_idx}, {light.id}, {info[0]}, {info[1]}, {info[2]}).\n")
        light_state = None
        for frame_num in range(FRAMES_PER_RUN):
            # manual control applied to car1 each tick (if alive)
            if car1 and car1.is_alive:
                with suppress(Exception):
                    car1.apply_control(manual_control)

            # advance simulation
            world.tick()

            vehicle_pixels = []

            # ---------- Inside run_simulation loop ----------
            for cid, veh in actor_ids_and_objs:
                if not veh or not veh.is_alive:
                    continue
                try:
                    loc = veh.get_location()
                    # waypoint may fail for off-road
                    try:
                        wp = mp.get_waypoint(loc, project_to_road=True, lane_type=carla.LaneType.Driving)
                        road_id = wp.road_id
                    except Exception:
                        road_id = -1

                    status, result = world_point_to_image(
                        loc, cam.sensor, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV
                    )

                    if status == "valid":
                        u, v = result
                        facts_file.write(f"pos({run_idx},{frame_num},{cid},{u},{v}).\n")
                        vehicle_pixels.append((u, v, cid))

                except Exception as e:
                    logging.debug(f"Exception projecting actor {cid} at frame {frame_num}: {e}")
                    continue


            # Save one image every simulated second
            if frame_num % frames_per_image == 0:
                latest_img = cam.pop_latest_image()
                if latest_img:

                    sim_dir = f'./simulations/simulation_{run_idx}'
                    ensure_dir(sim_dir)
                    #print(f"Saving image for run {run_idx} frame {frame_num} to {sim_dir}")
                    filename = os.path.join(sim_dir, f'/image_{frame_num:03d}.png')
                    try:
                        # choose first traffic light state as representative (or Green default)
                        state = carla.TrafficLightState.Green
                        if traffic_lights:
                            try:
                                state = traffic_lights[0].get_state()
                            except Exception:
                                state = carla.TrafficLightState.Green

                        #save_with_light_overlay(latest_img, filename, state, vehicle_pixels, circle_pos=(450, 450), radius=3)
                    except Exception as e:
                        logging.error(f"Failed to save overlay image: {e}")

            # Write traffic light states for this frame
            for light in traffic_lights:
                if light.id != 9:
                    continue
                with suppress(Exception):
                    state = light.get_state()
                    if state != light_state:
                        light_state = state
                        # Write fact
                    facts_file.write(f'light_state({run_idx},{frame_num},{light.id},"{str(state).lower()}").\n')

            # Example event at halfway point (keeps behaviour from your original script)
            if frame_num == FRAMES_PER_RUN // 2.5:
                for tl in traffic_lights:
                    if tl.id == 9:
                        tl.set_state(carla.TrafficLightState.Green)
                        logging.info(f"Traffic lights reset at frame {frame_num}")

        # End of frame loop: stop vehicles
        for _, v in actor_ids_and_objs:
            if v and v.is_alive:
                with suppress(Exception):
                    v.apply_control(stop_control)

        if car2 and car2.is_alive:
            with suppress(Exception):
                car2.set_autopilot(False)

    # cleanup camera and vehicles
    cam.destroy()
    for a in spawned:
        with suppress(Exception):
            a.destroy()

    logging.info(f"Run {run_idx} complete. Facts saved to: {facts_path}")


# ---------- Top-level orchestration ----------
def main():
    ensure_dir(PARENT_DIR)

    client = carla.Client(CLIENT_HOST, CLIENT_PORT)
    client.set_timeout(CLIENT_TIMEOUT)
    world = client.get_world()
    mp = world.get_map()
    blueprint_library = world.get_blueprint_library()

    # Filter vehicle blueprints once
    vehicle_blueprints = [bp for bp in blueprint_library.filter('vehicle.*') if contains_make(bp.id)]
    if not vehicle_blueprints:
        raise RuntimeError("No allowed vehicle blueprints found. Check ALLOWED_MAKES or CARLA blueprints.")

    # Cache spawn points
    all_spawn_points = mp.get_spawn_points()
    if not all_spawn_points:
        raise RuntimeError("No spawn points found in the map.")

    # Gather traffic lights once
    all_actors = world.get_actors()
    traffic_lights = list(all_actors.filter('traffic.traffic_light'))

    # Store static facts file about traffic lights (global)
    static_facts_path = os.path.join(PARENT_DIR, 'traffic_light_positions.lp')
    with open(static_facts_path, 'w') as sf:
        for light in traffic_lights:
            try:
                lp = light.get_transform().location
                sf.write(f'traffic_light({light.id}, {int(lp.x)}, {int(lp.y)}).\n')
            except Exception:
                continue

    # Put world into synchronous mode with fixed delta
    settings = world.get_settings()
    was_synchronous = getattr(settings, 'synchronous_mode', False)
    old_fixed_delta = getattr(settings, 'fixed_delta_seconds', None)
    try:
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = SYNCHRONOUS_FIXED_DELTA
        world.apply_settings(settings)
        logging.info("World switched to synchronous mode for deterministic simulation.")

        # Position spectator once (optional)
        spectator = world.get_spectator()
        spectator.set_transform(carla.Transform(carla.Location(x=-40.2, y=-67.6, z=20),
                                               carla.Rotation(pitch=-90, yaw=90)))

        for i in range(RUN_COUNT):
            clear_vehicles(world)
            run_simulation(i, PARENT_DIR, world, mp, vehicle_blueprints, all_spawn_points, traffic_lights)
            logging.info(f"Completed simulation run {i+1} of {RUN_COUNT}")

    finally:
        # Restore prior settings (best-effort)
        try:
            settings.synchronous_mode = was_synchronous
            if old_fixed_delta is not None:
                settings.fixed_delta_seconds = old_fixed_delta
            world.apply_settings(settings)
            logging.info("World settings restored.")
        except Exception:
            pass


if __name__ == '__main__':
    main()
