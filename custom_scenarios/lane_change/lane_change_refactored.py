#!/usr/bin/env python3
"""
CARLA lane change violation simulation.

Refactored to use common utilities from the common module.
"""
import time
import os
import math
import random
from contextlib import suppress
import carla
from math import sin, cos, radians

# Import common utilities
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from common import (
    # Config
    PARENT_DIR, RUN_COUNT, EXTRA_CAR_IDS, PROCESS_EVERY_N_FRAMES,
    IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV,
    # Camera
    PersistentCamera,
    # Projection
    world_point_to_image, line_from_two_points,
    # Spawning
    try_spawn_actor, clear_vehicles, get_allowed_vehicles,
    # Utils
    ensure_dir, calculate_car_line, capture_and_save_image,
    # CARLA setup
    setup_carla_client, setup_synchronous_mode, restore_world_settings,
    # Facts writer
    FactsWriter,
    # Violation detection
    detect_violations_and_frames, save_violation_images
)


def control_pure_pursuit(vehicle_transform, waypoint_transform, max_steer, wheelbase):
    """Pure pursuit steering control."""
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


def capture_spectator_image(world, spectator, save_path, frame_num):
    """Capture an image from the spectator's point of view."""
    transform = spectator.get_transform()

    blueprint_library = world.get_blueprint_library()
    camera_blueprint = blueprint_library.find('sensor.camera.rgb')
    camera_blueprint.set_attribute('image_size_x', str(IMAGE_SIZE_X))
    camera_blueprint.set_attribute('image_size_y', str(IMAGE_SIZE_Y))
    camera_blueprint.set_attribute('fov', str(CAMERA_FOV))

    camera = world.spawn_actor(camera_blueprint, transform)
    camera.listen(lambda image: image.save_to_disk(os.path.join(save_path, f'image_{frame_num:04d}.png')))
    time.sleep(0.1)
    camera.stop()
    camera.destroy()


def get_road_lane_markings(waypoint, spectator):
    """Get lane marking line equation in image coordinates."""
    location1 = waypoint.transform.location
    location1.y = waypoint.transform.location.y + (-1 * waypoint.lane_id * waypoint.lane_width / 2)
    next_waypoint = waypoint.next(10)[-1]
    location2 = next_waypoint.transform.location
    location2.y = next_waypoint.transform.location.y + (-1 * next_waypoint.lane_id * next_waypoint.lane_width / 2)

    projection_status1, projection_result1 = world_point_to_image(location1, spectator, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)
    projection_status2, projection_result2 = world_point_to_image(location2, spectator, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)

    coeff_a = coeff_b = coeff_c = float('nan')
    if projection_status1 == "valid" and projection_status2 == "valid":
        pixel_u1, pixel_v1 = projection_result1
        pixel_u2, pixel_v2 = projection_result2
        coeff_a, coeff_b, coeff_c = line_from_two_points((pixel_u1, pixel_v1), (pixel_u2, pixel_v2))
        print(f"Lane marking projected to pixels: ({pixel_u1}, {pixel_v1}) to ({pixel_u2}, {pixel_v2})")
        print(f"Line equation coefficients: a={coeff_a}, b={coeff_b}, c={coeff_c}")
    return (coeff_a, coeff_b, coeff_c)


def simulation(world, carla_map, save_path, spawn_transform, run, vehicle_blueprints, spawn_points, spectator, camera):
    """Run a single simulation instance."""
    waypoint1 = carla_map.get_waypoint(carla.Location(x=49.977486, y=-64.417389, z=2.5))

    # Randomly choose violation or no violation
    if random.choice([True, False]):
        violation = 0
        waypoint2 = carla_map.get_waypoint(carla.Location(x=9.932357, y=-64.901031, z=0.000000))
    else:
        violation = 1
        waypoint2 = carla_map.get_waypoint(carla.Location(x=9.932357, y=-61.901031, z=0.000000))

    waypoint3 = carla_map.get_waypoint(carla.Location(x=-20.018469, y=-64.978981, z=0.000000))
    curvy_waypoints = [waypoint1, waypoint2, waypoint3]

    frame_num = 0
    max_steer = 0.5
    wheelbase = 2.5
    frames_per_image = 5

    spawned = []
    actor_ids_and_objs = []

    # Spawn main vehicle
    vehicle_bp = random.choice(vehicle_blueprints)
    vehicle = world.spawn_actor(vehicle_bp, spawn_transform)
    spawned.append(vehicle)

    current_wp = carla_map.get_waypoint(spawn_transform.location)
    a, b, c = get_road_lane_markings(current_wp, spectator)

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

    ensure_dir(save_path)

    # Create images directory
    images_dir = os.path.join(save_path, 'images')
    ensure_dir(images_dir)

    # Write label file
    label_filename = os.path.join(save_path, 'label.txt')
    with open(label_filename, 'w') as f:
        f.write(str(violation))

    # Store images for violation detection
    frame_images = {}

    facts_path = os.path.join(PARENT_DIR, f'facts_{run}.lp')
    with FactsWriter(facts_path) as writer:
        # Write the lane marking line
        writer.write_line(run, a, b, c)

        while current_index < len(curvy_waypoints):
            target_wp = curvy_waypoints[current_index]

            vehicle_transform = vehicle.get_transform()
            vehicle_loc = vehicle_transform.location

            # Advance simulation
            world.tick()

            # Capture and save image
            capture_and_save_image(camera, frame_num, images_dir, frame_images, frames_per_image)

            # Only project every N frames for smoother rendering
            if frame_num % PROCESS_EVERY_N_FRAMES == 0:
                # Get vehicle center position and front line
                front_line_loc1, front_line_loc2 = calculate_car_line(vehicle)

                # Project center point
                status, result = world_point_to_image(vehicle_loc, spectator, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)

                if status == "valid":
                    u, v = result

                    # Project front line points to get coefficients
                    status1, result1 = world_point_to_image(front_line_loc1, spectator, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)
                    status2, result2 = world_point_to_image(front_line_loc2, spectator, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)

                    if status1 == "valid" and status2 == "valid":
                        # Calculate line coefficients from the two projected points
                        coeff_a, coeff_b, coeff_c = line_from_two_points(result1, result2)
                        writer.write_position(run, frame_num, 1, u, v, coeff_a, coeff_b, coeff_c)
                    else:
                        # If line projection fails, write without coefficients
                        writer.write_position(run, frame_num, 1, u, v)

            distance = vehicle_loc.distance(target_wp.transform.location)
            if distance < threshold_distance:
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

    # Cleanup spawned actors
    for a in spawned:
        if a and a.is_alive:
            with suppress(Exception):
                a.destroy()

    # Detect violations and save images
    detector_path = os.path.join(os.path.dirname(__file__), 'lane_change.lp')
    if os.path.exists(detector_path):
        violations, violation_frames = detect_violations_and_frames(detector_path, facts_path)
        if violation_frames:
            violations_dir = os.path.join(save_path, 'violations')
            save_violation_images(None, violation_frames, violations_dir, frame_images)
            print(f"Run {run}: Detected violations at {len(violation_frames)} frames")
        else:
            print(f"Run {run}: No violations detected")
    else:
        print(f"Detector file not found: {detector_path}")


def main():
    """Main simulation orchestration."""
    client = setup_carla_client()
    world = client.get_world()
    spectator = world.get_spectator()
    carla_map = world.get_map()
    blueprint_library = world.get_blueprint_library()

    vehicle_blueprints = get_allowed_vehicles(blueprint_library)
    all_spawn_points = carla_map.get_spawn_points()

    # Setup spawn and spectator
    spawn_rotation = carla.Rotation(pitch=0, yaw=180, roll=0)
    spawn_transform = carla.Transform(carla.Location(x=49.977486, y=-64.417389, z=1), spawn_rotation)

    spectator_transform = carla.Transform(
        carla.Location(x=9.932357, y=-61.901031, z=40),
        carla.Rotation(pitch=-90, yaw=90, roll=0)
    )
    spectator.set_transform(spectator_transform)

    ensure_dir(PARENT_DIR)

    # Setup synchronous mode
    was_synchronous, old_fixed_delta = setup_synchronous_mode(world)
    print("World switched to synchronous mode for deterministic simulation.")

    # Create persistent camera
    camera = PersistentCamera(world, spectator_transform)
    camera.spawn()

    try:
        for i in range(RUN_COUNT):
            # Clear vehicles only before first run
            if i == 0:
                clear_vehicles(world)

            sim_dir = os.path.join(PARENT_DIR, f'simulation_{i}')
            ensure_dir(sim_dir)
            simulation(world, carla_map, sim_dir, spawn_transform, i, vehicle_blueprints, all_spawn_points, spectator, camera)
            print(f"Completed simulation {i}")

    finally:
        camera.destroy()
        restore_world_settings(world, was_synchronous, old_fixed_delta)
        print("World settings restored.")


if __name__ == '__main__':
    main()
