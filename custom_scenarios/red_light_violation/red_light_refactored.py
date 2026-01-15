#!/usr/bin/env python3
"""
CARLA red light violation simulation with world -> image projection and facts output.

Refactored to use common utilities from the common module.
"""
import os
import random
import logging
from contextlib import suppress
from itertools import combinations
import carla
import math
from math import sin, cos, radians

# Import common utilities
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from common import (
    # Config
    PARENT_DIR, RUN_COUNT, FRAMES_PER_RUN, EXTRA_CAR_IDS, PROJ_DEBUG,
    IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV, PROCESS_EVERY_N_FRAMES,
    # Camera
    PersistentCamera,
    # Projection
    world_point_to_image, line_from_two_points,
    # Spawning
    try_spawn_actor, clear_vehicles, get_allowed_vehicles,
    # Utils
    ensure_dir, euclidean, calculate_car_line, capture_and_save_image,
    # CARLA setup
    setup_carla_client, setup_synchronous_mode, restore_world_settings,
    # Facts writer
    FactsWriter,
    # Violation detection
    detect_violations_and_frames, save_violation_images
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')


def run_simulation(run_idx, save_dir, world, vehicle_blueprints, spawn_points, traffic_lights):
    """Run a single simulation instance."""
    ensure_dir(save_dir)
    logging.info(f"Starting run {run_idx} -> {save_dir}")

    spawned = []
    actor_ids_and_objs = []

    # Fixed transforms (vehicle1 manual, vehicle2 autopilot)
    vehicle1_transform = carla.Transform(carla.Location(x=24.2, y=-67.6, z=1), carla.Rotation(pitch=0, yaw=180, roll=0))
    vehicle2_transform = carla.Transform(carla.Location(x=24.2, y=-64.6, z=1), carla.Rotation(pitch=0, yaw=180, roll=0))

    vehicle1_blueprint = random.choice(vehicle_blueprints)
    vehicle2_blueprint = random.choice(vehicle_blueprints)

    vehicle1 = world.try_spawn_actor(vehicle1_blueprint, vehicle1_transform)
    vehicle2 = world.try_spawn_actor(vehicle2_blueprint, vehicle2_transform)

    if vehicle1:
        spawned.append(vehicle1)
        actor_ids_and_objs.append((1, vehicle1))
    if vehicle2:
        spawned.append(vehicle2)
        actor_ids_and_objs.append((2, vehicle2))

    # Extra vehicles (autopilot)
    for car_id in EXTRA_CAR_IDS:
        blueprint = random.choice(vehicle_blueprints)
        extra_vehicle = try_spawn_actor(world, blueprint, spawn_points, spawned)
        if extra_vehicle:
            spawned.append(extra_vehicle)
            actor_ids_and_objs.append((car_id, extra_vehicle))
            with suppress(Exception):
                extra_vehicle.set_autopilot(True)

    # vehicle2 autopilot
    if vehicle2:
        with suppress(Exception):
            vehicle2.set_autopilot(True)

    # Prepare camera (attached to spectator transform)
    spectator = world.get_spectator()
    spectator_transform = spectator.get_transform()
    camera = PersistentCamera(world, spectator_transform)
    camera.spawn()

    # Facts file path
    facts_path = os.path.join(save_dir, f"run_{run_idx}.lp")
    frames_per_image = 5

    # Create images directory
    images_dir = os.path.join(save_dir, 'images')
    ensure_dir(images_dir)

    # Controls
    manual_control = carla.VehicleControl(throttle=0.65, steer=0.0, brake=0.0)
    stop_control = carla.VehicleControl(throttle=0.0, brake=1.0)

    # Store images for violation detection
    frame_images = {}

    with FactsWriter(facts_path) as writer:
        # Static traffic light facts for this run
        points = []
        for light in traffic_lights:
            waypoints = light.get_affected_lane_waypoints()
            for waypoint in waypoints:
                if light.id != 9:
                    continue

                # First waypoint (slightly above ground / traffic light height)
                location = waypoint.transform.location
                location.z = max(location.z, 0.5)   # avoid putting it underground

                # Project point
                projection_status, projection_result = world_point_to_image(location, world.get_spectator(), IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)

                if projection_status == "valid":
                    points.append(projection_result)
                elif PROJ_DEBUG:
                    writer.write_custom(f'proj_debug_light({light.id},"{projection_status}","{projection_result}")')

        point_pairs = [((point_a, point_b), euclidean(point_a, point_b)) for point_a, point_b in combinations(points, 2)]
        farthest_pair, _ = max(point_pairs, key=lambda pair: pair[1])
        line_coefficients = line_from_two_points(farthest_pair[0], farthest_pair[1])
        writer.write_traffic_light(run_idx, light.id, line_coefficients[0], line_coefficients[1], line_coefficients[2])

        light_state = None
        for frame_num in range(FRAMES_PER_RUN):
            # manual control applied to vehicle1 each tick (if alive)
            if vehicle1 and vehicle1.is_alive:
                with suppress(Exception):
                    vehicle1.apply_control(manual_control)

            # advance simulation
            world.tick()

            # Capture and save image
            capture_and_save_image(camera, frame_num, images_dir, frame_images, frames_per_image)

            # Only process data every N frames for smoother rendering
            # Simulation still runs at full speed, but we reduce CPU blocking
            if frame_num % PROCESS_EVERY_N_FRAMES == 0:
                # Project vehicles to image
                for car_id, vehicle in actor_ids_and_objs:
                    if not vehicle or not vehicle.is_alive:
                        continue
                    try:
                        # Get vehicle center position and front line
                        vehicle_location = vehicle.get_location()
                        front_line_loc1, front_line_loc2 = calculate_car_line(vehicle)

                        # Project center point
                        projection_status, projection_result = world_point_to_image(vehicle_location, camera.sensor, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)

                        if projection_status == "valid":
                            pixel_u, pixel_v = projection_result

                            # Project front line points to get coefficients
                            projection_status1, projection_result1 = world_point_to_image(front_line_loc1, camera.sensor, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)
                            projection_status2, projection_result2 = world_point_to_image(front_line_loc2, camera.sensor, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)

                            if projection_status1 == "valid" and projection_status2 == "valid":
                                # Calculate line coefficients from the two projected points
                                coeff_a, coeff_b, coeff_c = line_from_two_points(projection_result1, projection_result2)
                                writer.write_position(run_idx, frame_num, car_id, pixel_u, pixel_v, coeff_a, coeff_b, coeff_c)
                            else:
                                # If line projection fails, write without coefficients
                                writer.write_position(run_idx, frame_num, car_id, pixel_u, pixel_v)

                    except Exception as e:
                        logging.debug(f"Exception projecting vehicle {car_id} at frame {frame_num}: {e}")
                        continue

                # Write traffic light states for this frame
                for light in traffic_lights:
                    if light.id != 9:
                        continue
                    with suppress(Exception):
                        state = light.get_state()
                        if state != light_state:
                            light_state = state
                        writer.write_light_state(run_idx, frame_num, light.id, str(state).lower())

            # Example event at halfway point
            if frame_num == FRAMES_PER_RUN // 2.5:
                for traffic_light in traffic_lights:
                    if traffic_light.id == 9:
                        traffic_light.set_state(carla.TrafficLightState.Green)
                        logging.info(f"Traffic lights reset at frame {frame_num}")

        # End of frame loop: stop vehicles
        for _, vehicle in actor_ids_and_objs:
            if vehicle and vehicle.is_alive:
                with suppress(Exception):
                    vehicle.apply_control(stop_control)

        if vehicle2 and vehicle2.is_alive:
            with suppress(Exception):
                vehicle2.set_autopilot(False)

    # Cleanup spawned actors
    for actor in spawned:
        if actor and actor.is_alive:
            with suppress(Exception):
                actor.destroy()

    # Detect violations and save images
    detector_path = os.path.join(os.path.dirname(__file__), 'detector_computer_vision.lp')
    if os.path.exists(detector_path):
        violations, violation_frames = detect_violations_and_frames(detector_path, facts_path)
        if violation_frames:
            violations_dir = os.path.join(save_dir, 'violations')
            save_violation_images(camera, violation_frames, violations_dir, frame_images)
            logging.info(f"Run {run_idx}: Detected violations at {len(violation_frames)} frames")
        else:
            logging.info(f"Run {run_idx}: No violations detected")
    else:
        logging.warning(f"Detector file not found: {detector_path}")

    logging.info(f"Run {run_idx} complete. Facts saved to: {facts_path}")


def main():
    """Main simulation orchestration."""
    ensure_dir(PARENT_DIR)

    client = setup_carla_client()
    world = client.get_world()
    carla_map = world.get_map()
    blueprint_library = world.get_blueprint_library()

    # Filter vehicle blueprints
    vehicle_blueprints = get_allowed_vehicles(blueprint_library)
    if not vehicle_blueprints:
        raise RuntimeError("No allowed vehicle blueprints found.")

    # Cache spawn points
    all_spawn_points = carla_map.get_spawn_points()
    if not all_spawn_points:
        raise RuntimeError("No spawn points found in the map.")

    # Gather traffic lights
    all_actors = world.get_actors()
    traffic_lights = list(all_actors.filter('traffic.traffic_light'))

    # Store static facts file about traffic lights (global)
    static_facts_path = os.path.join(PARENT_DIR, 'traffic_light_positions.lp')
    with open(static_facts_path, 'w') as static_facts_file:
        for light in traffic_lights:
            try:
                light_location = light.get_transform().location
                static_facts_file.write(f'traffic_light({light.id}, {int(light_location.x)}, {int(light_location.y)}).\n')
            except Exception:
                continue

    # Setup synchronous mode
    was_synchronous, old_fixed_delta = setup_synchronous_mode(world)
    logging.info("World switched to synchronous mode for deterministic simulation.")

    try:
        # Position spectator once
        spectator = world.get_spectator()
        spectator.set_transform(carla.Transform(
            carla.Location(x=-40.2, y=-67.6, z=20),
            carla.Rotation(pitch=-90, yaw=90)
        ))

        for run_index in range(RUN_COUNT):
            # Clear vehicles only before first run
            if run_index == 0:
                clear_vehicles(world)

            run_save_dir = os.path.join(PARENT_DIR, f'simulation_{run_index}')
            run_simulation(run_index, run_save_dir, world, vehicle_blueprints, all_spawn_points, traffic_lights)
            logging.info(f"Completed simulation run {run_index+1} of {RUN_COUNT}")

    finally:
        restore_world_settings(world, was_synchronous, old_fixed_delta)
        logging.info("World settings restored.")


if __name__ == '__main__':
    main()
