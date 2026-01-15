#!/usr/bin/env python3
"""
CARLA undertaking (illegal passing) violation simulation.

Refactored to use common utilities from the common module.
"""
import carla
import time
import os
import random
import math
from math import sin, cos, radians
from contextlib import suppress

# Import common utilities
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from common import (
    # Config
    PARENT_DIR, RUN_COUNT, PROCESS_EVERY_N_FRAMES,
    IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV,
    # Camera
    PersistentCamera,
    # Projection
    world_point_to_image, line_from_two_points,
    # Spawning
    get_safe_spawn_point, try_spawn_actor, get_allowed_vehicles,
    # Utils
    ensure_dir, get_forward_vector, calculate_car_line, capture_and_save_image,
    # CARLA setup
    setup_carla_client, setup_synchronous_mode, restore_world_settings,
    # Facts writer
    FactsWriter,
    # Violation detection
    detect_violations_and_frames, save_violation_images
)

# Scenario-specific configuration
equal_speed = 0.25
slow_speed = 0.2
fast_speed = 0.3


def main():
    """Main simulation orchestration."""
    client = setup_carla_client()
    world = client.get_world()
    carla_map = world.get_map()
    blueprint_library = world.get_blueprint_library()

    # Camera setup
    camera_rotation = carla.Rotation(pitch=-90, yaw=-90, roll=0)
    camera_location = carla.Location(x=-7.8, y=24.471, z=30)
    camera_transform = carla.Transform(camera_location, camera_rotation)

    spectator = world.get_spectator()
    spectator.set_transform(camera_transform)

    # Get allowed vehicles
    allowed_vehicles = get_allowed_vehicles(blueprint_library)
    spawn_points = carla_map.get_spawn_points()

    ensure_dir(PARENT_DIR)

    # Setup synchronous mode
    was_synchronous, old_fixed_delta = setup_synchronous_mode(world)
    print("World switched to synchronous mode for deterministic simulation.")

    # Create persistent camera
    camera = PersistentCamera(world, camera_transform)
    camera.spawn()

    try:
        for sim in range(RUN_COUNT):
            print(f"\n===== Starting simulation {sim} =====")

            vehicle1_blueprint = random.choice(allowed_vehicles)
            vehicle2_blueprint = random.choice(allowed_vehicles)

            # Spawn extra vehicles
            extra_vehicles = []
            next_id = 3  # IDs 1 and 2 are taken by vehicle1 and vehicle2

            for i in range(50):
                vehicle_blueprint = random.choice(allowed_vehicles)
                vehicle = try_spawn_actor(world, vehicle_blueprint, spawn_points, [actor for _, actor in extra_vehicles])
                if vehicle:
                    extra_vehicles.append((next_id, vehicle))
                    next_id += 1
                else:
                    print(f"Failed to spawn extra vehicle {i}")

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
            print(f"Speed1: {speed1}, Speed2: {speed2}")

            # Spawn main vehicles
            spectator.set_transform(camera_transform)

            vehicle1 = world.spawn_actor(
                vehicle1_blueprint, carla.Transform(carla.Location(x=spawn_x1, y=spawn_y1, z=0.3))
            )
            vehicle2 = world.spawn_actor(
                vehicle2_blueprint, carla.Transform(carla.Location(x=spawn_x2, y=spawn_y2, z=0.3))
            )

            # Logging
            sim_dir = os.path.join(PARENT_DIR, f"simulation_{sim}")
            ensure_dir(sim_dir)

            # Create images directory
            images_dir = os.path.join(sim_dir, 'images')
            ensure_dir(images_dir)

            lp_file = os.path.join(PARENT_DIR, f"facts_{sim}.lp")

            # Store images for violation detection
            frame_images = {}
            frames_per_image = 5

            with FactsWriter(lp_file) as writer:
                try:
                    for frame_num in range(300):
                        # Advance simulation
                        world.tick()

                        # Capture and save image
                        capture_and_save_image(camera, frame_num, images_dir, frame_images, frames_per_image)

                        # Move main vehicles
                        for car_id, vehicle, speed in [(1, vehicle1, speed1), (2, vehicle2, speed2)]:
                            vehicle_location = vehicle.get_location()
                            vehicle_location.x += speed
                            waypoint = carla_map.get_waypoint(vehicle_location, project_to_road=True, lane_type=carla.LaneType.Driving)
                            vehicle.set_transform(carla.Transform(vehicle_location, vehicle.get_transform().rotation))

                            # Only project every N frames for smoother rendering
                            if frame_num % PROCESS_EVERY_N_FRAMES == 0:
                                # Get vehicle center and front line
                                front_line_loc1, front_line_loc2 = calculate_car_line(vehicle)

                                projection_status, projection_result = world_point_to_image(vehicle_location, spectator, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)
                                if projection_status == 'valid':
                                    pixel_u, pixel_v = projection_result

                                    # Project front line points to get coefficients
                                    projection_status1, projection_result1 = world_point_to_image(front_line_loc1, spectator, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)
                                    projection_status2, projection_result2 = world_point_to_image(front_line_loc2, spectator, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)

                                    if projection_status1 == 'valid' and projection_status2 == 'valid':
                                        # Calculate line coefficients
                                        coeff_a, coeff_b, coeff_c = line_from_two_points(projection_result1, projection_result2)
                                        writer.write_position(sim, frame_num, car_id, pixel_u, pixel_v, coeff_a, coeff_b, coeff_c)
                                    else:
                                        # If line projection fails, write without coefficients
                                        writer.write_position(sim, frame_num, car_id, pixel_u, pixel_v)

                        # Move extra vehicles
                        for car_id, vehicle in extra_vehicles:
                            transform = vehicle.get_transform()
                            yaw = transform.rotation.yaw
                            forward = get_forward_vector(yaw)
                            jittered_speed = slow_speed + random.uniform(-0.1, 0.1)

                            vehicle_location = transform.location
                            vehicle_location.x += forward.x * jittered_speed
                            vehicle_location.y += forward.y * jittered_speed

                            vehicle.set_transform(carla.Transform(vehicle_location, transform.rotation))

                            # Only project every N frames for smoother rendering
                            if frame_num % PROCESS_EVERY_N_FRAMES == 0:
                                # Get vehicle center and front line
                                front_line_loc1, front_line_loc2 = calculate_car_line(vehicle)

                                projection_status, projection_result = world_point_to_image(vehicle_location, spectator, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)
                                if projection_status == 'valid':
                                    pixel_u, pixel_v = projection_result

                                    # Project front line points to get coefficients
                                    projection_status1, projection_result1 = world_point_to_image(front_line_loc1, spectator, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)
                                    projection_status2, projection_result2 = world_point_to_image(front_line_loc2, spectator, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)

                                    if projection_status1 == 'valid' and projection_status2 == 'valid':
                                        # Calculate line coefficients
                                        coeff_a, coeff_b, coeff_c = line_from_two_points(projection_result1, projection_result2)
                                        writer.write_position(sim, frame_num, car_id, pixel_u, pixel_v, coeff_a, coeff_b, coeff_c)
                                    else:
                                        # If line projection fails, write without coefficients
                                        writer.write_position(sim, frame_num, car_id, pixel_u, pixel_v)

                finally:
                    # Cleanup spawned actors
                    if vehicle1 and vehicle1.is_alive:
                        with suppress(Exception):
                            vehicle1.destroy()
                    if vehicle2 and vehicle2.is_alive:
                        with suppress(Exception):
                            vehicle2.destroy()
                    for _, vehicle in extra_vehicles:
                        if vehicle and vehicle.is_alive:
                            with suppress(Exception):
                                vehicle.destroy()

            # Detect violations and save images
            detector_path = os.path.join(os.path.dirname(__file__), 'undertaking.lp')
            if os.path.exists(detector_path):
                violations, violation_frames = detect_violations_and_frames(detector_path, lp_file)
                if violation_frames:
                    violations_dir = os.path.join(sim_dir, 'violations')
                    save_violation_images(None, violation_frames, violations_dir, frame_images)
                    print(f"Simulation {sim}: Detected violations at {len(violation_frames)} frames")
                else:
                    print(f"Simulation {sim}: No violations detected")
            else:
                print(f"Detector file not found: {detector_path}")

            print(f"Simulation {sim} complete.")

    finally:
        camera.destroy()
        restore_world_settings(world, was_synchronous, old_fixed_delta)
        print("World settings restored.")


if __name__ == "__main__":
    main()
