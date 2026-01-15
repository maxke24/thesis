#!/usr/bin/env python3
"""
CARLA right-of-way violation simulation.

Refactored to use common utilities from the common module.
"""
import time
import carla
import random
import os
import math
from contextlib import suppress
from math import sin, cos, radians

# Add paths for imports
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
# Add carla agents path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..', '..', 'carla'))

from agents.navigation.behavior_agent import BehaviorAgent
from common import (
    # Config
    PARENT_DIR, RUN_COUNT, EXTRA_CAR_IDS, PROCESS_EVERY_N_FRAMES,
    IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV, SYNC_DELTA,
    # Camera
    PersistentCamera,
    # Projection
    world_point_to_image, line_from_two_points,
    # Spawning
    get_allowed_vehicles,
    # Utils
    ensure_dir, calculate_car_line, capture_and_save_image,
    # CARLA setup
    setup_carla_client, setup_synchronous_mode, setup_traffic_manager,
    # Facts writer
    FactsWriter,
    # Violation detection
    detect_violations_and_frames, save_violation_images
)

# Scenario-specific configuration
CONFLICT_RADIUS = 5.0
SPEED1 = 15.0
SPEED2 = 10.0
WP6_X, WP6_Y, WP6_Z = 60.700333, 28.391592, 0.0


def get_waypoint(world, x, y, z=0.0):
    """Get waypoint at specific location."""
    return world.get_map().get_waypoint(
        carla.Location(x=x, y=y, z=z),
        project_to_road=True,
        lane_type=carla.LaneType.Driving
    )


def wait_ticks(world, n):
    """Wait for n simulation ticks."""
    for _ in range(n):
        world.tick()


def safe_spawn_vehicle(world, blueprint, spawn_obj, offset_range=2.0, max_tries=10):
    """Spawn vehicle at waypoint or transform with random offset."""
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
    """Spawn extra traffic vehicles with autopilot."""
    traffic_vehicles = []
    spawn_points = world.get_map().get_spawn_points()
    random.shuffle(spawn_points)
    for i in range(min(count, len(spawn_points))):
        blueprint = random.choice(blueprint_library)
        vehicle = safe_spawn_vehicle(world, blueprint, spawn_points[i])
        if vehicle:
            vehicle.set_autopilot(True)
            traffic_vehicles.append((i + 2, vehicle))
    return traffic_vehicles


def main():
    """Main simulation orchestration."""
    client = setup_carla_client()
    world = client.get_world()
    tm = setup_traffic_manager(client)
    carla_map = world.get_map()

    # Setup synchronous mode
    setup_synchronous_mode(world, SYNC_DELTA)

    blueprint_library = get_allowed_vehicles(world.get_blueprint_library())
    spawned_actors = []

    for run in range(RUN_COUNT):
        print(f"\n===== Starting simulation run {run} =====")

        # Clear previous vehicles
        actors = world.get_actors().filter('vehicle.*')
        for actor in actors:
            if actor.is_alive:
                with suppress(Exception):
                    actor.destroy()
        spawned_actors.clear()
        wait_ticks(world, 5)

        wp6 = get_waypoint(world, WP6_X, WP6_Y, WP6_Z)
        CONFLICT_POINT = wp6.transform.location

        start_wp1 = get_waypoint(world, 45.509636, 50.998722, 0)
        start_wp2 = get_waypoint(world, -20.700333, 28.391592, 0)

        # Setup camera
        spectator = world.get_spectator()
        spectator.set_transform(carla.Transform(
            carla.Location(x=45.509636, y=30.998722, z=30),
            carla.Rotation(pitch=-90, yaw=-90, roll=0)
        ))

        camera = PersistentCamera(world, spectator.get_transform())
        camera.spawn()

        # Spawn hero vehicles
        hero1 = safe_spawn_vehicle(world, random.choice(blueprint_library), start_wp1)
        wait_ticks(world, 2)
        hero2 = safe_spawn_vehicle(world, random.choice(blueprint_library), start_wp2)
        wait_ticks(world, 2)

        if hero1 is None or hero2 is None:
            print("Failed to spawn hero vehicles.")
            continue

        spawned_actors.extend([(0, hero1), (1, hero2)])
        extra_cars = spawn_extra_traffic(world, blueprint_library, 5)
        spawned_actors.extend(extra_cars)

        # Setup output directories
        sim_dir = os.path.join(PARENT_DIR, f"simulation_{run}")
        ensure_dir(sim_dir)

        # Create images directory
        images_dir = os.path.join(sim_dir, 'images')
        ensure_dir(images_dir)

        lp_file = os.path.join(PARENT_DIR, f"facts_{run}.lp")

        # Store images for violation detection
        frame_images = {}
        frames_per_image = 5

        with FactsWriter(lp_file) as writer:
            try:
                # Setup behavior agents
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

                # Draw debug routes
                for i, (waypoint, _) in enumerate(route1):
                    world.debug.draw_point(waypoint.transform.location, size=0.1, color=carla.Color(0, 0, 255), life_time=30)
                for i, (waypoint, _) in enumerate(route2):
                    world.debug.draw_point(waypoint.transform.location, size=0.1, color=carla.Color(255, 0, 0), life_time=30)

                def dist_to_conflict(queue):
                    for i, waypoint_tuple in enumerate(queue):
                        waypoint = waypoint_tuple[0]
                        if waypoint.transform.location.distance(CONFLICT_POINT) <= CONFLICT_RADIUS:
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

                    # Capture and save image
                    capture_and_save_image(camera, tick, images_dir, frame_images, frames_per_image)

                    loc1 = hero1.get_transform().location
                    loc2 = hero2.get_transform().location
                    d1 = loc1.distance(dest_wp1.transform.location)
                    d2 = loc2.distance(dest_wp2.transform.location)

                    if tick > delay_ticks1:
                        control1 = agent1.run_step()
                        hero1.apply_control(control1)

                    if tick > delay_ticks2:
                        control2 = agent2.run_step()
                        hero2.apply_control(control2)

                    if d1 < CONFLICT_RADIUS or d2 < CONFLICT_RADIUS:
                        print(f"Conflict detected at tick {tick}")
                        break

                    # Write extra vehicle positions (only every N frames for smoother rendering)
                    if tick % PROCESS_EVERY_N_FRAMES == 0:
                        for car_id, vehicle in extra_cars:
                            front_line_loc1, front_line_loc2 = calculate_car_line(vehicle)
                            vehicle_transform = vehicle.get_transform()
                            vehicle_location = vehicle_transform.location
                            projection_status1, projection_result1 = world_point_to_image(vehicle_location, spectator, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)
                            projection_status2, projection_result2 = world_point_to_image(front_line_loc2, spectator, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)
                            if projection_status1 == 'valid' and projection_status2 == 'valid':
                                pixel_u1, pixel_v1 = projection_result1
                                pixel_u2, pixel_v2 = projection_result2
                                coeff_a, coeff_b, coeff_c = line_from_two_points(projection_result1, projection_result2)
                                x = int((float(pixel_u1) + float(pixel_u2)) / 2)
                                y = int((float(pixel_v1) + float(pixel_v2)) / 2)
                                writer.write_position(run, tick, car_id, x, y, coeff_a, coeff_b, coeff_c)

                print("Simulation run complete.")

            finally:
                for _, vehicle in spawned_actors:
                    if vehicle and vehicle.is_alive:
                        vehicle.set_autopilot(False)
                        with suppress(Exception):
                            vehicle.destroy()

        # Detect violations and save images
        detector_path = os.path.join(os.path.dirname(__file__), 'detector.lp')
        if os.path.exists(detector_path):
            violations, violation_frames = detect_violations_and_frames(detector_path, lp_file)
            if violation_frames:
                violations_dir = os.path.join(sim_dir, 'violations')
                save_violation_images(None, violation_frames, violations_dir, frame_images)
                print(f"Run {run}: Detected violations at {len(violation_frames)} frames")
            else:
                print(f"Run {run}: No violations detected")
        else:
            print(f"Detector file not found: {detector_path}")

    # Restore async mode
    settings = world.get_settings()
    settings.synchronous_mode = False
    world.apply_settings(settings)


if __name__ == "__main__":
    main()
