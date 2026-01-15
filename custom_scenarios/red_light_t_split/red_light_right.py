#!/usr/bin/env python3
"""
CARLA red light violation T-split edge case scenario.

Refactored to use common utilities from the common module.
"""
import os
import random
import logging
import math
import carla
import time
from contextlib import suppress
from itertools import combinations
from math import sin, cos, radians

# Import common utilities and agents
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../../carla'))

from agents.navigation.basic_agent import BasicAgent
from common import (
    # Config
    PARENT_DIR, RUN_COUNT, FRAMES_PER_RUN,
    IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV, PROCESS_EVERY_N_FRAMES, PROJ_DEBUG,
    # Camera
    PersistentCamera,
    # Projection
    world_point_to_image, line_from_two_points,
    # Spawning
    clear_vehicles, get_allowed_vehicles,
    # Utils
    ensure_dir, euclidean,
    # CARLA setup
    setup_carla_client, setup_synchronous_mode, restore_world_settings,
    # Facts writer
    FactsWriter
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')


def calculate_car_line(car):
    """Calculate front line of car bounding box."""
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


def run_simulation(run_idx, save_dir, world, vehicle_blueprints,
                   vehicle1_start, vehicle2_start, scenario_type=0, traffic_lights=None):
    """Run a single simulation instance.

    scenario_type:
        0: Both cars drive through red light
        1: Both cars stop at red light
        2: Car 1 stops, Car 2 drives through
        3: Car 1 drives through, Car 2 stops
    """
    scenario_names = {
        0: "Both cars drive through",
        1: "Both cars stop",
        2: "Car 1 stops, Car 2 drives",
        3: "Car 1 drives, Car 2 stops"
    }

    ensure_dir(save_dir)
    logging.info(f"Starting run {run_idx} -> {save_dir}")
    logging.info(f"Scenario: {scenario_names[scenario_type]}")

    spawned = []
    actor_ids_and_objs = []

    # Spawn vehicle 1
    vehicle1_blueprint = random.choice(vehicle_blueprints)
    vehicle1 = world.try_spawn_actor(vehicle1_blueprint, vehicle1_start)

    if vehicle1:
        spawned.append(vehicle1)
        actor_ids_and_objs.append((1, vehicle1))
        logging.info(f"Spawned vehicle 1 at {vehicle1_start.location.x:.1f}, {vehicle1_start.location.y:.1f}")
    else:
        logging.warning(f"Failed to spawn vehicle 1")

    # Spawn vehicle 2
    vehicle2_blueprint = random.choice(vehicle_blueprints)
    vehicle2 = world.try_spawn_actor(vehicle2_blueprint, vehicle2_start)

    if vehicle2:
        spawned.append(vehicle2)
        actor_ids_and_objs.append((2, vehicle2))
        logging.info(f"Spawned vehicle 2 at {vehicle2_start.location.x:.1f}, {vehicle2_start.location.y:.1f}")
    else:
        logging.warning(f"Failed to spawn vehicle 2")

    # Spawn camera
    spectator = world.get_spectator()
    camera_transform = spectator.get_transform()
    camera = PersistentCamera(world, camera_transform)
    camera.spawn()

    # Get and configure traffic lights
    if traffic_lights is None:
        traffic_lights = world.get_actors().filter('traffic.traffic_light')
    logging.info(f"Found {len(traffic_lights)} traffic lights")
    for tl in traffic_lights:
        tl.set_state(carla.TrafficLightState.Red)
        tl.set_red_time(600.0)  # Keep red for extended time
    logging.info("All traffic lights set to RED")

    # Facts file path
    facts_path = os.path.join(save_dir, f"facts_{run_idx}.lp")

    # Open facts file and keep it open for entire simulation
    with FactsWriter(facts_path) as writer:
        # Generate static traffic light facts (with line equations)
        for light in traffic_lights:
            waypoints = light.get_affected_lane_waypoints()
            points = []
            for waypoint in waypoints:
                # Get waypoint location
                location = waypoint.transform.location
                location.z = max(location.z, 0.5)  # avoid putting it underground

                # Project point to image
                projection_status, projection_result = world_point_to_image(location, camera.sensor, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV)

                if projection_status == "valid":
                    points.append(projection_result)
                elif PROJ_DEBUG:
                    writer.write_custom(f'proj_debug_light({light.id},"{projection_status}","{projection_result}")')

            # If we have points, calculate line equation for stop line
            if len(points) >= 2:
                point_pairs = [((point_a, point_b), euclidean(point_a, point_b)) for point_a, point_b in combinations(points, 2)]
                farthest_pair, _ = max(point_pairs, key=lambda pair: pair[1])
                line_coefficients = line_from_two_points(farthest_pair[0], farthest_pair[1])
                writer.write_traffic_light(run_idx, light.id, line_coefficients[0], line_coefficients[1], line_coefficients[2])
                logging.debug(f"Traffic light {light.id} stop line: {line_coefficients}")
            elif PROJ_DEBUG and len(points) == 1:
                writer.write_custom(f"proj_debug_light({light.id}, \"single_point\", \"{points[0]}\")")

        # Traffic light control tracking
        vehicle1_reached_first_wp = False
        vehicle2_reached_first_wp = False
        both_reached_time = None
        lights_turned_green = False
        lights_are_green = False  # Track current light state

        # Autonomous mode tracking - end scenario early once both reach autonomous mode
        vehicle1_autonomous_start_frame = None
        vehicle2_autonomous_start_frame = None
        scenario_end_frame = None

        # Define waypoints for both vehicles
        # Vehicle 1: starts at (-41.7, 2.8), stop at y=-33 (before intersection), then continue
        vehicle1_wp = carla.Location(x=-41.7, y=-40.0, z=1)
        vehicle1_wp1 = carla.Location(x=-41.7, y=-45.0, z=1)
        vehicle1_wp2 = carla.Location(x=-41.7, y=-50, z=1)
        vehicle1_wp3 = carla.Location(x=-39, y=-54, z=1)
        vehicle1_wp4 = carla.Location(x=-35, y=-57, z=1)
        vehicle1_wp5 = carla.Location(x=-31.4, y=-57.8, z=1)
        vehicle1_wp6 = carla.Location(x=-19.7, y=-57.9, z=1)   # Final destination

        # Vehicle 2: starts at (-45.2, -2.8), stop at y=-33 (before intersection), then continue
        vehicle2_waypoint_stop = carla.Location(x=-45.2, y=-41.0, z=1)  # Stopping point at red light
        vehicle2_waypoint1 = carla.Location(x=-44.8, y=-56, z=1)      # After resuming, continue through intersection
        vehicle2_waypoint2 = carla.Location(x=-53.5, y=-65.1, z=1)      # Intermediate waypoint
        vehicle2_waypoint3 = carla.Location(x=-67.5, y=-65.1, z=1)      # Final destination (extended further to complete turn)

        # Track current waypoint index for each vehicle
        vehicle1_waypoint_idx = 0
        vehicle2_waypoint_idx = 0

        # Waypoint lists (waypoint 0 is the early stopping point for red light)
        vehicle1_waypoints = [vehicle1_wp, vehicle1_wp1, vehicle1_wp2, vehicle1_wp3, vehicle1_wp4, vehicle1_wp5, vehicle1_wp6]
        vehicle2_waypoints = [vehicle2_waypoint_stop, vehicle2_waypoint1, vehicle2_waypoint2, vehicle2_waypoint3]

        # Track autonomous driving mode
        vehicle1_autonomous_agent = None
        vehicle1_autonomous = False
        vehicle2_autonomous_agent = None
        vehicle2_autonomous = False

        waypoint_threshold = 3.5  # Distance threshold to consider waypoint reached (increased to prevent circling)
        target_speed = 8.0  # Target speed in km/h, converted to m/s: 15 km/h ≈ 4.17 m/s

        def get_vehicle_speed(vehicle):
            """Get vehicle speed in m/s."""
            velocity = vehicle.get_velocity()
            speed = math.sqrt(velocity.x**2 + velocity.y**2 + velocity.z**2)
            return speed

        def calculate_throttle_for_speed(vehicle, target_speed_ms):
            """Calculate throttle to maintain target speed."""
            current_speed = get_vehicle_speed(vehicle)

            # PID-like controller: if slower than target, increase throttle
            speed_diff = target_speed_ms - current_speed

            # Simple proportional control
            if speed_diff > 0.5:  # Significantly below target
                return 0.8
            elif speed_diff > 0.1:  # Slightly below target
                return 0.6
            elif speed_diff < -0.5:  # Significantly above target
                return 0.0  # No throttle, natural deceleration
            else:  # Close to target
                return 0.4

        def move_toward_waypoint(vehicle, current_waypoint, vehicle_number, scenario_type, lights_are_green,
                                 is_final_waypoint=False, is_first_waypoint=False):
            """Calculate throttle and steer to move vehicle toward waypoint.

            Handles scenario-specific behavior for red/green lights.
            """
            if not vehicle or not vehicle.is_alive:
                return carla.VehicleControl(throttle=0, steer=0, brake=1)

            current_loc = vehicle.get_location()

            # Calculate direction to waypoint
            dx = current_waypoint.x - current_loc.x
            dy = current_waypoint.y - current_loc.y
            distance = (dx**2 + dy**2)**0.5

            # Calculate desired heading
            target_yaw = math.atan2(dy, dx) * 180 / math.pi
            current_yaw = vehicle.get_transform().rotation.yaw

            # Normalize angle difference to [-180, 180]
            yaw_diff = ((target_yaw - current_yaw + 180) % 360) - 180

            # Calculate steering (less aggressive)
            steer = max(-1.0, min(1.0, yaw_diff / 120.0))

            # Handle scenario-specific stopping behavior at stopping waypoint when light is red
            # Start braking further away (8.0 units) to allow smooth deceleration
            if is_first_waypoint and distance < 8.0 and not lights_are_green:  # Approaching stopping waypoint and light is red
                if scenario_type == 1:  # Both cars stop
                    return carla.VehicleControl(throttle=0, steer=steer, brake=1.0)
                elif scenario_type == 2 and vehicle_number == 1:  # Car 1 stops, Car 2 drives
                    return carla.VehicleControl(throttle=0, steer=steer, brake=1.0)
                elif scenario_type == 3 and vehicle_number == 2:  # Car 1 drives, Car 2 stops
                    return carla.VehicleControl(throttle=0, steer=steer, brake=1.0)

            # Keep vehicles moving forward at target speed
            throttle = calculate_throttle_for_speed(vehicle, target_speed)
            return carla.VehicleControl(throttle=throttle, steer=steer, brake=0.0)

        # Main simulation loop
        light_state = None
        for frame_num in range(FRAMES_PER_RUN):
            # Apply waypoint following controls for vehicle1
            if vehicle1 and vehicle1.is_alive:
                # Check if vehicle1 has reached final waypoint and should switch to autonomous driving
                if not vehicle1_autonomous and vehicle1_waypoint_idx < len(vehicle1_waypoints):
                    current_waypoint = vehicle1_waypoints[vehicle1_waypoint_idx]
                    distance = vehicle1.get_location().distance(current_waypoint)

                    # For waypoint 0, always check for light changes even if not super close
                    # For other waypoints, only check if reasonably close
                    waypoint_check_triggered = (distance < waypoint_threshold or
                                                (vehicle1_waypoint_idx == 0 and distance < 15.0))

                    # Check if waypoint reached or should be re-evaluated
                    if waypoint_check_triggered:
                        # Check if this is the stopping waypoint (index 0) and vehicle should stop (light is red)
                        if vehicle1_waypoint_idx == 0 and not lights_are_green:
                            # Check if scenario requires stopping at red light
                            should_stop_at_red = (scenario_type == 1 or  # Both stop
                                                 (scenario_type == 2))    # Car 1 stops
                            if should_stop_at_red:
                                # Don't increment - stay at stopping waypoint
                                if not vehicle1_reached_first_wp:
                                    vehicle1_reached_first_wp = True
                                    logging.info("Vehicle 1 reached stopping point and will STOP (red light)")
                            else:
                                # Drive through - increment to next waypoint
                                vehicle1_waypoint_idx += 1
                                if not vehicle1_reached_first_wp:
                                    vehicle1_reached_first_wp = True
                                    logging.info("Vehicle 1 reached stopping point and driving through (red light)")
                        else:
                            # Light is green or not at stopping waypoint - increment to next waypoint
                            vehicle1_waypoint_idx += 1
                            logging.info(f"Vehicle 1 reached waypoint {vehicle1_waypoint_idx}, moving to next")

                            # Track when vehicle1 reaches the stopping waypoint
                            if vehicle1_waypoint_idx == 1 and not vehicle1_reached_first_wp:
                                vehicle1_reached_first_wp = True
                                logging.info("Vehicle 1 passing stopping point, continuing forward")

                        # Check if all waypoints completed - switch to autonomous driving
                        if vehicle1_waypoint_idx >= len(vehicle1_waypoints):
                            vehicle1_autonomous = True
                            vehicle1_autonomous_start_frame = frame_num
                            # Create BasicAgent for autonomous driving
                            vehicle1_autonomous_agent = BasicAgent(vehicle1, target_speed=20)
                            # Set destination far ahead so vehicle never reaches it and keeps driving
                            current_loc = vehicle1.get_location()
                            vehicle1_autonomous_agent.set_destination(carla.Location(x=current_loc.x - 200, y=current_loc.y - 200, z=current_loc.z))
                            logging.info("Vehicle 1 switched to autonomous driving mode")

                # Apply control based on mode
                if vehicle1_autonomous and vehicle1_autonomous_agent:
                    # Autonomous driving mode - maintain target speed going straight
                    throttle = calculate_throttle_for_speed(vehicle1, target_speed)
                    control = carla.VehicleControl(throttle=throttle, steer=0.0, brake=0.0)
                    vehicle1.apply_control(control)
                elif vehicle1_waypoint_idx < len(vehicle1_waypoints):
                    # Waypoint following mode
                    is_final = (vehicle1_waypoint_idx == len(vehicle1_waypoints) - 1)
                    is_first = (vehicle1_waypoint_idx == 0)
                    control = move_toward_waypoint(vehicle1, vehicle1_waypoints[vehicle1_waypoint_idx],
                                                   vehicle_number=1, scenario_type=scenario_type,
                                                   lights_are_green=lights_are_green,
                                                   is_final_waypoint=is_final, is_first_waypoint=is_first)
                    vehicle1.apply_control(control)

            if vehicle2 and vehicle2.is_alive:
                # Check if vehicle2 has reached final waypoint and should switch to autonomous driving
                if not vehicle2_autonomous and vehicle2_waypoint_idx < len(vehicle2_waypoints):
                    current_waypoint = vehicle2_waypoints[vehicle2_waypoint_idx]
                    distance = vehicle2.get_location().distance(current_waypoint)

                    # For waypoint 0, always check for light changes even if not super close
                    # For other waypoints, only check if reasonably close
                    waypoint_check_triggered = (distance < waypoint_threshold or
                                                (vehicle2_waypoint_idx == 0 and distance < 15.0))

                    # Check if waypoint reached or should be re-evaluated
                    if waypoint_check_triggered:
                        # Check if this is the stopping waypoint (index 0) and vehicle should stop (light is red)
                        if vehicle2_waypoint_idx == 0 and not lights_are_green:
                            # Check if scenario requires stopping at red light
                            should_stop_at_red = (scenario_type == 1 or  # Both stop
                                                 (scenario_type == 3))    # Car 2 stops
                            if should_stop_at_red:
                                # Don't increment - stay at stopping waypoint
                                if not vehicle2_reached_first_wp:
                                    vehicle2_reached_first_wp = True
                                    logging.info("Vehicle 2 reached stopping point and will STOP (red light)")
                            else:
                                # Drive through - increment to next waypoint
                                vehicle2_waypoint_idx += 1
                                if not vehicle2_reached_first_wp:
                                    vehicle2_reached_first_wp = True
                                    logging.info("Vehicle 2 reached stopping point and driving through (red light)")
                        else:
                            # Light is green or not at stopping waypoint - increment to next waypoint
                            vehicle2_waypoint_idx += 1
                            logging.info(f"Vehicle 2 reached waypoint {vehicle2_waypoint_idx}, moving to next")

                            # Track when vehicle2 reaches the stopping waypoint
                            if vehicle2_waypoint_idx == 1 and not vehicle2_reached_first_wp:
                                vehicle2_reached_first_wp = True
                                logging.info("Vehicle 2 passing stopping point, continuing forward")

                        # Check if all waypoints completed - switch to autonomous driving
                        if vehicle2_waypoint_idx >= len(vehicle2_waypoints):
                            vehicle2_autonomous = True
                            vehicle2_autonomous_start_frame = frame_num
                            # Create BasicAgent for autonomous driving
                            vehicle2_autonomous_agent = BasicAgent(vehicle2, target_speed=20)
                            # Set destination far ahead so vehicle never reaches it and keeps driving
                            current_loc = vehicle2.get_location()
                            vehicle2_autonomous_agent.set_destination(carla.Location(x=current_loc.x - 200, y=current_loc.y - 200, z=current_loc.z))
                            logging.info("Vehicle 2 switched to autonomous driving mode")

                # Apply control based on mode
                if vehicle2_autonomous and vehicle2_autonomous_agent:
                    # Autonomous driving mode - maintain target speed going straight
                    throttle = calculate_throttle_for_speed(vehicle2, target_speed)
                    control = carla.VehicleControl(throttle=throttle, steer=0.0, brake=0.0)
                    vehicle2.apply_control(control)
                elif vehicle2_waypoint_idx < len(vehicle2_waypoints):
                    # Waypoint following mode
                    is_final = (vehicle2_waypoint_idx == len(vehicle2_waypoints) - 1)
                    is_first = (vehicle2_waypoint_idx == 0)
                    control = move_toward_waypoint(vehicle2, vehicle2_waypoints[vehicle2_waypoint_idx],
                                                   vehicle_number=2, scenario_type=scenario_type,
                                                   lights_are_green=lights_are_green,
                                                   is_final_waypoint=is_final, is_first_waypoint=is_first)
                    vehicle2.apply_control(control)

            # Handle traffic light timing
            if vehicle1_reached_first_wp and vehicle2_reached_first_wp and not lights_turned_green:
                # Both vehicles have reached first waypoint
                if both_reached_time is None:
                    # Record the time when both reached
                    both_reached_time = frame_num
                    logging.info(f"Both vehicles reached first waypoint at frame {frame_num}")
                else:
                    # Check if 2 seconds (40 frames at 20 FPS) have passed
                    frames_elapsed = frame_num - both_reached_time
                    if frames_elapsed >= 40:  # 2 seconds at 0.05s per frame
                        # Turn all lights green
                        for tl in traffic_lights:
                            tl.set_state(carla.TrafficLightState.Green)
                        lights_are_green = True
                        lights_turned_green = True
                        logging.info(f"Traffic lights turned GREEN after 2 seconds (frame {frame_num})")

            # Check if both vehicles are in autonomous mode
            if vehicle1_autonomous and vehicle2_autonomous and scenario_end_frame is None:
                # Set end frame to 2 seconds (40 frames at 20 FPS) after both reached autonomous mode
                both_autonomous_frame = max(vehicle1_autonomous_start_frame, vehicle2_autonomous_start_frame)
                scenario_end_frame = both_autonomous_frame + 40  # 2 seconds = 40 frames
                logging.info(f"Both vehicles in autonomous mode. Scenario will end at frame {scenario_end_frame}")

            # Check if scenario should end
            if scenario_end_frame is not None and frame_num >= scenario_end_frame:
                logging.info(f"Scenario complete. Both vehicles drove autonomously for 2 seconds.")
                break

            # Advance simulation
            world.tick()

            # Capture vehicle positions and write facts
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
                    with suppress(Exception):
                        state = light.get_state()
                        if state != light_state:
                            light_state = state
                        writer.write_light_state(run_idx, frame_num, light.id, str(state).lower())

    # Cleanup
    camera.destroy()
    for actor in spawned:
        if actor and actor.is_alive:
            actor.destroy()

    logging.info(f"Run {run_idx} complete.")


def main():
    """Main simulation orchestration."""
    ensure_dir(PARENT_DIR)

    client = setup_carla_client()
    world = client.get_world()
    carla_map = world.get_map()
    blueprint_library = world.get_blueprint_library()
    logging.info(f"Using world: {carla_map.name}")

    # Filter vehicle blueprints
    vehicle_blueprints = get_allowed_vehicles(blueprint_library)
    if not vehicle_blueprints:
        raise RuntimeError("No allowed vehicle blueprints found.")

    # Define vehicle spawn transforms
    vehicle1_transform = carla.Transform(
        carla.Location(x=-41.7, y=2.8, z=1),
        carla.Rotation(pitch=0, yaw=270.43, roll=0)
    )

    vehicle2_transform = carla.Transform(
        carla.Location(x=-45.2, y=-2.8, z=1),
        carla.Rotation(pitch=0, yaw=270.43, roll=0)
    )

    # Setup synchronous mode
    was_synchronous, old_fixed_delta = setup_synchronous_mode(world)
    logging.info("World switched to synchronous mode for deterministic simulation.")

    # Position spectator camera
    spectator = world.get_spectator()
    spectator.set_transform(carla.Transform(
        carla.Location(x=-50, y=-64, z=50),
        carla.Rotation(pitch=-90, yaw=0, roll=0)
    ))
    logging.info("Spectator positioned at (-50, -64, 50) looking downward.")

    try:
        # Run 25 times with random scenario selection
        num_runs = 25
        for run_idx in range(num_runs):
            clear_vehicles(world)

            # Pick a random scenario type (0-3)
            scenario_type = random.randint(0, 3)
            scenario_names = {
                0: "Both cars drive through",
                1: "Both cars stop",
                2: "Car 1 stops, Car 2 drives",
                3: "Car 1 drives, Car 2 stops"
            }

            run_simulation(
                run_idx,
                PARENT_DIR,
                world,
                vehicle_blueprints,
                vehicle1_transform,
                vehicle2_transform,
                scenario_type=scenario_type
            )
            logging.info(f"Completed run {run_idx+1} of {num_runs} (scenario: {scenario_names[scenario_type]})")

    finally:
        restore_world_settings(world, was_synchronous, old_fixed_delta)
        logging.info("World settings restored.")


if __name__ == '__main__':
    main()
