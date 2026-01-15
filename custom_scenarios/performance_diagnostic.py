#!/usr/bin/env python3
"""
Performance diagnostic for CARLA simulation.
Measures where time is spent during simulation loop.
"""
import os
import sys
import random
import time
import logging
from contextlib import suppress

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import carla

from common import (
    FRAMES_PER_RUN, EXTRA_CAR_IDS, IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV,
    PersistentCamera, world_point_to_image,
    try_spawn_actor, setup_carla_client, setup_synchronous_mode
)

logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s: %(message)s')

def run_diagnostic():
    """Run a short diagnostic simulation."""
    # Setup CARLA
    client = setup_carla_client()
    world = client.get_world()
    setup_synchronous_mode(world)

    vehicle_blueprints = world.get_blueprint_library().filter('vehicle.*')
    spawn_points = world.get_map().get_spawn_points()
    traffic_lights = world.get_traffic_lights()

    logging.info(f"Connected to CARLA. Server settings: {world.get_settings()}")

    # Spawn minimal scenario
    spawned = []

    vehicle1_transform = carla.Transform(carla.Location(x=24.2, y=-67.6, z=1), carla.Rotation(pitch=0, yaw=180, roll=0))
    vehicle1_blueprint = random.choice(vehicle_blueprints)
    vehicle1 = world.try_spawn_actor(vehicle1_blueprint, vehicle1_transform)

    if vehicle1:
        spawned.append(vehicle1)
        logging.info(f"Spawned vehicle1: {vehicle1.id}")

    # Extra vehicles
    extra_spawned = 0
    for car_id in list(EXTRA_CAR_IDS)[:5]:  # Only 5 extra for diagnostic
        blueprint = random.choice(vehicle_blueprints)
        extra_vehicle = try_spawn_actor(world, blueprint, spawn_points, spawned)
        if extra_vehicle:
            spawned.append(extra_vehicle)
            extra_spawned += 1
            with suppress(Exception):
                extra_vehicle.set_autopilot(True)

    logging.info(f"Spawned {extra_spawned} extra vehicles. Total: {len(spawned)} vehicles")

    # Camera
    spectator = world.get_spectator()
    spectator_transform = spectator.get_transform()
    camera = PersistentCamera(world, spectator_transform)
    camera.spawn()
    logging.info(f"Camera spawned at: {spectator_transform}")

    # Run short test loop (50 frames)
    num_frames = 50

    # Timing buckets
    tick_times = []
    projection_times = []
    loop_times = []

    manual_control = carla.VehicleControl(throttle=0.65, steer=0.0, brake=0.0)

    logging.info(f"\n{'='*60}")
    logging.info(f"Starting diagnostic loop for {num_frames} frames")
    logging.info(f"{'='*60}\n")

    for frame_num in range(num_frames):
        loop_start = time.time()

        # Apply control
        if vehicle1 and vehicle1.is_alive:
            with suppress(Exception):
                vehicle1.apply_control(manual_control)

        # Measure tick time
        tick_start = time.time()
        world.tick()
        tick_time = time.time() - tick_start
        tick_times.append(tick_time)

        # Measure projection time
        proj_start = time.time()
        vehicle_count = 0
        for vehicle in spawned:
            if vehicle and vehicle.is_alive:
                try:
                    vehicle_location = vehicle.get_location()
                    projection_status, _ = world_point_to_image(
                        vehicle_location, camera.sensor,
                        IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV
                    )
                    vehicle_count += 1
                except Exception as e:
                    logging.debug(f"Projection error: {e}")
        proj_time = time.time() - proj_start
        projection_times.append(proj_time)

        loop_time = time.time() - loop_start
        loop_times.append(loop_time)

        if frame_num % 10 == 0 and frame_num > 0:
            avg_tick = sum(tick_times[-10:]) / 10
            avg_proj = sum(projection_times[-10:]) / 10
            avg_loop = sum(loop_times[-10:]) / 10
            fps = 1.0 / avg_loop if avg_loop > 0 else 0
            logging.info(
                f"Frame {frame_num:3d}: "
                f"Tick={avg_tick*1000:.1f}ms | "
                f"Proj={avg_proj*1000:.2f}ms ({vehicle_count} veh) | "
                f"Total={avg_loop*1000:.1f}ms | "
                f"FPS={fps:.1f}"
            )

    # Final stats
    logging.info(f"\n{'='*60}")
    logging.info("DIAGNOSTIC RESULTS (all {num_frames} frames)")
    logging.info(f"{'='*60}")

    avg_tick = sum(tick_times) / len(tick_times)
    avg_proj = sum(projection_times) / len(projection_times)
    avg_loop = sum(loop_times) / len(loop_times)
    avg_fps = 1.0 / avg_loop if avg_loop > 0 else 0

    max_tick = max(tick_times)
    max_proj = max(projection_times)
    max_loop = max(loop_times)

    logging.info(f"\nAverage times:")
    logging.info(f"  world.tick():     {avg_tick*1000:.2f} ms ({avg_tick*100/avg_loop:.1f}% of loop)")
    logging.info(f"  Projections:      {avg_proj*1000:.2f} ms ({avg_proj*100/avg_loop:.1f}% of loop)")
    logging.info(f"  Total loop:       {avg_loop*1000:.2f} ms")
    logging.info(f"  Measured FPS:     {avg_fps:.2f}")

    logging.info(f"\nMax times:")
    logging.info(f"  world.tick():     {max_tick*1000:.2f} ms")
    logging.info(f"  Projections:      {max_proj*1000:.2f} ms")
    logging.info(f"  Total loop:       {max_loop*1000:.2f} ms")

    expected_tick_time = 0.05  # Fixed delta
    logging.info(f"\nExpected tick time: {expected_tick_time*1000:.2f} ms (from fixed_delta_seconds=0.05)")
    if avg_tick > expected_tick_time * 1.5:
        logging.warning(f"WARNING: Tick time is {avg_tick/expected_tick_time:.1f}x slower than expected!")

    logging.info(f"\n{'='*60}\n")

    # Cleanup
    camera.destroy()
    for actor in spawned:
        if actor:
            with suppress(Exception):
                actor.destroy()

    client.apply_batch([carla.command.DestroyActor(x) for x in spawned])

if __name__ == "__main__":
    run_diagnostic()
