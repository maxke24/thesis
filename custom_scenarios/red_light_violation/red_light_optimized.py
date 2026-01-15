#!/usr/bin/env python3
"""
CARLA simulation with world-to-image projection and facts output.

This simulation:
- Spawns vehicles in a CARLA world
- Projects their 3D positions to 2D camera coordinates
- Records facts about vehicle positions and traffic light states
- Optionally saves images with overlay information
"""

import os
import math
import random
import logging
import queue as _queue
from contextlib import suppress
from typing import Tuple, Union, List, Optional, Dict, Any
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from PIL import Image, ImageDraw
import carla


# ============================================================================
# CONFIGURATION
# ============================================================================

@dataclass
class SimulationConfig:
    """Central configuration for the simulation."""
    # Simulation parameters
    parent_dir: str = 'simulations'
    run_count: int = 25
    frames_per_run: int = 600
    synchronous_delta: float = 0.05  # 20 ticks per second
    
    # Camera settings
    image_width: int = 800
    image_height: int = 600
    camera_fov: float = 90.0
    
    # Vehicle spawning
    safe_spawn_min_dist: float = 6.0
    extra_car_ids: range = range(3, 11)
    max_spawn_retries: int = 6
    
    # CARLA client settings
    client_host: str = 'localhost'
    client_port: int = 2000
    client_timeout: float = 10.0
    
    # Visualization options
    draw_bboxes: bool = False
    proj_debug: bool = False
    
    # Allowed vehicle makes
    allowed_makes: set = None
    
    def __post_init__(self):
        if self.allowed_makes is None:
            self.allowed_makes = {
                'audi', 'citroen', 'chevrolet', 'dodge', 'jeep', 'mercedes',
                'lincoln', 'mini', 'seat', 'volkswagen', 'tesla', 'nissan', 
                'ford', 'bmw'
            }


# ============================================================================
# GEOMETRY AND PROJECTION UTILITIES
# ============================================================================

class ProjectionUtils:
    """Utilities for 3D to 2D projection calculations."""
    
    @staticmethod
    def euclidean_distance(a: tuple, b: tuple) -> float:
        """Calculate Euclidean distance between two points."""
        return math.sqrt(sum((ai - bi)**2 for ai, bi in zip(a, b)))
    
    @staticmethod
    def line_from_two_points(p1: tuple, p2: tuple) -> Tuple[float, float, float]:
        """
        Calculate line equation coefficients (A, B, C) from two points.
        Line equation: Ax + By + C = 0
        """
        (x1, y1), (x2, y2) = p1, p2
        A = y1 - y2
        B = x2 - x1
        C = x1 * y2 - x2 * y1
        return A, B, C
    
    @staticmethod
    def intrinsics_from_fov(width: int, height: int, fov_deg: float) -> Tuple[float, float, float, float]:
        """Calculate camera intrinsic parameters from FOV."""
        fx = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
        fy = fx  # Assuming square pixels
        cx = width / 2.0
        cy = height / 2.0
        return fx, fy, cx, cy
    
    @staticmethod
    def world_to_camera_coords(point: carla.Location, camera_transform: carla.Transform) -> Tuple[float, float, float]:
        """Convert world coordinates to camera frame coordinates."""
        cam_loc = camera_transform.location
        forward = camera_transform.get_forward_vector()
        right = camera_transform.get_right_vector()
        up = camera_transform.get_up_vector()
        
        # Relative vector from camera to point
        dx = point.x - cam_loc.x
        dy = point.y - cam_loc.y
        dz = point.z - cam_loc.z
        
        # Transform to camera frame
        X_cam = dx * right.x + dy * right.y + dz * right.z
        Y_cam = dx * up.x + dy * up.y + dz * up.z
        Z_cam = dx * forward.x + dy * forward.y + dz * forward.z
        
        return X_cam, Y_cam, Z_cam
    
    @classmethod
    def world_point_to_image(
        cls,
        point: carla.Location,
        camera_transform: carla.Transform,
        image_width: int,
        image_height: int,
        fov_deg: float = 90.0,
        near_plane: float = 0.05
    ) -> Tuple[str, Union[Tuple[int, int], str]]:
        """
        Project a 3D world point to 2D image coordinates.
        
        Returns:
            (status, data): status indicates projection success/failure,
                          data contains either (u, v) coordinates or error reason
        """
        X_cam, Y_cam, Z_cam = cls.world_to_camera_coords(point, camera_transform)
        
        # Check if point is behind camera
        if Z_cam <= 0:
            return 'behind', f'Point behind camera (Z_cam={Z_cam:.4f})'
        
        # Check if too close to camera
        if Z_cam < near_plane:
            return 'too_close', f'Point closer than near plane (Z_cam={Z_cam:.4f})'
        
        # Check FOV constraints
        fx, fy, cx, cy = cls.intrinsics_from_fov(image_width, image_height, fov_deg)
        
        half_fov_h = math.radians(fov_deg) / 2.0
        aspect = image_width / image_height
        half_fov_v = math.atan(math.tan(half_fov_h) / aspect)
        
        ang_x = math.atan2(X_cam, Z_cam)
        ang_y = math.atan2(Y_cam, Z_cam)
        
        if abs(ang_x) > half_fov_h or abs(ang_y) > half_fov_v:
            return 'out_of_fov', f'Angles outside FOV (x={math.degrees(ang_x):.2f}°, y={math.degrees(ang_y):.2f}°)'
        
        # Project to image plane
        u = (fx * (X_cam / Z_cam)) + cx
        v = cy - (fy * (Y_cam / Z_cam))  # Y-axis flip for image coordinates
        
        # Check image bounds
        if not (0 <= u < image_width and 0 <= v < image_height):
            return 'out_of_image', f'Pixel outside image (u={u:.1f}, v={v:.1f})'
        
        return 'valid', (int(round(u)), int(round(v)))


# ============================================================================
# VEHICLE MANAGEMENT
# ============================================================================

class VehicleManager:
    """Manages vehicle spawning and cleanup in the CARLA world."""
    
    def __init__(self, world: carla.World, config: SimulationConfig):
        self.world = world
        self.config = config
        self.blueprint_library = world.get_blueprint_library()
        self._filter_blueprints()
    
    def _filter_blueprints(self):
        """Filter vehicle blueprints by allowed makes."""
        all_blueprints = self.blueprint_library.filter('vehicle.*')
        self.vehicle_blueprints = [
            bp for bp in all_blueprints 
            if self._contains_allowed_make(bp.id)
        ]
        
        if not self.vehicle_blueprints:
            raise RuntimeError("No allowed vehicle blueprints found")
    
    def _contains_allowed_make(self, blueprint_id: str) -> bool:
        """Check if blueprint ID contains an allowed make."""
        return any(make in blueprint_id.lower() for make in self.config.allowed_makes)
    
    def clear_all_vehicles(self):
        """Remove all vehicles from the world."""
        for actor in self.world.get_actors().filter('vehicle.*'):
            with suppress(Exception):
                actor.destroy()
    
    def get_safe_spawn_point(
        self, 
        spawn_points: List[carla.Transform],
        existing_actors: List[carla.Actor]
    ) -> Optional[carla.Transform]:
        """Find a spawn point with safe distance from existing actors."""
        random.shuffle(spawn_points)
        
        for point in spawn_points:
            is_safe = True
            for actor in existing_actors:
                try:
                    if not actor.is_alive:
                        continue
                    distance = point.location.distance(actor.get_location())
                    if distance <= self.config.safe_spawn_min_dist:
                        is_safe = False
                        break
                except Exception:
                    continue
            
            if is_safe:
                return point
        
        return None
    
    def spawn_vehicle(
        self,
        blueprint: carla.ActorBlueprint,
        spawn_points: List[carla.Transform],
        existing_actors: List[carla.Actor]
    ) -> Optional[carla.Actor]:
        """Spawn a vehicle at a safe location."""
        for _ in range(self.config.max_spawn_retries):
            safe_point = self.get_safe_spawn_point(spawn_points, existing_actors)
            if not safe_point:
                return None
            
            actor = self.world.try_spawn_actor(blueprint, safe_point)
            if actor:
                return actor
        
        return None
    
    def get_random_blueprint(self) -> carla.ActorBlueprint:
        """Get a random vehicle blueprint."""
        return random.choice(self.vehicle_blueprints)


# ============================================================================
# CAMERA MANAGEMENT
# ============================================================================

class CameraManager:
    """Manages RGB camera sensor for image capture."""
    
    def __init__(self, world: carla.World, config: SimulationConfig):
        self.world = world
        self.config = config
        self.sensor = None
        self.queue = _queue.Queue()
        self.transform = None
        self._setup_blueprint()
    
    def _setup_blueprint(self):
        """Configure camera blueprint."""
        self.blueprint = self.world.get_blueprint_library().find('sensor.camera.rgb')
        self.blueprint.set_attribute('image_size_x', str(self.config.image_width))
        self.blueprint.set_attribute('image_size_y', str(self.config.image_height))
        self.blueprint.set_attribute('fov', str(self.config.camera_fov))
    
    def spawn(self, transform: carla.Transform):
        """Spawn camera at specified transform."""
        if self.sensor:
            return
        
        self.transform = transform
        self.sensor = self.world.spawn_actor(self.blueprint, transform)
        
        def on_image(image):
            try:
                self.queue.put(image)
                # Keep only latest few images
                while self.queue.qsize() > 5:
                    with suppress(Exception):
                        self.queue.get_nowait()
            except Exception:
                pass
        
        self.sensor.listen(on_image)
    
    def set_transform(self, transform: carla.Transform):
        """Update camera transform."""
        self.transform = transform
        if self.sensor:
            with suppress(Exception):
                self.sensor.set_transform(transform)
    
    def get_latest_image(self) -> Optional[carla.Image]:
        """Get the most recent captured image."""
        latest = None
        while True:
            try:
                latest = self.queue.get_nowait()
            except _queue.Empty:
                break
        return latest
    
    def destroy(self):
        """Clean up camera sensor."""
        if self.sensor:
            with suppress(Exception):
                self.sensor.stop()
                self.sensor.destroy()
            self.sensor = None


# ============================================================================
# IMAGE PROCESSING
# ============================================================================

class ImageProcessor:
    """Handles image conversion and overlay rendering."""
    
    @staticmethod
    def carla_to_pil(carla_image: carla.Image) -> Image.Image:
        """Convert CARLA image to PIL Image."""
        array = np.frombuffer(carla_image.raw_data, dtype=np.uint8)
        array = array.reshape((carla_image.height, carla_image.width, 4))
        bgr = array[:, :, :3]
        rgb = bgr[:, :, ::-1]  # Convert BGR to RGB
        return Image.fromarray(rgb)
    
    @staticmethod
    def save_with_overlay(
        carla_image: carla.Image,
        filename: str,
        light_state: carla.TrafficLightState,
        vehicle_pixels: List[Tuple[int, int, int]] = None,
        config: SimulationConfig = None
    ):
        """Save image with traffic light indicator and optional vehicle markers."""
        img = ImageProcessor.carla_to_pil(carla_image)
        draw = ImageDraw.Draw(img)
        
        # Draw traffic light indicator
        color = (0, 255, 0) if light_state == carla.TrafficLightState.Green else (255, 0, 0)
        circle_pos = (50, 50)
        radius = 20
        x, y = circle_pos
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)
        
        # Draw vehicle projections if enabled
        if config and config.draw_bboxes and vehicle_pixels:
            for (u, v, vehicle_id) in vehicle_pixels:
                if u is None or v is None:
                    continue
                if 0 <= u < config.image_width and 0 <= v < config.image_height:
                    box_radius = 3
                    draw.rectangle(
                        [u - box_radius, v - box_radius, u + box_radius, v + box_radius],
                        outline=(255, 255, 0),
                        width=2
                    )
        
        img.save(filename)


# ============================================================================
# FACT WRITER
# ============================================================================

class FactWriter:
    """Handles writing simulation facts to file."""
    
    def __init__(self, filepath: str):
        self.filepath = filepath
        self.file = None
    
    def __enter__(self):
        self.file = open(self.filepath, 'w', buffering=1)
        return self
    
    def __exit__(self, exc_type, exc_val, exc_tb):
        if self.file:
            self.file.close()
    
    def write_traffic_light(self, run_idx: int, light_id: int, a: float, b: float, c: float):
        """Write traffic light line equation fact."""
        self.file.write(f"traffic_light({run_idx}, {light_id}, {a}, {b}, {c}).\n")
    
    def write_light_state(self, run_idx: int, frame: int, light_id: int, state: str):
        """Write traffic light state fact."""
        self.file.write(f'light_state({run_idx},{frame},{light_id},"{state.lower()}").\n')
    
    def write_position(self, run_idx: int, frame: int, vehicle_id: int, u: int, v: int):
        """Write vehicle position fact."""
        self.file.write(f"pos({run_idx},{frame},{vehicle_id},{u},{v}).\n")
    
    def write_debug(self, message: str):
        """Write debug fact."""
        self.file.write(f'proj_debug({message}).\n')


# ============================================================================
# SIMULATION RUNNER
# ============================================================================

class SimulationRunner:
    """Main simulation execution logic."""
    
    def __init__(self, world: carla.World, config: SimulationConfig):
        self.world = world
        self.config = config
        self.map = world.get_map()
        self.vehicle_manager = VehicleManager(world, config)
        self.projection_utils = ProjectionUtils()
        self._setup()
    
    def _setup(self):
        """Initialize simulation components."""
        self.spawn_points = self.map.get_spawn_points()
        if not self.spawn_points:
            raise RuntimeError("No spawn points found in map")
        
        self.traffic_lights = list(self.world.get_actors().filter('traffic.traffic_light'))
        self._ensure_directories()
        self._write_static_facts()
    
    def _ensure_directories(self):
        """Create necessary directories."""
        os.makedirs(self.config.parent_dir, exist_ok=True)
    
    def _write_static_facts(self):
        """Write static traffic light position facts."""
        static_facts_path = os.path.join(self.config.parent_dir, 'traffic_light_positions.lp')
        with open(static_facts_path, 'w') as f:
            for light in self.traffic_lights:
                try:
                    loc = light.get_transform().location
                    f.write(f'traffic_light({light.id}, {int(loc.x)}, {int(loc.y)}).\n')
                except Exception:
                    continue
    
    def _spawn_vehicles(self, run_idx: int) -> Dict[int, carla.Actor]:
        """Spawn all vehicles for a simulation run."""
        vehicles = {}
        spawned_list = []
        
        # Spawn main vehicles at fixed positions
        t_a = carla.Transform(
            carla.Location(x=24.2, y=-67.6, z=1),
            carla.Rotation(pitch=0, yaw=180, roll=0)
        )
        t_b = carla.Transform(
            carla.Location(x=24.2, y=-64.6, z=1),
            carla.Rotation(pitch=0, yaw=180, roll=0)
        )
        
        bp1 = self.vehicle_manager.get_random_blueprint()
        bp2 = self.vehicle_manager.get_random_blueprint()
        
        car1 = self.world.try_spawn_actor(bp1, t_a)
        if car1:
            vehicles[1] = car1
            spawned_list.append(car1)
        
        car2 = self.world.try_spawn_actor(bp2, t_b)
        if car2:
            vehicles[2] = car2
            spawned_list.append(car2)
            with suppress(Exception):
                car2.set_autopilot(True)
        
        # Spawn extra vehicles
        for vehicle_id in self.config.extra_car_ids:
            bp = self.vehicle_manager.get_random_blueprint()
            vehicle = self.vehicle_manager.spawn_vehicle(bp, self.spawn_points, spawned_list)
            if vehicle:
                vehicles[vehicle_id] = vehicle
                spawned_list.append(vehicle)
                with suppress(Exception):
                    vehicle.set_autopilot(True)
        
        return vehicles
    
    def _process_traffic_lights(self, fact_writer: FactWriter, run_idx: int, camera: CameraManager):
        """Process traffic light projections and write facts."""
        for light in self.traffic_lights:
            if light.id != 9:  # Filter for specific light ID
                continue
            
            points = []
            waypoints = light.get_affected_lane_waypoints()
            
            for wp in waypoints:
                loc = wp.transform.location
                loc.z = max(loc.z, 0.5)  # Ensure above ground
                
                camera_transform = camera.sensor.get_transform() if camera.sensor else camera.transform
                status, result = self.projection_utils.world_point_to_image(
                    loc, camera_transform,
                    self.config.image_width, self.config.image_height,
                    self.config.camera_fov
                )
                
                if status == "valid":
                    points.append(result)
                elif self.config.proj_debug:
                    fact_writer.write_debug(f'{light.id},"{status}","{result}"')
            
            # Calculate line equation from farthest points
            if len(points) >= 2:
                pairs = [(p1, p2, self.projection_utils.euclidean_distance(p1, p2)) 
                        for p1, p2 in combinations(points, 2)]
                if pairs:
                    farthest = max(pairs, key=lambda x: x[2])
                    a, b, c = self.projection_utils.line_from_two_points(farthest[0], farthest[1])
                    fact_writer.write_traffic_light(run_idx, light.id, a, b, c)
    
    def run_single(self, run_idx: int):
        """Execute a single simulation run."""
        save_dir = os.path.join(self.config.parent_dir, f'simulation_{run_idx}')
        os.makedirs(save_dir, exist_ok=True)
        
        logging.info(f"Starting run {run_idx}")
        
        # Clear existing vehicles
        self.vehicle_manager.clear_all_vehicles()
        
        # Spawn vehicles
        vehicles = self._spawn_vehicles(run_idx)
        
        # Setup camera
        spectator = self.world.get_spectator()
        camera = CameraManager(self.world, self.config)
        camera.spawn(spectator.get_transform())
        
        # Setup controls
        manual_control = carla.VehicleControl(throttle=0.65, steer=0.0, brake=0.0)
        stop_control = carla.VehicleControl(throttle=0.0, brake=1.0)
        
        facts_path = os.path.join(self.config.parent_dir, f"run_{run_idx}.lp")
        frames_per_image = max(1, int(round(1.0 / self.config.synchronous_delta)))
        
        try:
            with FactWriter(facts_path) as fact_writer:
                # Write traffic light facts
                self._process_traffic_lights(fact_writer, run_idx, camera)
                
                # Main simulation loop
                light_state = None
                for frame in range(self.config.frames_per_run):
                    # Apply manual control to vehicle 1
                    if 1 in vehicles and vehicles[1].is_alive:
                        with suppress(Exception):
                            vehicles[1].apply_control(manual_control)
                    
                    # Advance simulation
                    self.world.tick()
                    
                    # Process vehicle projections
                    vehicle_pixels = []
                    for vehicle_id, vehicle in vehicles.items():
                        if not vehicle or not vehicle.is_alive:
                            continue
                        
                        try:
                            loc = vehicle.get_location()
                            camera_transform = camera.sensor.get_transform() if camera.sensor else camera.transform
                            
                            status, result = self.projection_utils.world_point_to_image(
                                loc, camera_transform,
                                self.config.image_width, self.config.image_height,
                                self.config.camera_fov
                            )
                            
                            if status == "valid":
                                u, v = result
                                fact_writer.write_position(run_idx, frame, vehicle_id, u, v)
                                vehicle_pixels.append((u, v, vehicle_id))
                        
                        except Exception as e:
                            logging.debug(f"Projection error for vehicle {vehicle_id}: {e}")
                    
                    # Save image periodically
                    if frame % frames_per_image == 0:
                        latest_img = camera.get_latest_image()
                        if latest_img:
                            filename = os.path.join(save_dir, f'image_{frame:03d}.png')
                            try:
                                state = carla.TrafficLightState.Green
                                if self.traffic_lights:
                                    with suppress(Exception):
                                        state = self.traffic_lights[0].get_state()
                                
                                ImageProcessor.save_with_overlay(
                                    latest_img, filename, state, 
                                    vehicle_pixels, self.config
                                )
                            except Exception as e:
                                logging.error(f"Failed to save image: {e}")
                    
                    # Record traffic light states
                    for light in self.traffic_lights:
                        if light.id != 9:
                            continue
                        with suppress(Exception):
                            state = light.get_state()
                            if state != light_state:
                                light_state = state
                                fact_writer.write_light_state(
                                    run_idx, frame, light.id, str(state)
                                )
                    
                    # Example event: change traffic light state
                    if frame == int(self.config.frames_per_run // 2.5):
                        for light in self.traffic_lights:
                            if light.id == 9:
                                light.set_state(carla.TrafficLightState.Green)
                                logging.info(f"Traffic light reset at frame {frame}")
                
                # Stop all vehicles at end
                for vehicle in vehicles.values():
                    if vehicle and vehicle.is_alive:
                        with suppress(Exception):
                            vehicle.apply_control(stop_control)
                            if hasattr(vehicle, 'set_autopilot'):
                                vehicle.set_autopilot(False)
        
        finally:
            # Cleanup
            camera.destroy()
            for vehicle in vehicles.values():
                with suppress(Exception):
                    vehicle.destroy()
        
        logging.info(f"Run {run_idx} complete. Facts saved to: {facts_path}")
    
    def run_all(self):
        """Execute all simulation runs."""
        # Setup synchronous mode
        settings = self.world.get_settings()
        original_sync = settings.synchronous_mode
        original_delta = settings.fixed_delta_seconds
        
        try:
            settings.synchronous_mode = True
            settings.fixed_delta_seconds = self.config.synchronous_delta
            self.world.apply_settings(settings)
            logging.info("World set to synchronous mode")
            
            # Position spectator
            spectator = self.world.get_spectator()
            spectator.set_transform(
                carla.Transform(
                    carla.Location(x=-40.2, y=-67.6, z=20),
                    carla.Rotation(pitch=-90, yaw=90)
                )
            )
            
            # Run simulations
            for i in range(self.config.run_count):
                self.run_single(i)
                logging.info(f"Completed run {i+1}/{self.config.run_count}")
        
        finally:
            # Restore original settings
            try:
                settings.synchronous_mode = original_sync
                settings.fixed_delta_seconds = original_delta
                self.world.apply_settings(settings)
                logging.info("World settings restored")
            except Exception:
                pass


# ============================================================================
# MAIN ENTRY POINT
# ============================================================================

def main():
    """Main entry point for the simulation."""
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s %(levelname)s: %(message)s'
    )
    
    # Initialize configuration
    config = SimulationConfig()
    
    # Connect to CARLA
    client = carla.Client(config.client_host, config.client_port)
    client.set_timeout(config.client_timeout)
    world = client.get_world()
    
    # Run simulation
    try:
        runner = SimulationRunner(world, config)
        runner.run_all()
    except Exception as e:
        logging.error(f"Simulation failed: {e}")
        raise


if __name__ == '__main__':
    main()