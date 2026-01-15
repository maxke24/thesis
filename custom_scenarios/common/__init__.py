"""Common utilities for CARLA custom scenarios."""

# Configuration
from .config import *

# Camera utilities
from .camera import PersistentCamera

# Projection utilities
from .projection import intrinsics_from_fov, world_point_to_image, line_from_two_points

# Spawning utilities
from .spawn import (
    contains_make,
    get_safe_spawn_point,
    try_spawn_actor,
    clear_vehicles,
    get_allowed_vehicles
)

# General utilities
from .utils import ensure_dir, euclidean, carla_image_to_pil, get_forward_vector, calculate_car_line, capture_and_save_image

# CARLA setup utilities
from .carla_setup import (
    setup_carla_client,
    setup_synchronous_mode,
    restore_world_settings,
    setup_traffic_manager
)

# Facts writer utilities
from .facts_writer import FactsWriter, facts_writer

# Violation detection utilities
from .violation_detection import (
    run_clingo,
    parse_violations,
    extract_violation_frames,
    detect_violations_and_frames,
    save_violation_images
)

__all__ = [
    # Config
    'PARENT_DIR', 'RUN_COUNT', 'FRAMES_PER_RUN', 'SYNCHRONOUS_FIXED_DELTA',
    'IMAGE_SIZE_X', 'IMAGE_SIZE_Y', 'CAMERA_FOV', 'PROCESS_EVERY_N_FRAMES',
    'CLIENT_HOST', 'CLIENT_PORT', 'CLIENT_TIMEOUT',
    'SAFE_SPAWN_MIN_DIST', 'EXTRA_CAR_IDS',
    'DRAW_BBOXES', 'PROJ_DEBUG', 'ALLOWED_MAKES',

    # Camera
    'PersistentCamera',

    # Projection
    'intrinsics_from_fov', 'world_point_to_image', 'line_from_two_points',

    # Spawning
    'contains_make', 'get_safe_spawn_point', 'try_spawn_actor',
    'clear_vehicles', 'get_allowed_vehicles',

    # Utils
    'ensure_dir', 'euclidean', 'carla_image_to_pil', 'get_forward_vector',
    'calculate_car_line', 'capture_and_save_image',

    # CARLA setup
    'setup_carla_client', 'setup_synchronous_mode',
    'restore_world_settings', 'setup_traffic_manager',

    # Facts writer
    'FactsWriter', 'facts_writer',

    # Violation detection
    'run_clingo', 'parse_violations', 'extract_violation_frames',
    'detect_violations_and_frames', 'save_violation_images'
]
