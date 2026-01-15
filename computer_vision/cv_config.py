#!/usr/bin/env python3
"""
Configuration file for computer vision tools (images_to_video.py and multitracking.py).

Change SCENARIO to switch between different violation types.
"""

import os
from pathlib import Path

# ============================================================================
# SCENARIO SELECTION - Change this to process different violations
# ============================================================================
# Options: 'red_light_violation', 'lane_change', 'undertaking', 'right_of_way', 'red_light_t_split'
SCENARIO = 'red_light_violation'

# ============================================================================
# PATH CONFIGURATION
# ============================================================================
# Get the project root directory (docker_carla_test)
SCRIPT_DIR = Path(__file__).parent.resolve()
PROJECT_ROOT = SCRIPT_DIR.parent.parent
CUSTOM_SCENARIOS_DIR = PROJECT_ROOT / "examples" / "custom_scenarios"

# Scenario-specific paths
SCENARIO_DIR = CUSTOM_SCENARIOS_DIR / SCENARIO
SIMULATIONS_DIR = SCENARIO_DIR / "simulations"

# YOLO model path
YOLO_MODEL_PATH = CUSTOM_SCENARIOS_DIR / "yolov8m_finetuned.pt"

# ============================================================================
# MULTITRACKING CONFIGURATION
# ============================================================================
# Toggle slow visualization mode (False = fastest speed)
SLOW_MODE = False

# YOLO detection confidence threshold
CONFIDENCE_THRESHOLD = 0.55

# Traffic light detection pixel coordinates (scenario-specific)
# Format: (y, x) - adjust these per scenario if needed
TRAFFIC_LIGHT_PIXEL = {
    'red_light_violation': (457, 451),
    'lane_change': None,  # No traffic light in this scenario
    'undertaking': None,
    'right_of_way': (457, 451),  # Adjust if different
    'red_light_t_split': (457, 451),
}

# ============================================================================
# VIDEO CREATION CONFIGURATION
# ============================================================================
# Default FPS for video creation (matches CARLA synchronous mode)
DEFAULT_FPS = 20

# Video codec (mp4v is widely compatible)
VIDEO_CODEC = 'mp4v'

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================
def get_scenario_simulations_dir():
    """Get the simulations directory for the current scenario."""
    return SIMULATIONS_DIR

def get_traffic_light_pixel():
    """Get traffic light pixel coordinates for current scenario."""
    return TRAFFIC_LIGHT_PIXEL.get(SCENARIO)

def validate_paths():
    """Validate that required paths exist."""
    if not SCENARIO_DIR.exists():
        raise FileNotFoundError(
            f"Scenario directory not found: {SCENARIO_DIR}\n"
            f"Valid scenarios: red_light_violation, lane_change, undertaking, right_of_way, red_light_t_split"
        )

    if not SIMULATIONS_DIR.exists():
        raise FileNotFoundError(
            f"Simulations directory not found: {SIMULATIONS_DIR}\n"
            f"Run the scenario script first to generate simulations."
        )

    if not YOLO_MODEL_PATH.exists():
        raise FileNotFoundError(
            f"YOLO model not found: {YOLO_MODEL_PATH}\n"
            f"Ensure yolov8m_finetuned.pt exists in custom_scenarios/"
        )

# ============================================================================
# DISPLAY CONFIGURATION
# ============================================================================
if __name__ == "__main__":
    print("=" * 70)
    print("Computer Vision Tools Configuration")
    print("=" * 70)
    print(f"Current Scenario: {SCENARIO}")
    print(f"Scenario Directory: {SCENARIO_DIR}")
    print(f"Simulations Directory: {SIMULATIONS_DIR}")
    print(f"YOLO Model: {YOLO_MODEL_PATH}")
    print(f"Traffic Light Pixel: {get_traffic_light_pixel()}")
    print("=" * 70)

    try:
        validate_paths()
        print("✓ All paths validated successfully")
    except FileNotFoundError as e:
        print(f"✗ Validation Error: {e}")
