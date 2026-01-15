"""Common configuration constants for CARLA scenarios."""

# Simulation settings
PARENT_DIR = 'simulations'
RUN_COUNT = 25  # Number of simulation runs per scenario
FRAMES_PER_RUN = 600  # 600 frames at 20 FPS = 30 seconds per run
SYNCHRONOUS_FIXED_DELTA = 0.05  # seconds per tick -> 20 ticks per second
SYNC_DELTA = SYNCHRONOUS_FIXED_DELTA  # Alias for backward compatibility

# Image and camera settings
IMAGE_SIZE_X = 800
IMAGE_SIZE_Y = 600
CAMERA_FOV = 90.0

# CARLA client settings
CLIENT_HOST = 'localhost'
CLIENT_PORT = 2000
CLIENT_TIMEOUT = 10.0

# Vehicle spawning settings
SAFE_SPAWN_MIN_DIST = 6.0
EXTRA_CAR_IDS = range(3, 11)  # Extra cars with IDs 3-10

# Debug settings
DRAW_BBOXES = False  # Toggle bounding box drawing
PROJ_DEBUG = False   # Enable debug for failed projections

# Performance optimization - frame skipping for smooth rendering
# Only process facts every N frames while simulation ticks every frame
PROCESS_EVERY_N_FRAMES = 3  # Process every 3 frames, tick every frame (smooth 60 FPS appearance)
# This keeps determinism while avoiding per-frame blocking

# Allowed vehicle makes
ALLOWED_MAKES = {
    'audi', 'citroen', 'chevrolet', 'dodge', 'jeep', 'mercedes',
    'lincoln', 'mini', 'seat', 'volkswagen', 'tesla', 'nissan', 'ford', 'bmw'
}
