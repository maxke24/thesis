"""General utility functions for CARLA scenarios."""

import os
import math
import numpy as np
from PIL import Image


def ensure_dir(path: str):
    """
    Ensure a directory exists, creating it if necessary.

    Args:
        path: Directory path to create
    """
    if not os.path.exists(path):
        os.makedirs(path, exist_ok=True)


def euclidean(point_a, point_b):
    """
    Compute Euclidean distance between two points of any dimension.

    Args:
        point_a: First point as tuple/list
        point_b: Second point as tuple/list

    Returns:
        Euclidean distance
    """
    return math.sqrt(sum((coord_a - coord_b)**2 for coord_a, coord_b in zip(point_a, point_b)))


def carla_image_to_pil(carla_image):
    """
    Convert CARLA image (BGRA format) to PIL RGB image.

    Args:
        carla_image: CARLA image object

    Returns:
        PIL Image in RGB format
    """
    array = np.frombuffer(carla_image.raw_data, dtype=np.uint8)
    array = array.reshape((carla_image.height, carla_image.width, 4))
    bgr = array[:, :, :3]
    rgb = bgr[:, :, ::-1]
    return Image.fromarray(rgb)


def get_forward_vector(yaw_degrees):
    """
    Calculate forward vector from yaw angle.

    Args:
        yaw_degrees: Yaw angle in degrees

    Returns:
        CARLA Vector3D representing forward direction
    """
    import carla
    yaw_rad = math.radians(yaw_degrees)
    return carla.Vector3D(x=math.cos(yaw_rad), y=math.sin(yaw_rad), z=0.0)


def calculate_car_line(car):
    """
    Calculate front line of car bounding box.

    Args:
        car: CARLA vehicle actor

    Returns:
        Tuple of two CARLA Locations representing the front line endpoints
    """
    import carla
    transform = car.get_transform()
    loc = transform.location
    yaw = transform.rotation.yaw
    extent = car.bounding_box.extent

    yaw_rad = math.radians(yaw)
    dx = extent.x
    dy = extent.y
    x1 = loc.x + dx * math.cos(yaw_rad) - dy * math.sin(yaw_rad)
    y1 = loc.y + dx * math.sin(yaw_rad) + dy * math.cos(yaw_rad)

    dy = -extent.y
    x2 = loc.x + dx * math.cos(yaw_rad) - dy * math.sin(yaw_rad)
    y2 = loc.y + dx * math.sin(yaw_rad) + dy * math.cos(yaw_rad)
    return carla.Location(x1, y1, 0.019199), carla.Location(x2, y2, 0.019199)


def capture_and_save_image(camera, frame_num, images_dir, frame_images, frames_per_image=5):
    """
    Capture image from camera and optionally save to disk.

    Args:
        camera: PersistentCamera instance
        frame_num: Current frame number
        images_dir: Directory to save images
        frame_images: Dictionary to store frame images (modified in place)
        frames_per_image: Save every N frames (default: 5)

    Returns:
        The captured image or None
    """
    latest_image = camera.pop_latest_image()
    if latest_image is not None:
        frame_images[frame_num] = latest_image

        if frame_num % frames_per_image == 0:
            image_path = os.path.join(images_dir, f'image_{frame_num:04d}.png')
            latest_image.save_to_disk(image_path)

    return latest_image
