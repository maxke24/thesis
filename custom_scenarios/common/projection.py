"""Camera projection utilities for CARLA scenarios."""

import math
from typing import Tuple, Union


def intrinsics_from_fov(width: int, height: int, fov_deg: float) -> Tuple[float, float, float, float]:
    """
    Calculate camera intrinsic parameters from field of view.

    Args:
        width: Image width in pixels
        height: Image height in pixels
        fov_deg: Field of view in degrees

    Returns:
        Tuple of (fx, fy, cx, cy) - focal lengths and principal point
    """
    fx = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
    fy = fx  # square pixels assumption
    cx = width / 2.0
    cy = height / 2.0
    return fx, fy, cx, cy


def world_point_to_image(
    point,
    spectator,
    image_width: int,
    image_height: int,
    fov_deg: float = 90.0,
    near_plane: float = 0.05
) -> Tuple[str, Union[Tuple[int, int], str]]:
    """
    Map a CARLA world point to pixel coordinates in the spectator image.

    Args:
        point: CARLA Location to project
        spectator: CARLA actor (spectator or camera) to project from
        image_width: Image width in pixels
        image_height: Image height in pixels
        fov_deg: Field of view in degrees
        near_plane: Near clipping plane distance

    Returns:
        Tuple of (status, data):
            - 'valid'      -> data = (u, v) pixel coordinates
            - 'behind'     -> data = reason string
            - 'too_close'  -> data = reason string
            - 'out_of_fov' -> data = reason string
            - 'out_of_image' -> data = reason string
    """
    tf = spectator.get_transform()
    cam_loc = tf.location

    forward = tf.get_forward_vector()
    right = tf.get_right_vector()
    up = tf.get_up_vector()

    # Relative vector from camera to point
    dx = point.x - cam_loc.x
    dy = point.y - cam_loc.y
    dz = point.z - cam_loc.z

    # Coordinates in camera frame
    X_cam = dx * right.x + dy * right.y + dz * right.z
    Y_cam = dx * up.x + dy * up.y + dz * up.z
    Z_cam = dx * forward.x + dy * forward.y + dz * forward.z

    if Z_cam <= 0:
        return 'behind', f'point has non-positive depth (Z_cam={Z_cam:.4f})'
    if Z_cam < near_plane:
        return 'too_close', f'point closer than near plane (Z_cam={Z_cam:.4f})'

    fx, fy, cx, cy = intrinsics_from_fov(image_width, image_height, fov_deg)

    half_fov_h = math.radians(fov_deg) / 2.0
    aspect = image_width / image_height
    half_fov_v = math.atan(math.tan(half_fov_h) / aspect)

    ang_x = math.atan2(X_cam, Z_cam)
    ang_y = math.atan2(Y_cam, Z_cam)
    if abs(ang_x) > half_fov_h or abs(ang_y) > half_fov_v:
        return 'out_of_fov', f'angles outside frustum (x={math.degrees(ang_x):.2f}, y={math.degrees(ang_y):.2f})'

    # Note: v axis flips because image origin is top-left
    u = (fx * (X_cam / Z_cam)) + cx
    v = cy - (fy * (Y_cam / Z_cam))

    if not (0 <= u < image_width and 0 <= v < image_height):
        return 'out_of_image', f'pixel outside image bounds (u={u:.1f}, v={v:.1f})'

    return 'valid', (int(round(u)), int(round(v)))


def line_from_two_points(p1: Tuple[float, float], p2: Tuple[float, float]) -> Tuple[float, float, float]:
    """
    Calculate line equation coefficients from two points.

    Line equation: Ax + By + C = 0

    Args:
        p1: First point as (x1, y1)
        p2: Second point as (x2, y2)

    Returns:
        Tuple of (A, B, C) coefficients
    """
    (x1, y1), (x2, y2) = p1, p2

    # General form coefficients
    A = y1 - y2
    B = x2 - x1
    C = x1 * y2 - x2 * y1

    return (A, B, C)
