import carla
import random
import os
import cv2
import numpy as np
import time

# === Configuration ===
OUTPUT_DIR = "dataset"
IMG_WIDTH, IMG_HEIGHT = 800, 600
SPECTATOR_HEIGHTS = [20, 30, 40, 50]
VEHICLE_CLASS_ID = 0
FOV = 90

ALLOWED_MAKES = [
    'audi','citroen','chevrolet','dodge','jeep',
    'mercedes','lincoln','mini','seat','volkswagen',
    'tesla','nissan','ford','bmw'
]

# === Intrinsics ===
def get_camera_intrinsics(width, height, fov):
    focal = width / (2.0 * np.tan(fov * np.pi / 360.0))
    K = np.identity(3)
    K[0, 0] = K[1, 1] = focal
    K[0, 2] = width / 2.0
    K[1, 2] = height / 2.0
    return K


# === 3D→2D projection ===
def project_to_image(world_point, world_to_sensor, K):
    point = np.array([world_point.x, world_point.y, world_point.z, 1.0])
    p_cam = world_to_sensor.dot(point)

    # Convert Unreal to camera coordinate system
    # Unreal: +X forward, +Y right, +Z up
    # Camera: +X right, +Y down, +Z forward
    point_camera = np.array([
        p_cam[1],     # X_right = Y_world
        -p_cam[2],    # Y_down = -Z_world
        p_cam[0]      # Z_forward = X_world
    ])

    if point_camera[2] <= 0:
        return None

    # Projection
    u = (K[0, 0] * (point_camera[0] / point_camera[2])) + K[0, 2]
    v = (K[1, 1] * (point_camera[1] / point_camera[2])) + K[1, 2]

    if 0 <= u < K[0, 2] * 2 and 0 <= v < K[1, 2] * 2:
        return int(u), int(v)
    return None


# === Bounding boxes in YOLO format ===
def yolo_bbox_from_actor(actor, world_to_sensor, K, image_w, image_h):
    bb = actor.bounding_box
    verts = [actor.get_transform().transform(v) for v in bb.get_local_vertices()]
    pts = [project_to_image(v, world_to_sensor, K) for v in verts]
    pts = [p for p in pts if p is not None]

    if not pts:
        return None

    x_coords, y_coords = zip(*pts)
    x_min, x_max = max(min(x_coords), 0), min(max(x_coords), image_w - 1)
    y_min, y_max = max(min(y_coords), 0), min(max(y_coords), image_h - 1)

    if x_max <= x_min or y_max <= y_min:
        return None

    # Normalize for YOLO
    x_center = (x_min + x_max) / 2 / image_w
    y_center = (y_min + y_max) / 2 / image_h
    w = (x_max - x_min) / image_w
    h = (y_max - y_min) / image_h

    return f"{VEHICLE_CLASS_ID} {x_center:.6f} {y_center:.6f} {w:.6f} {h:.6f}"


def contains_make(bp_id):
    return any(m in bp_id.lower() for m in ALLOWED_MAKES)


# === Main ===
def main():
    client = carla.Client('localhost', 2000)
    client.set_timeout(10.0)
    world = client.get_world()

    blueprint_library = world.get_blueprint_library()
    vehicle_blueprints = [bp for bp in blueprint_library.filter('vehicle.*') if contains_make(bp.id)]

    os.makedirs(os.path.join(OUTPUT_DIR, "images"), exist_ok=True)
    os.makedirs(os.path.join(OUTPUT_DIR, "labels"), exist_ok=True)

    carla_map = world.get_map()
    waypoints = carla_map.generate_waypoints(distance=50.0)

    spectator = world.get_spectator()
    camera_bp = blueprint_library.find('sensor.camera.rgb')
    camera_bp.set_attribute('image_size_x', str(IMG_WIDTH))
    camera_bp.set_attribute('image_size_y', str(IMG_HEIGHT))
    camera_bp.set_attribute('fov', str(FOV))

    intrinsics = get_camera_intrinsics(IMG_WIDTH, IMG_HEIGHT, FOV)
    frame_id = 0

    for wp in waypoints:
        # Clear vehicles
        for a in world.get_actors().filter('vehicle.*'):
            a.destroy()

        vehicles = []
        spawn_points = carla_map.get_spawn_points()
        nearby = [sp for sp in spawn_points if sp.location.distance(wp.transform.location) < 30]

        for sp in nearby:
            vehicle_bp = random.choice(vehicle_blueprints)
            vehicle = world.try_spawn_actor(vehicle_bp, sp)
            if vehicle:
                vehicles.append(vehicle)

        for height in SPECTATOR_HEIGHTS:
            loc = carla.Location(x=wp.transform.location.x, y=wp.transform.location.y, z=height)
            rot = carla.Rotation(pitch=-90.0, yaw=0.0, roll=0.0)
            spectator.set_transform(carla.Transform(loc, rot))

            cam_transform = carla.Transform(loc, rot)
            camera = world.spawn_actor(camera_bp, cam_transform)
            image_saved = []

            def save_image(image):
                img_filename = f"{frame_id:06d}.jpg"
                lbl_filename = f"{frame_id:06d}.txt"
                img_path = os.path.join(OUTPUT_DIR, "images", img_filename)
                lbl_path = os.path.join(OUTPUT_DIR, "labels", lbl_filename)

                array = np.frombuffer(image.raw_data, dtype=np.uint8)
                array = array.reshape((IMG_HEIGHT, IMG_WIDTH, 4))[:, :, :3]
                world_to_sensor = np.array(image.transform.get_inverse_matrix())

                labels = []
                for v in vehicles:
                    bbox = yolo_bbox_from_actor(v, world_to_sensor, intrinsics, IMG_WIDTH, IMG_HEIGHT)
                    if bbox:
                        labels.append(bbox)

                # Optional: visualize boxes for debugging
                debug = array.copy()
                for bbox_str in labels:
                    _, cx, cy, w, h = map(float, bbox_str.split())
                    x1 = int((cx - w / 2) * IMG_WIDTH)
                    y1 = int((cy - h / 2) * IMG_HEIGHT)
                    x2 = int((cx + w / 2) * IMG_WIDTH)
                    y2 = int((cy + h / 2) * IMG_HEIGHT)
                    cv2.rectangle(debug, (x1, y1), (x2, y2), (0, 255, 0), 2)

                cv2.imwrite(img_path, array)
                cv2.imwrite(img_path.replace(".jpg", "_debug.jpg"), debug)

                with open(lbl_path, "w") as f:
                    f.write("\n".join(labels))

                print(f"Frame {frame_id:06d}: {len(labels)} labels.")
                image_saved.append(True)

            camera.listen(lambda image: save_image(image))
            start = time.time()
            while not image_saved and time.time() - start < 5:
                world.tick()

            camera.stop()
            camera.destroy()
            frame_id += 1

        for v in vehicles:
            v.destroy()

    print("Dataset generation complete.")


if __name__ == "__main__":
    main()
