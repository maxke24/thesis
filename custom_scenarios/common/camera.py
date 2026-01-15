"""Camera utilities for CARLA scenarios."""

import queue as _queue
from contextlib import suppress
from .config import IMAGE_SIZE_X, IMAGE_SIZE_Y, CAMERA_FOV


class PersistentCamera:
    """
    A camera sensor that persists across simulation ticks.

    Captures images and stores them in a queue for later retrieval.
    """

    def __init__(self, world, parent_transform, size_x=IMAGE_SIZE_X, size_y=IMAGE_SIZE_Y, fov=CAMERA_FOV):
        """
        Initialize the persistent camera.

        Args:
            world: CARLA world object
            parent_transform: Transform to attach camera to
            size_x: Image width in pixels
            size_y: Image height in pixels
            fov: Field of view in degrees
        """
        self.world = world
        self.bp = world.get_blueprint_library().find('sensor.camera.rgb')
        self.bp.set_attribute('image_size_x', str(size_x))
        self.bp.set_attribute('image_size_y', str(size_y))
        self.bp.set_attribute('fov', str(fov))
        self.transform = parent_transform
        self.sensor = None
        self.queue = _queue.Queue()

    def spawn(self):
        """Spawn the camera sensor in the world."""
        if self.sensor:
            return
        self.sensor = self.world.spawn_actor(self.bp, self.transform)

        def _on_image(img):
            try:
                self.queue.put(img)
            except Exception:
                return
            # Keep only latest few images
            while self.queue.qsize() > 5:
                with suppress(Exception):
                    self.queue.get_nowait()

        self.sensor.listen(_on_image)

    def set_transform(self, transform):
        """
        Update the camera transform.

        Args:
            transform: New transform for the camera
        """
        self.transform = transform
        if self.sensor:
            with suppress(Exception):
                self.sensor.set_transform(transform)

    def pop_latest_image(self):
        """
        Get the latest captured image from the queue.

        Returns:
            Latest CARLA image or None if queue is empty
        """
        latest = None
        while True:
            try:
                latest = self.queue.get_nowait()
            except _queue.Empty:
                break
        return latest

    def destroy(self):
        """Clean up and destroy the camera sensor."""
        if self.sensor:
            with suppress(Exception):
                self.sensor.stop()
                self.sensor.destroy()
            self.sensor = None
