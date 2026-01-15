"""Vehicle spawning utilities for CARLA scenarios."""

import random
from contextlib import suppress
from .config import SAFE_SPAWN_MIN_DIST, ALLOWED_MAKES


def contains_make(bp_id: str) -> bool:
    """
    Check if a blueprint ID contains an allowed vehicle make.

    Args:
        bp_id: Blueprint ID string

    Returns:
        True if blueprint contains an allowed make
    """
    return any(m in bp_id.lower() for m in ALLOWED_MAKES)


def get_safe_spawn_point(spawn_points, existing_actors, min_dist=SAFE_SPAWN_MIN_DIST):
    """
    Find a spawn point that is far enough from existing actors.

    Args:
        spawn_points: List of available spawn points
        existing_actors: List of already spawned actors
        min_dist: Minimum distance required from existing actors

    Returns:
        A safe spawn point or None if no safe point found
    """
    random.shuffle(spawn_points)
    for spawn_point in spawn_points:
        is_safe = True
        for actor in existing_actors:
            try:
                if not actor.is_alive:
                    continue
                if spawn_point.location.distance(actor.get_location()) <= min_dist:
                    is_safe = False
                    break
            except Exception:
                continue
        if is_safe:
            return spawn_point
    return None


def try_spawn_actor(world, blueprint, spawn_points, spawned_actors, max_retries=6):
    """
    Attempt to spawn an actor at a safe location.

    Args:
        world: CARLA world object
        blueprint: Vehicle blueprint to spawn
        spawn_points: List of available spawn points
        spawned_actors: List of already spawned actors
        max_retries: Maximum number of spawn attempts

    Returns:
        Spawned actor or None if all attempts failed
    """
    for _ in range(max_retries):
        safe_point = get_safe_spawn_point(spawn_points, spawned_actors)
        if not safe_point:
            return None
        actor = world.try_spawn_actor(blueprint, safe_point)
        if actor:
            return actor
    return None


def clear_vehicles(world):
    """
    Destroy all vehicles in the world.

    Args:
        world: CARLA world object
    """
    for a in world.get_actors().filter('vehicle.*'):
        with suppress(Exception):
            a.destroy()


def get_allowed_vehicles(blueprint_library):
    """
    Filter vehicle blueprints to only include allowed makes.

    Args:
        blueprint_library: CARLA blueprint library

    Returns:
        List of allowed vehicle blueprints
    """
    return [bp for bp in blueprint_library.filter('vehicle.*') if contains_make(bp.id)]
