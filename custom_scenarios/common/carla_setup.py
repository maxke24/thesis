"""CARLA world setup and configuration utilities."""

import carla
from .config import CLIENT_HOST, CLIENT_PORT, CLIENT_TIMEOUT, SYNCHRONOUS_FIXED_DELTA


def setup_carla_client(host=CLIENT_HOST, port=CLIENT_PORT, timeout=CLIENT_TIMEOUT):
    """
    Create and configure CARLA client.

    Args:
        host: CARLA server hostname
        port: CARLA server port
        timeout: Connection timeout in seconds

    Returns:
        Configured CARLA client
    """
    client = carla.Client(host, port)
    client.set_timeout(timeout)
    return client


def setup_synchronous_mode(world, delta_seconds=SYNCHRONOUS_FIXED_DELTA):
    """
    Configure world for synchronous mode with fixed time step.

    Args:
        world: CARLA world object
        delta_seconds: Fixed time step in seconds

    Returns:
        Tuple of (original_synchronous_mode, original_delta_seconds)
    """
    settings = world.get_settings()
    was_synchronous = getattr(settings, 'synchronous_mode', False)
    old_fixed_delta = getattr(settings, 'fixed_delta_seconds', None)

    settings.synchronous_mode = True
    settings.fixed_delta_seconds = delta_seconds
    world.apply_settings(settings)

    return was_synchronous, old_fixed_delta


def restore_world_settings(world, synchronous_mode, fixed_delta_seconds):
    """
    Restore world settings to previous values.

    Args:
        world: CARLA world object
        synchronous_mode: Previous synchronous mode setting
        fixed_delta_seconds: Previous fixed delta seconds setting
    """
    try:
        settings = world.get_settings()
        settings.synchronous_mode = synchronous_mode
        if fixed_delta_seconds is not None:
            settings.fixed_delta_seconds = fixed_delta_seconds
        world.apply_settings(settings)
    except Exception:
        pass


def setup_traffic_manager(client, synchronous=True):
    """
    Get and configure traffic manager.

    Args:
        client: CARLA client object
        synchronous: Whether to enable synchronous mode

    Returns:
        Configured traffic manager
    """
    tm = client.get_trafficmanager()
    tm.set_synchronous_mode(synchronous)
    return tm
