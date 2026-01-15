import carla

# Function to destroy all vehicles
def destroy_all_vehicles():
    # Connect to CARLA
    client = carla.Client('localhost', 2000)
    client.set_timeout(2.0)
    world = client.get_world()
    actors = world.get_actors()
    vehicles = actors.filter('vehicle.*')
    for vehicle in vehicles:
        vehicle.destroy()

if __name__ == '__main__':
    # Destroy all vehicles
    destroy_all_vehicles()
