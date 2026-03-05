from simulator import Simulator
from utils import load_config
from argparse import ArgumentParser
from robot import load_robots, mutate
import numpy as np
import copy

def max_choice(robots, fitness):
    mask = fitness >= max_fitness
    unsort_keep = robots[mask]
    unsort_keep_fitness = fitness[mask]
    sorted_idx = np.argsort(unsort_keep_fitness)[::-1]  # Sort keep
    keep = unsort_keep[sorted_idx]
    keep_fitness = unsort_keep_fitness[sorted_idx]
    return keep, keep_fitness

def top_percent_choice(robots, fitness, num_robots, p=20):
    k = int(num_robots*(p/100))
    sorted_idx = np.argsort(fitness)[::-1]  # Sort keep
    keep = robots[sorted_idx][:k]
    keep_fitness = fitness[sorted_idx][:k]

    return keep, keep_fitness

# Importance sample which robots to mutate based on their fitness
def mutate_robots(robots, fitness, n_mutations=None):
    if n_mutations is None:
        n_mutations = len(robots)

    # Importance sampling weights
    weights = fitness - fitness.min() + 1e-8
    probs = weights / weights.sum()

    # Sample indices with replacement
    selected_idx = np.random.choice(
        len(robots),
        size=n_mutations,
        replace=True,
        p=probs
    )

    mutated = [mutate(robots[i]) for i in selected_idx]
    return mutated

def init_generation(config, num_robots, keep, keep_fitness, mut=True):
    # Randomly sample robots
    # NOTE: the number of robots should match the number of parallel simulations allocated in the simulator config

    # If keep is empty (first iteration) randomly sample robots
    if keep.shape[0] == 0:
        robots = np.array(load_robots(num_robots=num_robots))
    else:
        offspring = mutate_robots(keep, keep_fitness, n_mutations=num_robots-keep.shape[0])
        robots = np.hstack([keep, offspring])

    # Extract the number of masses and springs in each robot
    num_masses = [robot["n_masses"] for robot in robots]
    num_springs = [robot["n_springs"] for robot in robots]
    # Find the largest number of masses and springs in any robot
    max_num_masses = max(num_masses)
    max_num_springs = max(num_springs)
    # Save the maximum number of masses and springs to the simulator config
    # NOTE: this is essential to ensure the simulator allocates the correct amount of memory for the simulation
    config["simulator"]["n_masses"] = max_num_masses
    config["simulator"]["n_springs"] = max_num_springs

    # Extract the masses and springs from each robot
    masses = [robot["masses"] for robot in robots]
    springs = [robot["springs"] for robot in robots]

    # Initialize the simulator
    simulator = Simulator(sim_config=config["simulator"], taichi_config=config["taichi"],seed=config["seed"], needs_grad=True)

    # Initialize the simulator state with the unique geometries of the robots
    simulator.initialize(masses, springs)

    return simulator, robots

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml")
    args = parser.parse_args()

    # Load the configuration
    config = load_config(args.config)

    # Set the random seed for reproducibility
    np.random.seed(config["seed"])

    # Initialize first generation
    num_robots = config["simulator"]["n_sims"]
    keep = np.array([])
    keep_fitness = np.array([])

    best_ever_robot = None
    best_ever_control = None
    best_ever_max_masses = None
    best_ever_max_springs = None

    num_generations = 10
    max_fitness = 0.0
    for i in range(num_generations):
        # Initialize the next generation
        simulator, robots = init_generation(config, num_robots, keep=keep, keep_fitness=keep_fitness)

        # Train the robots to perform locomotion
        # The number of learning steps is specified in the configuration
        fitness_history = simulator.train() # numpy array of shape (n_robots, n_learning_steps)

        # Save the fitness history to a file
        np.save("fitness_history.npy", fitness_history)

        # Get all robots with fitness greater than the current max
        old_keep = keep
        old_fitness = keep_fitness
        fitness = fitness_history[:, -1]
        # keep, keep_fitness = max_choice(robots, fitness)
        keep, keep_fitness = top_percent_choice(robots, fitness, num_robots, p=30)

        # Update the current max fitness
        best_idx = np.argmax(fitness)
        max_gen_fitness = np.max(fitness)

        # Update best all time robot
        if max_gen_fitness > max_fitness:
            max_fitness = max_gen_fitness

            best_ever_robot = copy.deepcopy(robots[best_idx])
            best_ever_control = simulator.get_control_params([best_idx])[0]
            best_ever_max_masses = config["simulator"]["n_masses"]
            best_ever_max_springs = config["simulator"]["n_springs"]
        max_fitness = max(max_fitness, max_gen_fitness)
        print(f'Generation: {i+1}/{num_generations}      Max fitness: {max_fitness}     Max Generation Fitness: {max_gen_fitness}      Num keep: {keep.shape[0]}/{robots.shape[0]}')
        if keep.shape[0] == 0:
            keep = old_keep
            keep_fitness = old_fitness
            print('New generation is unfit, keeping parents')

    # Sort the robots by fitness
    ranking = np.argsort(fitness)[::-1]
    ranked_robots = [robots[i] for i in ranking]
    # Select the top 3 performers
    top_3_idxs = ranking[:3]
    top_3_robots = [robots[i] for i in top_3_idxs]
    # Extract the control parameters of the top 3 performers, save best all time
    if best_ever_robot is not None:
        best_ever_robot["control_params"] = best_ever_control
        best_ever_robot["max_n_masses"] = best_ever_max_masses
        best_ever_robot["max_n_springs"] = best_ever_max_springs

        np.save("best_ever_robot.npy", best_ever_robot)
        print(f"Saved best ever robot with fitness {max_fitness}")
    top_3_control_params = simulator.get_control_params(top_3_idxs)
    # Save each of the top 3 robots and their control parameters to a file
    for i in range(3):
        robot = top_3_robots[i]
        control_params = top_3_control_params[i]
        robot["control_params"] = control_params
        # Save the max dimensions used during training so visualizer can recreate the same memory allocation setup in the simulator
        robot["max_n_masses"] = config["simulator"]["n_masses"]
        robot["max_n_springs"] = config["simulator"]["n_springs"]
        np.save(f"robot_{i}.npy", robot)