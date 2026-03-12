import numpy as np
import copy
from swarm_simulator import MultiAgentSimulator
from utils import load_config, plot_robot
from argparse import ArgumentParser
from robot import load_robots, load_joeys, mutate

def top_percent_choice(robots, fitness, num_robots, p=20):
    """Keep top p% robots based on fitness."""
    k = max(int(num_robots * (p/100)), 1)
    sorted_idx = np.argsort(fitness)[::-1]
    keep = [robots[i] for i in sorted_idx[:k]]
    keep_fitness = fitness[sorted_idx[:k]]
    return keep, keep_fitness

def mutate_robots(robots, fitness, n_mutations=None):
    """Mutate robots according to fitness-weighted probability."""
    if n_mutations is None:
        n_mutations = len(robots)
    temp = 0.5
    exp_f = np.exp((fitness - fitness.max()) / temp)
    probs = exp_f / exp_f.sum()
    selected_idx = np.random.choice(len(robots), size=n_mutations, replace=True, p=probs)
    return [mutate(robots[i]) for i in selected_idx]

def init_generation(config, num_robots, keep, robots=None):
    """Initialize a new generation of robots without mutating."""
    if not keep:
        # First generation: create all robots randomly
        active = load_robots(1)
        joeys = load_joeys(num_robots - 1)
        robots = active + joeys
    else:
        # Active robot stays, the rest are joeys
        active_keep = [keep[0]]
        num_copies = num_robots - len(active_keep)
        robots = [copy.deepcopy(active_keep[0])] + load_joeys(num_copies)
        # robots = [copy.deepcopy(active_keep[0])] + load_robots(num_copies)

    # Place robots near each other
    offsets = np.array([[i*0.5, 0] for i in range(num_robots)])
    for idx, robot in enumerate(robots):
        robot["masses"] = robot["masses"].copy() + offsets[idx]

    # Update simulator max sizes
    config["simulator"]["n_masses"] = max(r["n_masses"] for r in robots)
    config["simulator"]["n_springs"] = max(r["n_springs"] for r in robots)

    # Extract masses and springs
    masses = [r["masses"] for r in robots]
    springs = [r["springs"] for r in robots]

    simulator = MultiAgentSimulator(
        sim_config=config["simulator"],
        taichi_config=config["taichi"],
        seed=config["seed"],
        needs_grad=True
    )
    simulator.initialize(masses, springs, spacing=config['simulator']['spacing'])
    return simulator, robots

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, default="config_swarm.yaml")
    parser.add_argument("--generations", type=int, default=20)
    args = parser.parse_args()

    config = load_config(args.config)
    np.random.seed(config["seed"])

    num_robots = config["simulator"]["n_sims"]
    keep, keep_fitness = [], np.array([-np.inf])
    best_group_dict = {
        'best_group_ever': None,
        'best_group_fitness': -np.inf
    }
    num_generations = args.generations
    num_mutations = 5

    def save_best():
        if best_group_dict['best_group_ever'] is not None:
            np.save("best_group.npy", best_group_dict)
            print(f"Saved best cooperative group with fitness {best_group_dict['best_group_fitness']:.4f}")
        else:
            print("No best group to save.")

    try:
        for gen in range(num_generations):
            simulator, robots = init_generation(config, num_robots, keep, robots if gen>0 else None)
            fitness_history = simulator.train()  # shape: (n_robots, n_learning_steps)

            # Compute group COM displacements
            group_fitness = fitness_history[:, -1].mean()

            # Assign fitness only to the first robot
            fitness = np.zeros(num_robots)
            fitness[0] = group_fitness

            # Evolve only active robot
            if fitness[0] > keep_fitness[0]:
                keep = [robots[0]]
                keep_fitness = np.array([fitness[0]])

            # Update group ever
            if group_fitness > best_group_dict['best_group_fitness']:
                best_group_dict['best_group_fitness'] = group_fitness
                best_group_dict['best_group_ever'] = copy.deepcopy(robots)  # original robots
                best_group_dict['max_n_masses'] = simulator.max_n_masses[None]
                best_group_dict['max_n_springs'] = simulator.max_n_springs[None]
                for idx, r in enumerate(best_group_dict['best_group_ever']):
                    r["control_params"] = simulator.get_control_params([idx])[0]

            # Mutate for next gen
            offspring = mutate_robots(keep, keep_fitness, n_mutations=1)
            robots = [offspring[0]] + robots[1:]

            max_gen_fitness = fitness_history[:, -1].max()
            print(f"Gen {gen+1}/{num_generations} | Gen Group Fitness: {group_fitness:.4f} | Max Gen Individual Fitness: {max_gen_fitness:.4f} | Best Group Fitness: {best_group_dict['best_group_fitness']:.4f}")
    
    except KeyboardInterrupt:
        print("\KeyboardInterrupt, saving current best")

    finally:
        save_best()