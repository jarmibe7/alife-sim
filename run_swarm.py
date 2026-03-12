import numpy as np
import copy
from swarm_simulator import MultiAgentSimulator
from utils import load_config, plot_robot
from argparse import ArgumentParser
from robot import load_robots, mutate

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

def init_generation(config, num_robots, keep, robots, fitness):
    """Initialize a new generation of robots."""
    if len(keep) == 0:
        robots = load_robots(num_robots)
    else:
        num_random = max(1, int(0.1 * num_robots))
        num_mutations = num_robots - len(keep) - num_random

        offspring = mutate_robots(robots, fitness, n_mutations=num_mutations)
        random_robots = load_robots(num_random)

        robots = [copy.deepcopy(r) for r in keep] + offspring + random_robots

    # Place robots near each other
    offsets = np.array([[i*0.5, 0] for i in range(num_robots)])
    for idx, robot in enumerate(robots):
        robot["masses"] = robot["masses"].copy() + offsets[idx]

    # Update simulator max sizes
    config["simulator"]["n_masses"] = max([r["n_masses"] for r in robots])
    config["simulator"]["n_springs"] = max([r["n_springs"] for r in robots])

    # Extract masses and springs
    masses = [r["masses"] for r in robots]
    springs = [r["springs"] for r in robots]

    simulator = MultiAgentSimulator(sim_config=config["simulator"], taichi_config=config["taichi"],
                          seed=config["seed"], needs_grad=True)
    simulator.initialize(masses, springs, spacing=0.05)
    return simulator, robots

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--config", type=str, default="config_swarm.yaml")
    parser.add_argument("--generations", type=int, default=20)
    args = parser.parse_args()

    config = load_config(args.config)
    np.random.seed(config["seed"])

    num_robots = config["simulator"]["n_sims"]
    keep, keep_fitness = [], np.array([])
    best_group_ever, best_group_fitness = None, -np.inf
    num_generations = args.generations

    for gen in range(num_generations):
        simulator, robots = init_generation(config, num_robots, keep, robots if gen>0 else None, fitness if gen>0 else None)
        fitness_history = simulator.train()  # shape: (n_robots, n_learning_steps)

        # Cooperative fitness and fitness differences
        # fitness = np.array([fitness_history[:, -1].mean()] * num_robots)
        # fitness = fitness_history[:, -1]
        group_fitness = fitness_history[:, -1].mean()
        fitness = []
        for i in range(num_robots):
            without_i = np.delete(fitness_history[:, -1], i)
            fitness.append(group_fitness - without_i.mean())
        fitness = np.array(fitness)

        old_keep, old_fitness = keep, keep_fitness
        keep, keep_fitness = top_percent_choice(robots, fitness, num_robots, p=10)

        # Update best-ever group
        if group_fitness > best_group_fitness:
            best_group_fitness = group_fitness
            best_group_ever = copy.deepcopy(robots)
            for idx, r in enumerate(best_group_ever):
                r["control_params"] = simulator.get_control_params([idx])[0]

        max_gen_fitness = fitness_history[:, -1].max()
        print(f"Gen {gen+1}/{num_generations} | Gen Group Fitness: {group_fitness:.4f} | Max Gen Individual Fitness: {max_gen_fitness:.4f} | Best Group Fitness: {best_group_fitness:.4f}")

        if len(keep) == 0:
            keep, keep_fitness = old_keep, old_fitness
            print("New generation unfit, keeping parents")

    # Save best-ever group
    if best_group_ever is not None:
        np.save("best_group.npy", best_group_ever)
        print(f"Saved best cooperative group with fitness {best_group_fitness:.4f}")