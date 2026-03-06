import numpy as np
import copy
from swarm_simulator import MultiAgentSimulator
from utils import load_config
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
    weights = fitness - fitness.min() + 1e-8
    probs = weights / weights.sum()
    selected_idx = np.random.choice(len(robots), size=n_mutations, replace=True, p=probs)
    return [mutate(robots[i]) for i in selected_idx]

def init_generation(config, num_robots, keep, keep_fitness):
    """Initialize a new generation of robots."""
    if len(keep) == 0:
        robots = load_robots(num_robots)
    else:
        offspring = mutate_robots(keep, keep_fitness, n_mutations=num_robots - len(keep))
        robots = keep + offspring

    # Place robots near each other
    offsets = np.array([[i*0.5, 0] for i in range(num_robots)])
    for idx, robot in enumerate(robots):
        robot["masses"] += offsets[idx]

    # Update simulator max sizes
    config["simulator"]["n_masses"] = max([r["n_masses"] for r in robots])
    config["simulator"]["n_springs"] = max([r["n_springs"] for r in robots])

    # Extract masses and springs
    masses = [r["masses"] for r in robots]
    springs = [r["springs"] for r in robots]

    simulator = MultiAgentSimulator(sim_config=config["simulator"], taichi_config=config["taichi"],
                          seed=config["seed"], needs_grad=True)
    simulator.initialize(masses, springs)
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
        simulator, robots = init_generation(config, num_robots, keep, keep_fitness)
        fitness_history = simulator.train()  # shape: (n_robots, n_learning_steps)

        # Cooperative fitness = mean over all robots at final step
        fitness = np.array([fitness_history[:, -1].mean()] * num_robots)

        old_keep, old_fitness = keep, keep_fitness
        keep, keep_fitness = top_percent_choice(robots, fitness, num_robots, p=30)

        # Update best-ever group
        group_fitness = fitness.mean()
        if group_fitness > best_group_fitness:
            best_group_fitness = group_fitness
            best_group_ever = copy.deepcopy(robots)
            for idx, r in enumerate(best_group_ever):
                r["control_params"] = simulator.get_control_params([idx])[0]

        max_gen_fitness = fitness[0]
        print(f"Gen {gen+1}/{num_generations} | Max Gen Fitness: {max_gen_fitness:.4f} | Best Group Fitness: {best_group_fitness:.4f} | Num keep: {len(keep)}/{num_robots}")

        if len(keep) == 0:
            keep, keep_fitness = old_keep, old_fitness
            print("New generation unfit, keeping parents")

    # Save best-ever group
    if best_group_ever is not None:
        np.save("best_group.npy", best_group_ever)
        print(f"Saved best cooperative group with fitness {best_group_fitness:.4f}")