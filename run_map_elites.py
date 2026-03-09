import numpy as np
import copy
from swarm_simulator import MultiAgentSimulator
from utils import load_config
from argparse import ArgumentParser
from robot import load_robots, mutate

# -----------------------------
# MAP-Elites descriptor function
# -----------------------------

def get_descriptor(robot, fitness, mass_bins=10, dist_bins=20):

    # behavior descriptors
    n_masses = robot["n_masses"]
    dist = fitness

    i = min(n_masses // 3, mass_bins - 1)
    j = min(int(dist / 0.5), dist_bins - 1)

    return i, j


# -----------------------------
# Simulator initialization
# -----------------------------

def run_simulation(config, robots):

    num_robots = len(robots)

    offsets = np.random.uniform(-1, 1, (num_robots, 2))
    for i, r in enumerate(robots):
        r["masses"] += offsets[i]

    config["simulator"]["n_masses"] = max(r["n_masses"] for r in robots)
    config["simulator"]["n_springs"] = max(r["n_springs"] for r in robots)

    masses = [r["masses"] for r in robots]
    springs = [r["springs"] for r in robots]

    simulator = MultiAgentSimulator(
        sim_config=config["simulator"],
        taichi_config=config["taichi"],
        seed=config["seed"],
        needs_grad=True
    )

    simulator.initialize(masses, springs)

    fitness_history = simulator.train()

    return simulator, fitness_history[:, -1]


# -----------------------------
# MAP-Elites archive
# -----------------------------

class MAPElites:

    def __init__(self, mass_bins=10, dist_bins=20):

        self.mass_bins = mass_bins
        self.dist_bins = dist_bins

        self.archive = [[None for _ in range(dist_bins)]
                        for _ in range(mass_bins)]

        self.fitness = np.full((mass_bins, dist_bins), -np.inf)

    def insert(self, robot, fitness):

        i, j = get_descriptor(robot, fitness, self.mass_bins, self.dist_bins)

        if fitness > self.fitness[i, j]:

            self.archive[i][j] = copy.deepcopy(robot)
            self.fitness[i, j] = fitness

            return True

        return False

    def random_elite(self):

        elites = [r for row in self.archive for r in row if r is not None]

        if len(elites) == 0:
            return None

        return copy.deepcopy(np.random.choice(elites))


# -----------------------------
# Main
# -----------------------------

if __name__ == "__main__":

    parser = ArgumentParser()
    parser.add_argument("--config", type=str, default="config_swarm.yaml")
    parser.add_argument("--iterations", type=int, default=2000)

    args = parser.parse_args()

    config = load_config(args.config)
    np.random.seed(config["seed"])

    num_robots = config["simulator"]["n_sims"]

    archive = MAPElites()

    best_group = None
    best_group_fitness = -np.inf

    for step in range(args.iterations):

        # ---------------------
        # Parent selection
        # ---------------------

        parent = archive.random_elite()

        if parent is None:
            robots = load_robots(num_robots)
        else:
            robots = [mutate(parent) for _ in range(num_robots)]

        # ---------------------
        # Simulate swarm
        # ---------------------

        simulator, fitness = run_simulation(config, robots)

        group_fitness = fitness.mean()

        # ---------------------
        # Difference rewards
        # ---------------------

        robot_fitness = []

        for i in range(num_robots):
            without_i = np.delete(fitness, i)
            robot_fitness.append(group_fitness - without_i.mean())

        robot_fitness = np.array(robot_fitness)

        # ---------------------
        # Insert into archive
        # ---------------------

        inserted = False

        for r, f in zip(robots, robot_fitness):

            if archive.insert(r, f):
                inserted = True

        # ---------------------
        # Track best swarm
        # ---------------------

        if group_fitness > best_group_fitness:

            best_group_fitness = group_fitness
            best_group = copy.deepcopy(robots)

            for idx, r in enumerate(best_group):
                r["control_params"] = simulator.get_control_params([idx])[0]

        # ---------------------
        # Logging
        # ---------------------

        filled = np.sum(archive.fitness > -np.inf)

        print(
            f"Iter {step+1}/{args.iterations} | "
            f"Group Fitness {group_fitness:.3f} | "
            f"Archive Cells {filled}"
        )

    if best_group is not None:

        np.save("best_group.npy", best_group)

        print("Saved best swarm:", best_group_fitness)