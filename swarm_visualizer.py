import numpy as np
import threading, time, json
from flask import Flask, render_template, Response
from swarm_simulator import MultiAgentSimulator
from utils import load_config
from argparse import ArgumentParser

app = Flask(
    __name__, 
    template_folder="visualizer/templates",
    static_folder="visualizer/static",
)

TARGET_FPS = 60.0
state_lock = threading.Lock()
app_state = {"step_index": 0, "actual_fps": 0.0}

@app.route("/")
def index():
    return render_template("piggyback_index.html")

def step_once():
    t = app_state["step_index"]
    global max_steps, max_masses, max_springs

    if t >= max_steps:
        simulator.reinitialize_robots()
        app_state["step_index"] = 0
        t = 0

    # Step the full multi-agent simulation
    simulator.compute_com(t)
    simulator.nn1_robot_inputs(t)
    simulator.nn1_cpg_inputs(t)
    simulator.nn1_inter_robot(t)
    simulator.nn1_bias(t)
    simulator.nn2_compute(t)
    simulator.nn2_bias(t)
    simulator.apply_spring_force(t)
    # max_masses = simulator.max_n_masses[None]
    # simulator.apply_inter_robot_repulsion(t, max_masses)
    simulator.apply_inter_mass_repulsion(t)
    simulator.advance(t + 1)

    positions = simulator.x.to_numpy()[:, t+1, :max_masses]     # shape: (n_robots, n_masses, 2)
    activations = simulator.act.to_numpy()[:, t, :max_springs]  # shape: (n_robots, n_springs)
    centers_of_mass = positions.mean(axis=1)                    # shape: (n_robots, 2)

    # print("positions shape:", positions.shape)
    # print("sample pos:", positions[0, :5])

    app_state["step_index"] = t + 1
    return positions, activations, centers_of_mass

@app.route("/stream")
def stream():
    def event_stream():
        topology = {
            "type": "topology",
            "springs": [r["springs"].tolist() for r in robots],
            "n_masses": [r["n_masses"] for r in robots],
            "n_springs": [r["n_springs"] for r in robots],
        }
        yield f"data: {json.dumps(topology)}\n\n"

        fps_samples = []
        last_fps_update = time.perf_counter()

        while True:
            frame_start = time.perf_counter()
            target_interval = 1.0 / TARGET_FPS

            positions, activations, centers_of_mass = step_once()
            payload = {
                "type": "step",
                "positions": positions.tolist(),
                "activations": activations.tolist(),
                "centers_of_mass": centers_of_mass.tolist(),
                "step": app_state["step_index"],
                "fps": app_state["actual_fps"],
            }
            yield f"data: {json.dumps(payload)}\n\n"

            frame_end = time.perf_counter()
            work_time = frame_end - frame_start
            sleep_time = target_interval - work_time
            if sleep_time > 0.001:
                time.sleep(sleep_time)

            total_frame_time = time.perf_counter() - frame_start
            if total_frame_time > 0:
                fps_samples.append(1.0 / total_frame_time)

            current_time = time.perf_counter()
            if current_time - last_fps_update >= 0.5:
                if fps_samples:
                    with state_lock:
                        app_state["actual_fps"] = sum(fps_samples) / len(fps_samples)
                    fps_samples = []
                    last_fps_update = current_time

    response = Response(event_stream(), mimetype="text/event-stream")
    response.headers['Cache-Control'] = 'no-cache'
    response.headers['X-Accel-Buffering'] = 'no'
    return response

if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--input", type=str, default="best_group.npy", help="Path to saved multi-agent group .npy file")
    parser.add_argument("--config", type=str, default="config_swarm.yaml", help="Path to config file")
    parser.add_argument("--port", type=int, default=5000)
    parser.add_argument("--debug", action="store_true")
    args = parser.parse_args()

    # Load group
    saved = np.load(args.input, allow_pickle=True).item()
    robots = saved["best_group_ever"]
    # max_masses = saved["max_n_masses"]
    # max_springs = saved["max_n_springs"]
    max_masses = max(r["masses"].shape[0] for r in robots)
    max_springs = max(r["springs"].shape[0] for r in robots)

    n_robots = len(robots)

    # Load config
    config = load_config(args.config)
    config["simulator"]["n_masses"] = max_masses
    config["simulator"]["n_springs"] = max_springs
    config["simulator"]["n_sims"] = n_robots

    # Initialize simulator
    simulator = MultiAgentSimulator(
        sim_config=config["simulator"],
        taichi_config=config["taichi"],
        seed=config["seed"],
        needs_grad=False
    )
    print("saved max_n_masses:", saved["max_n_masses"])
    print("config n_masses:", config["simulator"]["n_masses"])
    print("actual max masses in robots:", max(r["masses"].shape[0] for r in robots))
    print("weights1 shape:", robots[0]["control_params"]["weights1"].shape)
    print("n_robots:", n_robots)
    print("nn_cpg_count:", config["simulator"]["nn_cpg_count"])

    simulator.initialize([r["masses"] for r in robots], [r["springs"] for r in robots], spacing=config['simulator']['spacing'])
    simulator.set_control_params(list(range(n_robots)), [r["control_params"] for r in robots])

    max_steps = simulator.steps[None]

    print(f"Visualizer running at http://localhost:{args.port}")
    print("Press Ctrl+C to stop\n")
    app.run(host="0.0.0.0", port=args.port, debug=args.debug, threaded=False, use_reloader=False)