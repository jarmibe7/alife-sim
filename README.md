## Overview
#### Author: Jared Berry

This project was associated with ME 302: Artificial Life at Northwestern University. The project video can be found by clicking on the thumbnail below.

[![Swarm video](images/swarm.png)](https://drive.google.com/file/d/1ekchhTFAfIM15Zd9AY5xvGRJXxwEOo3n/view?usp=sharing)

This repository is a fork of the repository [alife-sim](https://github.com/lstrgar/alife-sim) by Luke Strgar. It extends that simulator's single robot simulation into a multi-agent simulation. This can be used to study the effects of cooperation, communicaiton, and competition on evolutionary algorithms.

To run swarm piggy-back training and visualizers respectively, use the following commands:
```
python run_piggyback.py --generations <num_generations>
python swarm_visualizer.py
```

To run the original single-agent training and visualizer, use the following commands:
```
python run.py
python visualizer.py
```

## Installation

1. Clone this repo and create a Python virtual environment: `python3 -m venv .venv`
2. Install packages: `pip install taichi tqdm scipy pyaml flask ipykernel matplotlib`

## Main Changes

1. A `MultiAgentSimulator` class that can simulate multiple robots in the same environment.
2. A visualizer and html template for visualizing multiple robots.
3. A specific example using the swarm simulator that trains a larger robot to carry smaller ones.