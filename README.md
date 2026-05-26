# Orbit Synchronizer

Reconstructs finite group actions from noisy, unlabeled orbit data using semidefinite programming and spectral methods. This repository contains our implementaton of the algorithm (`src/`) and the experiments (`experiments/`) which appear in the accompanying paper.

## Replication

The experiments are published as Jupyter notebooks. To run the notebooks,
you'll need to install the correct Python dependencies.
These dependencies are managed with uv, whose installation instructions
can be found [here](https://docs.astral.sh/uv/getting-started/installation/#installation-methods).

With uv installed, run the following commands from this directory:

```bash
uv sync                              # installs Python 3.12 + dependencies into .venv/
uv run pytest test/                  # run the tests to verify the installation
```

A virtual environment with all the necessary dependencies now exists in `.venv/`.
You can, for instance, run

```bash
source /.venv/bin/activate
jupyter-lab
```

to activate the environment and browse the experiment jupyter notebooks.
Or use your favorite IDE and tell it to use the Python installation in `.venv`.

## File Structure

- `src/orbit_synchronizer.py`: `OrbitSynchronizer`: the orbit synchronizer implementation.
- `src/utils.py`: helper functions for group-theoretic computations, as well as "signal matrix" and "noise matrix" calculations.
- `test/`: pytest suite for `src/`.
- `experiments/`: all the code necessary to replicate the three experiments in the paper.
  - `origami/`: the experiment in which we learn the symmetry groups of origami objects.
  - `noise/`: the experiment in which we use synthetic data to investigate various noise thresholds.
  - `music/`: the experiment in which we recover the $C_{12}$ symmetries of the space of common chords.
