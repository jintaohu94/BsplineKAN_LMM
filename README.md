# BsplineKAN_LMM

Identify dynamical systems from sampled trajectories using linear multistep methods (LMMs) and B-spline Kolmogorov–Arnold networks (KANs). Fully connected networks provide a baseline.

## Quick start

Use Python 3.11 and run these commands from the project directory.

```bash
python -m pip install -r docs/requirements.txt
python -m jupyterlab
```

Open [Cubic2D.ipynb](Cubic2D.ipynb) and run the cells in order to compare the learned and reference trajectories. Set `USE_GPU = False` to run on the CPU.

## Notebooks

| Notebook | System |
| --- | --- |
| [odes.ipynb](odes.ipynb) | Linear system trained on [0, 1] and evaluated on [0, 10] |
| [Cubic2D.ipynb](Cubic2D.ipynb) | Damped oscillator with cubic dynamics |
| [Cubic2D_nosie.ipynb](Cubic2D_nosie.ipynb) | Noisy observations and four smoothing methods |
| [Glycolytic.ipynb](Glycolytic.ipynb) | Seven-variable glycolytic oscillator |
| [Opinion.ipynb](Opinion.ipynb) | Opinion dynamics of 50 agents |
| [Lorenz.ipynb](Lorenz.ipynb) | Lorenz system |

## Code

- [lmm.py](lmm.py) implements Adams–Bashforth, Adams–Moulton, and BDF schemes.
- [kan.py](kan.py) and [DNN.py](DNN.py) define the networks.
- [experiment.py](experiment.py) handles training and prediction. [filters.py](filters.py) and [plotting.py](plotting.py) provide smoothing and visualization.

[Citation](docs/CITATION.cff) · [B-spline KAN notice](docs/NOTICE-BKAN.txt) · [MLNN notice](docs/NOTICE-MLNN.txt)
