# BsplineKAN_LMM

Learn dynamical systems from trajectories using B-spline Kolmogorov–Arnold networks (KANs) and linear multistep methods (LMMs).

## Quick start

From the project directory, use Python 3.11 to run

```bash
python -m pip install -r docs/requirements.txt
python -m jupyterlab
```

Start with [Cubic2D.ipynb](Cubic2D.ipynb) and run the cells in order. For CPU only, set `USE_GPU = False`.

## Notebooks

| Notebook | Example |
| --- | --- |
| [odes.ipynb](odes.ipynb) | Linear system |
| [Cubic2D.ipynb](Cubic2D.ipynb) | Damped oscillator |
| [Cubic2D_nosie.ipynb](Cubic2D_nosie.ipynb) | Noisy oscillator |
| [Glycolytic.ipynb](Glycolytic.ipynb) | Glycolytic oscillator |
| [Opinion.ipynb](Opinion.ipynb) | Opinion dynamics |
| [Lorenz.ipynb](Lorenz.ipynb) | Lorenz system |

## Code

[Multistep methods](lmm.py) · [KAN](kan.py) · [DNN](DNN.py) · [Training and prediction](experiment.py) · [Filters](filters.py) · [Plots](plotting.py)

[Citation](docs/CITATION.cff) · [B-spline KAN notice](docs/NOTICE-BKAN.txt) · [MLNN notice](docs/NOTICE-MLNN.txt)
