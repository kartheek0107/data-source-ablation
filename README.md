# Data Source Ablation

An experiment to evaluate whether adding a new data source actually improves model performance, using weather data for bike-sharing demand forecasting.

The idea is simple: a model performing better after adding more features doesn't necessarily mean those features are useful. The improvement could come from a weak baseline, data leakage, or random variation.

This project looks at how to measure that improvement more reliably.

## Approach

I used the [UCI Bike Sharing Dataset](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) to predict hourly bike rental demand 24 hours ahead.

The experiments compare:

- **Baseline:** Calendar features without weather data.
- **Persistence:** Weather observations available at prediction time.
- **Oracle:** Actual weather at the target hour (an upper bound).
- **Placebo:** Shuffled weather and synthetic noise to check for spurious improvements.

Evaluation uses expanding-window time-series splits, a 24-hour purge gap, block bootstrap confidence intervals, and statistical tests that account for temporal dependence.

I also tested deliberately leaky setups to see how much they distort the results.

## Results

| Setup | RMSE | Improvement |
|---|---:|---:|
| Baseline | 91.19 | — |
| Persistence weather | 90.90 | +0.32% |
| Oracle weather | 62.16 | +31.84% |
| Shuffled weather | 92.45 | -1.38% |
| Random noise | 94.32 | -3.43% |

The main finding is that **weather is useful, but only if sufficiently accurate forecasts are available at prediction time.**

Using the latest observed weather barely improved performance, while having perfect knowledge of future weather reduced RMSE by nearly 32%.

A few other observations:

- A weaker baseline made weather appear more useful than it actually was.
- Random train/test splits produced overly optimistic error estimates.
- Some standard significance tests had inflated false-positive rates in simulation.
- Model choice affected the measured value of the additional features.

The full analysis, including confidence intervals, simulations, and limitations, is in the [paper](paper/main.pdf).

## Running the experiments

Requires Python 3 and a LaTeX installation to build the paper.

```bash
git clone https://github.com/kartheek0107/data-source-ablation.git
cd data-source-ablation

bash run_all.sh
```

This sets up the environment, downloads and verifies the dataset, runs the experiments and simulations, generates the figures, and builds the paper.

The complete run takes roughly 20 minutes.

To run individual experiments:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

.venv/bin/python code/01_pilot_and_preregistration.py
.venv/bin/python code/02_main_experiment.py
.venv/bin/python code/03_simulation.py
.venv/bin/python code/04_figures.py
```

The scripts are intended to run in order, after downloading the dataset.

## Repository structure

```text
code/
  common.py
  01_pilot_and_preregistration.py
  02_main_experiment.py
  03_simulation.py
  04_figures.py
  archive/

results/
paper/
  main.tex
  references.bib
  main.pdf

figures_src/
  fig1_3d/   # Fig. 1 scene (Blender) and vector overlay
  fig2_2d/   # Fig. 2 generator (Python -> Inkscape)

run_all.sh
requirements.txt
```

The `results/` directory contains the experiment outputs, statistical comparisons, and simulation results.

An earlier version of the experimental protocol is also retained in `code/archive/` for transparency.

## Notes

The experiments use historical data from a single bike-sharing system, so the numerical results shouldn't be assumed to generalize to other cities or forecasting tasks.

The goal here is primarily to evaluate **how we test the value of additional data**, rather than to build the best possible bike-demand predictor.

For the complete methodology, references, and discussion, see [`paper/main.pdf`](paper/main.pdf).

## Author

Kartheek Budime
