# mdn-motor-decoding

Probabilistic decoding of future motor intent from cortical population activity with Mixture Density Networks (MDNs).

## Setup with Miniconda or Anaconda

The recommended setup uses the Conda environment described in [environment.yml](environment.yml). From the repository directory (`mdn-motor-decoding`), open Anaconda Prompt or a new VS Code PowerShell terminal and run:

```text
conda env create -f environment.yml
conda activate mdn-motor-decoding
python -m ipykernel install --user --name mdn-motor-decoding --display-name "Python (MDN Motor Decoding)"
```

If the environment already exists and the YAML file has changed, update it with:

```text
conda env update -f environment.yml --prune
```

In VS Code, open `mdn_future_motor_intent.ipynb`, select the `Python (MDN Motor Decoding)` kernel, and run the notebook cells from top to bottom.

To leave the Conda environment:

```text
conda deactivate
```

To remove the environment completely:

```text
conda env remove --name mdn-motor-decoding
```

## Repeat the experiment

The repository includes the Jenkins NWB recording needed by the notebook, so no
dataset download is required. Run the experiment from the repository root:

1. Create and activate the Conda environment using the setup commands above.
2. Open `mdn_future_motor_intent.ipynb`.
3. Select the `Python (MDN Motor Decoding)` kernel.
4. Run the notebook from top to bottom.

In the main data-preparation cell, adjust these values to change the
experiment configuration:

```python
bin_size_ms = 20
window_size_ms = 400
horizon_size_ms = 0
```

- `bin_size_ms` controls the neural and velocity sampling interval.
- `window_size_ms` controls how much recent neural activity is used for each
  prediction.
- `horizon_size_ms` controls how far ahead the velocity is predicted.
  `0` predicts current velocity.

The window size and horizon must be divisible by the bin size. Change the MDN
configuration in the model-training cell if needed:

```python
MDNDecoder(train_X.shape[1], n_components=1)
```

The notebook sets NumPy and PyTorch seeds to `7`. Both decoders train for
10 epochs in the default notebook configuration. Because the MDN reports
Monte Carlo prediction intervals, slight differences may remain across repeated
runs.

Running the notebook creates or updates:

- `predictions/actual_<configuration>.csv`
- `predictions/baseline_<configuration>.csv`
- `predictions/mdn_weighted_mean_<configuration>.csv`
- `results/bin<bin>ms_window<window>ms_horizon<horizon>ms_<timestamp>.json`

To repeat a horizon sweep, rerun the notebook once for each desired
`horizon_size_ms` (for example, `0`, `100`, `200`, `300`, `400`, `500`, and
`600`) while keeping `bin_size_ms` and `window_size_ms` unchanged.

### Experimental protocol

Two bin sizes and five window sizes were evaluated. Based on the resulting
metrics, `bin_size_ms = 20` and `window_size_ms = 400` were selected and held
fixed across the horizon-size experiments. The uncertainty comparison used
`n_components = 1` for the single-Gaussian model and `n_components = 5` for the
MDN. The mixture-component count was not varied across horizons within that
comparison.

Training epochs were selected using evaluation metrics from the same forecast
across all models, rather than tuning the epoch count independently for every
horizon or model. Ten epochs were selected and held fixed for the reported
baseline and MDN experiments.

## Uncertainty comparison plots

Run `python plot_uncertainty_comparison.py` to compare single-Gaussian and MDN
90% interval coverage and mean interval width across prediction horizons. The
script saves separate coverage and width plots under the repository-root
`plots/` folder, with vx and vy shown in separate panels.

## Notebooks

The main implementation is in `mdn_future_motor_intent.ipynb`.

It includes:

- Sliding-window PMd/M1 spike feature construction
- Future velocity prediction at configurable horizons
- Deterministic baseline decoder (MSE)
- Mixture Density Network decoder (mixture weights, means, and covariances)
- Deterministic metrics: RMSE, MAE, R²
- Probabilistic metrics: NLL, calibration, prediction interval coverage

### MuJoCo hand demo

`mujoco_demo.ipynb` plays actual / MDN / baseline hand velocities from `predictions/` on the Python MuJoCo viewer.

The demo requires `numpy`, `mujoco`, `ipykernel` in the virtual environment being used to run it.

To Run: open `mujoco_demo.ipynb`, select a virtual environment with MuJoCo then run the setup cell, then the "Open the demo" cell." Follow on-screen button commands 1/2/3 etc. to change which sample and type of prediction Actual/MDN/Baseline is playing.
