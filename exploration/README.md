# Bridge-1D

[Open Bridge-1D in Molab](https://molab.marimo.io/github/YacineBelHadj/AI-for-SHM/blob/bridge-1d/exploration/bridge_1d.py/wasm)

**Can you tell a cyclist, a runner and wind apart from four seconds of acceleration?**

This marimo notebook adapts the two experiments in [Vincent’s MNIST-1D notebook](https://molab.marimo.io/notebooks/nb_Xx5QTDJevPJW5TsUo6Kbkn) to the simulated footbridge from [AI for SHM](https://github.com/YacineBelHadj/AI-for-SHM/blob/e5a37e56b31c8d68a394ed8041d29044d7ebdbc9/notebooks/bridge_monitoring_ae.ipynb).

## Run the notebook

Use the link above to run the notebook in your browser. The notebook loads the data from this branch. If you see a file prompt, select the companion [bridge_1d.npz](bridge_1d.npz) data file.

Keep `bridge_1d.npz` beside `bridge_1d.py`. From this folder, run the following command with [uv](https://docs.astral.sh/uv/).

```sh
uv run --with marimo marimo edit --sandbox bridge_1d.py
```

The notebook declares its own dependencies. The packaged data lets you skip the original simulation and autoencoder training.

1. Set **Maximum delay** to zero, then four seconds. The shaded region is the clip seen by the classifier.
2. Compare signed means and RMS with the same delay. Change the sensor and inspect which classes get mixed up.
3. Select **Run width sweep**. Try 0% and 20% label noise. Does test error rise near the first width with zero training errors and fall again? Increase the seed count and step budget to check whether the pattern persists.

## What the models see

Each of the 4,500 simulated recordings lasts eight seconds. Each sensor produces 1,024 samples at 128 Hz. The archive stores the signed mean and RMS over each of 32 consecutive blocks, along with load labels, stiffness loss and the first 12 full recordings for display.

With a four-second maximum delay, a seeded draw chooses a start from 0 to 4 seconds in quarter-second steps independently for each recording. Both sensors use the same start. The clip contains 16 blocks per sensor, divided by the RMS of that clip across the selected sensors. Each model estimates its feature scaling on its own training rows.

| Recording IDs | Purpose |
| --- | --- |
| 1–3,000 | Train the three logistic regression models |
| 3,001–4,000 | Evaluate on healthy recordings with clean labels |
| 4,001–4,500 | Evaluate the unchanged classifiers after a single local stiffness loss |

The width sweep uses 60 training records per load and a separate logistic regression baseline trained on that subset. For each seed the same corrupted labels are used at every width, including the baseline. The network has one ReLU hidden layer with 1 to 128 units and three output classes. Training uses full-batch Adam with a fixed step budget. The first exact fit is the smallest tested width at which every seed fits all training labels. A clear double-descent curve is not guaranteed.

## Rebuild the data

Run the dataset cell in the original Jupyter notebook with its default 4,500 recordings. Use the resulting Zarr directory as the input to the exporter. From this folder, adjust the cache location if your Jupyter working directory differs.

```sh
uv run --with numpy --with zarr python prepare_bridge_1d.py ../notebooks/bridge-trials-v2-128Hz-3modes-4500-damage-4001.zarr
```

When changing the original simulation, use a fresh cache name. Only the local archive is replaced by this command.
