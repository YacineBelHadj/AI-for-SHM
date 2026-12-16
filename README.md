# AI for structural health monitoring

Can two accelerometers tell what excited a bridge and when to inspect it? In this hands-on workshop, a simulated 12 m steel beam carries a cyclist or runner, or vibrates under wind on an empty deck. Temperature varies across 2,500 recordings. A 2 m section loses 30% of its bending stiffness at recording 2,001.

[Open the workshop notebook](notebooks/bridge_monitoring_ae.ipynb) · [Launch in GitHub Codespaces](https://codespaces.new/YacineBelHadj/AI-for-SHM) · [Related interactive marimo workshop](https://molab.marimo.io/notebooks/nb_SWRv4jqLdV2868SBwkYD4D/preview)

## Run the workshop

**Codespaces or VS Code Dev Containers.** Open this repository in a Codespace, or run **Dev Containers: Reopen in Container** in VS Code. Let the setup command finish. Open `notebooks/bridge_monitoring_ae.ipynb`, select the Python kernel in the repository’s `.venv`, and choose **Run All**. For the load-identification exercise, pause at the three anonymous traces and write down a prediction before revealing the labels.

**Local Python.** From the repository root, use [uv](https://docs.astral.sh/uv/) to create the same Python 3.13 environment. Then open the notebook in VS Code using that environment.

```bash
uv sync --locked --python 3.13
```

This command executes the entire notebook and saves a copy alongside it.

```bash
uv run --locked jupyter nbconvert --to notebook --execute \
  --ExecutePreprocessor.timeout=900 --output bridge_monitoring_ae.executed.ipynb \
  notebooks/bridge_monitoring_ae.ipynb
```

The first run computes the simulation on CPU and saves `bridge-temperature-trials.zarr` in the kernel’s working directory (normally `notebooks/`). Later runs reuse it. Choose a new output name and cache key in the dataset cell if you change the physics or schedule. The notebook requires no external dataset or pretrained model.

## What to turn in

Write a short inspection memo backed by the notebook’s held-out results.

- **Identify the load.** Compare the two acceleration traces, predict the excitation, and read the confusion table for the final 900 recordings.
- **Evaluate the alarm.** Compare a mean spectrum, modal PCA and two autoencoders. Count flagged healthy recordings, distinct false-alarm episodes and the delay to a new alarm after the simulated change.
- **Make the inspection decision.** Use the timeline to explain whether you would investigate. Name an independent measurement that could help confirm or locate the change.

The two sensor-only spectral methods receive acceleration-derived inputs. The context-assisted autoencoder also receives survey temperature and known load type. The modal PCA reference uses two simulator frequencies with 1.5% added measurement noise. The notebook identifies those inputs alongside the results so readers can judge what they could measure on a real bridge.

<details>
<summary>Reference results from the seeded simulation</summary>

The load model identified all 300 cyclist, 300 runner and 300 wind recordings in the held-out period. The sensor-only autoencoder’s smoothed alarm flagged 30 of 400 healthy recordings across six episodes and 120 of 500 damaged recordings. Its first new post-change episode began at recording 2,013, six hours after onset.

The context-assisted smoothed alarm flagged 37 healthy recordings across seven episodes. It remained above the limit for all 500 damaged recordings, continuing an episode that began before the change. The smoothed modal PCA reference first alarmed at recording 2,001, with zero held-out healthy flags. It had access to the simulator’s modal frequencies with added noise.

</details>
