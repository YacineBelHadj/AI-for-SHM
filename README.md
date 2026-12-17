# AI-for-SHM

[Open the interactive bridge monitoring lab in Molab](https://molab.marimo.io/github/YacineBelHadj/AI-for-SHM/blob/molab-bridge-lab/notebooks/bridge_monitoring_molab.py/wasm)

## Run the bridge-monitoring notebook

From the project directory, set up the locked environment and register its Jupyter kernel. The dev container runs this command automatically.

```sh
uv run --locked --python 3.13 python -m ipykernel install --user --name ai-for-shm --display-name "AI for SHM (.venv)"
```

Open [the bridge-monitoring notebook](notebooks/bridge_monitoring_ae.ipynb) and select **AI for SHM (.venv)** in the kernel picker. If the notebook was already open under a different kernel, switch to this one and run the cells from the top.
