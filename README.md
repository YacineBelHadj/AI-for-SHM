# AI-for-SHM

[Open the interactive bridge monitoring lab in Molab](https://molab.marimo.io/github/YacineBelHadj/AI-for-SHM/blob/molab-bridge-lab/notebooks/bridge_monitoring_molab.py/wasm)

## Run the bridge-monitoring notebook

### Google Colab

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/YacineBelHadj/AI-for-SHM/blob/de982bc99f5bc48c7926a0dc0f90c9468d6137fe/notebooks/bridge_monitoring_colab.ipynb)

If Codespaces is unavailable, open the lab in Colab and choose **Runtime → Run all** with the standard CPU runtime. The notebook installs its dependencies and simulates the bridge data. Leave **practice** unchecked for the full 4,500 recordings or check it for a shorter 450-recording trial.

Use **File → Save a copy in Drive** to keep your edits.

### GitHub Codespaces or local Jupyter

From the project directory, set up the locked environment and register its Jupyter kernel. The dev container runs this command automatically.

```sh
uv run --locked --python 3.13 python -m ipykernel install --user --name ai-for-shm --display-name "AI for SHM (.venv)"
```

Open [the bridge-monitoring notebook](notebooks/bridge_monitoring_ae.ipynb) and select **AI for SHM (.venv)** in the kernel picker. If the notebook was already open under a different kernel, switch to this one and run the cells from the top.
