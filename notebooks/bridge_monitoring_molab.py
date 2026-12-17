# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#     "marimo>=0.26.1,<0.27", "dynaresp[optuna]==0.6.0", "matplotlib>=3.8",
#     "numpy>=1.26", "pandas>=2.2", "scipy>=1.12", "scikit-learn>=1.5",
#     "torch>=2.4", "umap-learn>=0.5.7", "plotly>=5.20",
# ]
# [tool.uv.sources]
# torch = [{ index = "pytorch-cpu", marker = "sys_platform == 'linux'" }]
# [[tool.uv.index]]
# name = "pytorch-cpu"
# url = "https://download.pytorch.org/whl/cpu"
# explicit = true
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Bridge vibration lab")

with app.setup:
    import marimo as mo
    import dynaresp as dr
    import numpy as np
    import pandas as pd
    from matplotlib.colors import Normalize
    from matplotlib.figure import Figure
    from scipy.signal import resample_poly, welch
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler


@app.cell(hide_code=True)
def _():
    mo.md("""
    # Bridge vibration lab

    Where would you put two accelerometers on a 12 m footbridge? Start by moving a sensor.
    Then investigate unexpected spectral peaks, recognize three loads, and decide when to raise a damage alarm.
    The monitoring and training sections have their own **Run** buttons.
    """)
    return


@app.function
def make_beam(temperature=15.0, stiffness_loss=0.0, damping=0.0):
    return dr.Beam(
        length=12.0, section=("rectangular", 0.28, 0.22),
        young_modulus=210e9 * (1 - 0.01 * (temperature - 15)), density=7850,
        damping_ratio=damping, n_elements=12, n_modes=8,
        stiffness_reductions={4: stiffness_loss, 5: stiffness_loss},
    )


@app.function
def time_grid(rate):
    return np.arange(8 * rate) / rate


@app.function
def run_case(beam, load, positions, rate):
    spec = dr.SimulationSpec(
        system=beam, load=load,
        sensors=tuple(dr.sensors.Accelerometer(position=x) for x in positions),
        time=time_grid(rate), positions=np.arange(13),
    )
    return dr.run_simulation(spec, seed=42)


@app.function
def fft_amplitude(signal, rate):
    n = signal.shape[-1]
    window = np.hanning(n)
    centered = signal - signal.mean(axis=-1, keepdims=True)
    amplitude = np.abs(np.fft.rfft(centered * window, axis=-1)) / window.sum()
    amplitude[..., 1:(n + 1) // 2] *= 2
    return np.fft.rfftfreq(n, 1 / rate), amplitude


@app.function
def sensor_recording(values, output_rate=128):
    """Filter the 512 Hz simulation along time, then decimate."""
    return resample_poly(values, up=1, down=512 // output_rate, axis=-1)


@app.function
def response_figure(force, acceleration, positions, rate):
    fig = Figure(figsize=(10, 5.3), layout="constrained")
    axes = fig.subplots(2, 2, sharex="col")
    for row, (traces, unit) in enumerate([(force[None, :], "Force (N)"), (acceleration, "Acceleration (m/s²)")]):
        hz, amps = fft_amplitude(traces, rate)
        for i, trace in enumerate(traces):
            label = f"Sensor {i + 1} · {positions[i]:g} m" if row else "Wind"
            color = f"C{i}" if row else "0.45"
            axes[row, 0].plot(time_grid(rate), trace, color=color, lw=0.7)
            axes[row, 1].plot(hz, amps[i], color=color, lw=0.85, label=label)
        axes[row, 0].set_ylabel(unit)
        axes[row, 1].set_ylabel(unit)
    axes[1, 1].set_yscale("log")
    axes[1, 1].legend()
    axes[0, 0].set_title("Time histories")
    axes[0, 1].set_title("One-sided amplitudes")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 1].set_xlabel("Frequency (Hz)")
    return fig


@app.cell
def _():
    beam = make_beam()
    span_grid = np.linspace(0, 12, 121)
    modes = beam.modal_analysis(span_grid)
    return beam, modes, span_grid


@app.cell(hide_code=True)
def _():
    mode = mo.ui.slider(1, 8, value=3, label="Bending mode", show_value=True)
    sensor_a = mo.ui.slider(0, 12, step=0.25, value=3, label="Sensor 1 (m)", show_value=True, debounce=True)
    sensor_b = mo.ui.slider(0, 12, step=0.25, value=6, label="Sensor 2 (m)", show_value=True, debounce=True)
    mo.vstack([mo.md("## Where can a sensor see a mode?"), mo.hstack([mode, sensor_a, sensor_b])])
    return mode, sensor_a, sensor_b


@app.cell
def _(mode, modes, sensor_a, sensor_b, span_grid):
    sensor_positions = [sensor_a.value, sensor_b.value]
    _i = mode.value - 1
    _shape = modes.mode_shapes[_i] / np.max(np.abs(modes.mode_shapes[_i]))
    _fig = Figure(figsize=(9, 2.8), layout="constrained")
    _ax = _fig.subplots()
    _ax.plot(span_grid, _shape, color="0.35")
    _ax.axhline(0, lw=0.8, color="0.65")
    for _j, _x in enumerate(sensor_positions):
        _y = np.interp(_x, span_grid, _shape)
        _ax.scatter(_x, _y, color=f"C{_j}", label=f"Sensor {_j + 1} · {_y:+.2f}")
    _ax.set(xlabel="Distance from left support (m)", ylabel="Normalized mode shape",
            title=f"Mode {mode.value} · {modes.frequencies_hz[_i]:.2f} Hz", ylim=(-1.2, 1.2))
    _ax.legend()
    mo.vstack([_fig, mo.md("🟦 **Predict.** At which two interior positions would mode 3 vanish? Where would mode 2 vanish?"),
               mo.accordion({"Check your prediction": mo.md("Mode 3 has interior nodes at **4 m and 8 m**. Mode 2 has one at **6 m**. At a node, that mode contributes zero vertical acceleration.")})])
    return (sensor_positions,)


@app.cell(hide_code=True)
def _():
    wind_x = mo.ui.slider(1, 11, step=0.25, value=3, label="Wind position (m)", show_value=True, debounce=True)
    rate_choice = mo.ui.dropdown({"64 Hz": 64, "128 Hz": 128, "256 Hz": 256}, value="128 Hz", label="Recorder rate")
    mo.vstack([mo.md("## A windy bridge\n\nTwo accelerometers record eight seconds of motion. Compare the blue and orange peaks with the natural frequencies above."),
               mo.hstack([wind_x, rate_choice])])
    return rate_choice, wind_x


@app.cell
def _(beam, rate_choice, sensor_positions, wind_x):
    wind_rate = rate_choice.value
    wind_load = dr.loads.WhiteNoise(position=wind_x.value, rms=200)
    _first = run_case(beam, wind_load, sensor_positions, wind_rate)
    response_figure(_first.point_forces[0].values, _first.signal, sensor_positions, wind_rate)
    return wind_load, wind_rate


@app.cell(hide_code=True)
def _():
    reveal_filter = mo.ui.checkbox(label="Explain the peaks and test the recorder")
    mo.vstack([mo.md("🟥 **Which peaks are left over?** At the default settings, inspect 1.5, 38 and 49 Hz. Which could be a bridge mode? Move the wind from 3 m to 4 m and look again."), reveal_filter])
    return (reveal_filter,)


@app.cell
def _(beam, modes, reveal_filter, sensor_positions, wind_load, wind_rate):
    mo.stop(not reveal_filter.value)
    _freq = modes.frequencies_hz
    _folded = abs((_freq + wind_rate / 2) % wind_rate - wind_rate / 2)
    _table = pd.DataFrame({"Mode": np.arange(1, len(_freq) + 1), "Natural (Hz)": _freq,
                           "Appears at (Hz)": _folded}).round(2)
    _rerun = run_case(beam, wind_load, sensor_positions, 512)
    _plot = response_figure(sensor_recording(_rerun.point_forces[0].values, wind_rate),
                            sensor_recording(_rerun.signal, wind_rate), sensor_positions, wind_rate)
    mo.vstack([mo.md(f"### Aliasing\n\nAt **{wind_rate} Hz**, frequencies above **{wind_rate / 2:g} Hz** fold into the recorded band. "
                     "The table gives possible peak locations. The load and sensor positions determine which modes appear. "
                     "Rerun the beam at 512 Hz, then low-pass filter before downsampling. Compare peak locations across the runs."),
               _plot, mo.accordion({"Inspect the eight frequencies": mo.ui.table(_table, selection=None)})])
    return


@app.function
def crossing_load(kind, mass, speed, step_hz, wind_rms, wind_position=3.0):
    if kind == "Cyclist":
        weight = mass * 9.81
        return dr.loads.TwoWheelLoad(front_load=0.4 * weight, rear_load=0.6 * weight,
                                     wheel_spacing=1.05, speed=speed)
    if kind == "Runner":
        return dr.loads.RunnerLoad(mass=mass, speed=speed, step_frequency=step_hz,
                                   contact_duration=0.43 / step_hz)
    return dr.loads.WhiteNoise(position=wind_position, rms=wind_rms)


@app.cell(hide_code=True)
def _():
    mass = mo.ui.slider(65, 97, value=77, label="Moving mass (kg)", show_value=True, debounce=True)
    speed = mo.ui.slider(3, 7, step=0.25, value=4.5, label="Speed (m/s)", show_value=True, debounce=True)
    cadence = mo.ui.slider(2, 4, step=0.25, value=3, label="Runner steps/s", show_value=True, debounce=True)
    ambient = mo.ui.slider(4, 30, value=15, label="Temperature (°C)", show_value=True, debounce=True)
    loss = mo.ui.slider(0, 40, step=5, value=0, label="Stiffness loss at 4–6 m (%)", show_value=True, debounce=True)
    mo.vstack([mo.md("## Compare cyclist, runner and wind\n\nGive both moving loads the same mass and speed. Follow the moving force along the bridge, then compare the signals at 3 m and 6 m."),
               mo.hstack([mass, speed, cadence]), mo.hstack([ambient, loss])])
    return ambient, cadence, loss, mass, speed


@app.cell
def _(ambient, cadence, loss, mass, speed):
    _beam = make_beam(ambient.value, loss.value / 100, damping=0.012)
    _fig = Figure(figsize=(11, 6), layout="constrained")
    _axes = _fig.subplots(3, 3, sharex="row")
    for _col, _kind in enumerate(("Cyclist", "Runner", "Wind")):
        _load = crossing_load(_kind, mass.value, speed.value, cadence.value, 10)
        _sample = run_case(_beam, _load, (3, 6), 512)
        _force = sensor_recording(_sample.load_values)
        _signals = sensor_recording(_sample.signal)
        _peak = np.max(np.abs(_force))
        _mesh = _axes[0, _col].pcolormesh(time_grid(128), np.arange(13), _force, shading="nearest",
                                           cmap="RdBu_r", vmin=-_peak, vmax=_peak)
        _fig.colorbar(_mesh, ax=_axes[0, _col], label="N")
        _axes[0, _col].set_title(_kind)
        _hz, _amps = fft_amplitude(_signals, 128)
        for _j, _x in enumerate((3, 6)):
            _axes[1, _col].plot(time_grid(128), _signals[_j], lw=0.7, label=f"{_x} m")
            _axes[2, _col].semilogy(_hz, _amps[_j], lw=0.7)
        _axes[1, _col].set_xlabel("Time (s)")
        _axes[2, _col].set_xlabel("Frequency (Hz)")
    _axes[1, 0].legend()
    for _ax, _label in zip(_axes[:, 0], ["Force position (m)", "Acceleration (m/s²)", "Amplitude (m/s²)"]):
        _ax.set_ylabel(_label)
    mo.vstack([_fig, mo.md("🟩 **Read the load model.** How long is one foot in contact with the deck at this cadence?"),
               mo.accordion({"Calculate contact time": mo.md(f"The period is **{1/cadence.value:.3f} s**. One foot loads the deck for 43% of that period, or **{0.43/cadence.value:.3f} s**.")})])
    return


@app.function
def generate_campaign(count, damage_percent):
    """Build the chronological campaign independently of the single-event controls."""
    recording = np.arange(1, count + 1)
    step = recording - 1
    baseline = 14 - 8 * np.cos(2 * np.pi * step / 48) + 4 * np.sin(2 * np.pi * step / 864)
    onset = count - count // 9 + 1

    def make_case(trial):
        i = trial.number
        kind = i % 3
        trial.suggest_int("load_type", kind, kind)
        temp = trial.suggest_float("temperature_c", float(baseline[i]), float(baseline[i] + 10))
        loss = damage_percent / 100 if recording[i] >= onset else 0.0
        trial.suggest_float("stiffness_loss", loss, loss)
        mass_range = [(77, 97), (65, 85), (0, 0)][kind]
        speed_range = [(4.5, 6.5), (3.5, 4.5), (0, 0)][kind]
        mass = trial.suggest_float("mass_kg", *mass_range)
        speed = trial.suggest_float("speed_m_s", *speed_range)
        wind_range = (5, 15) if kind == 2 else (0, 0)
        wind = trial.suggest_float("wind_rms_n", *wind_range)
        return make_beam(temp, loss, 0.012), crossing_load(("Cyclist", "Runner", "Wind")[kind], mass, speed, 3, wind)

    dataset = dr.generate_dataset(
        n_samples=count, make_case=make_case,
        sensors=[dr.sensors.Accelerometer(position=x, noise=dr.sensors.GaussianNoise(snr_db=32)) for x in (3, 6)],
        time=time_grid(512), positions=(3, 6),
        record=[dr.Record.signal, dr.Record.modal_parameter.frequencies_hz, dr.Record.case_parameter],
        storage_dtype=np.float32, seed=42,
    )
    return sensor_recording(np.asarray(dataset.signal)), dataset.properties()


@app.cell(hide_code=True)
def _():
    campaign_form = mo.ui.dictionary({
        "count": mo.ui.dropdown({"Full · 4,500": 4500, "Practice · 450": 450}, value="Full · 4,500", label="Recordings"),
        "damage": mo.ui.slider(5, 40, step=5, value=30, label="Local stiffness loss (%)", show_value=True),
    }).form(submit_button_label="Run monitoring campaign")
    mo.vstack([mo.md("""
    ## Monitor the bridge over time

    The campaign uses sensors at **3 m and 6 m**, filtered to 128 Hz. Temperature, mass,
    speed and wind strength vary between recordings. Local damage begins in the final test period.
    The full campaign has **2,900 training, 300 validation, 300 calibration, 500 healthy test and
    500 damaged test** recordings in chronological order. Practice uses one tenth of each count.
    Generating the full simulation can take several minutes on CPU.
    """), campaign_form])
    return (campaign_form,)


@app.cell
def _(campaign_form):
    mo.stop(campaign_form.value is None, mo.md("Choose a campaign and press **Run monitoring campaign** to open the detector exercises."))
    settings = campaign_form.value
    with mo.status.spinner("Simulating and filtering bridge recordings"):
        signals, data = generate_campaign(settings["count"], settings["damage"])
    rec = np.arange(1, len(data) + 1)
    _test_size = len(rec) // 9
    _reserve = len(rec) // 15
    onset = len(rec) - _test_size + 1
    test_start = onset - _test_size
    cal_start = test_start - _reserve
    fit = rec < cal_start - _reserve
    validate = (rec >= cal_start - _reserve) & (rec < cal_start)
    calibrate = (rec >= cal_start) & (rec < test_start)
    healthy_test = (rec >= test_start) & (rec < onset)
    damaged_test = rec >= onset
    mo.md(f"**{len(rec):,} recordings ready.** Each has {signals.shape[1]} sensors × {signals.shape[2]:,} samples. Damage begins at recording **{onset:,}**.")
    return calibrate, damaged_test, data, fit, healthy_test, onset, rec, signals, validate


@app.cell(hide_code=True)
def _():
    freq_noise = mo.ui.slider(0, 4, step=0.25, value=1.5, label="Frequency estimate noise (%)", show_value=True, debounce=True)
    freq_noise
    return (freq_noise,)


@app.cell
def _(data, freq_noise, rec):
    _exact = data[[f"f{i}_hz" for i in range(1, 5)]].to_numpy(dtype=float)
    _rng = np.random.default_rng(42)
    estimated = _exact + _rng.normal(size=(4, len(rec))).T * _exact * freq_noise.value / 100
    return (estimated,)


@app.cell
def _(estimated, onset, rec):
    _fig = Figure(figsize=(10, 4.8), layout="constrained")
    _axes = _fig.subplots(3, 1, sharex=True)
    for _i, _ax in enumerate(_axes):
        _ax.scatter(rec, estimated[:, _i], s=3, alpha=0.55)
        _ax.axvline(onset, ls="--", color="0.3")
        _ax.set_ylabel(f"Mode {_i + 1} (Hz)")
    _axes[-1].set_xlabel("Recording number")
    mo.vstack([mo.md("### Follow three resonance frequencies\n\nCompare their variation before and after the dashed damage-onset line."), _fig])
    return


@app.cell
def _(data, estimated, fit, onset, rec):
    _fig = Figure(figsize=(10, 3.6), layout="constrained")
    _at, _af = _fig.subplots(1, 2)
    for _mask, _label in [(rec < onset, "Healthy"), (rec >= onset, "Damaged")]:
        _at.scatter(data.temperature_c[_mask], estimated[_mask, 0], label=_label, s=7, alpha=0.45)
        _af.scatter(estimated[_mask, 0], estimated[_mask, 1], s=7, alpha=0.45)
    _scaler = StandardScaler().fit(estimated[fit, :2])
    _line = PCA(n_components=1).fit(_scaler.transform(estimated[fit, :2]))
    _points = _scaler.inverse_transform([_line.mean_, _line.mean_ + _line.components_[0]])
    _af.axline(*_points, color="black", lw=1.2)
    _at.set(xlabel="Temperature (°C)", ylabel="Mode 1 (Hz)")
    _af.set(xlabel="Mode 1 (Hz)", ylabel="Mode 2 (Hz)")
    _at.legend()
    mo.vstack([_fig, mo.md("🟦 **A missing thermometer.** Which plot could you still build from accelerometers alone? Increase the noise and see where the two clouds overlap."),
               mo.accordion({"Show the reasoning": mo.md("The right panel uses only frequency estimates. The black line is fitted to standardized healthy training pairs. Distance from it measures how unusual the relationship is.")})])
    return


@app.cell(hide_code=True)
def _():
    components = mo.ui.slider(1, 3, value=1, label="PCA components (four modes)", show_value=True)
    quantile = mo.ui.slider(90, 99.9, step=0.1, value=99, label="Healthy calibration percentile", show_value=True, debounce=True)
    weight = mo.ui.slider(0.05, 1, step=0.05, value=0.1, label="EWMA weight", show_value=True, debounce=True)
    mo.vstack([mo.md("### Calibrate an alarm\n\nTrain PCA on the healthy baseline, then score each recording by its squared distance to its reconstruction. These threshold and smoothing controls also apply to the autoencoder."),
               mo.hstack([components, quantile, weight])])
    return components, quantile, weight


@app.function
def detector_view(scores, name, fit, calibrate, healthy_test, damaged_test, percentile, weight):
    rec = np.arange(1, len(scores) + 1)
    monitor = healthy_test | damaged_test
    onset = rec[damaged_test][0]
    smooth = np.empty_like(scores)
    previous = scores[fit].mean()
    for i, current in enumerate(scores):
        previous = weight * current + (1 - weight) * previous
        smooth[i] = previous
    fig = Figure(figsize=(10, 4.6), layout="constrained")
    axes = fig.subplots(2, 1, sharex=True)
    rows = []
    for ax, series, label in zip(axes, (scores, smooth), ("Raw", "Smoothed")):
        limit = np.percentile(series[calibrate], percentile)
        alarm = monitor & (series > limit)
        starts = alarm & ~np.r_[False, alarm[:-1]]
        new = rec[damaged_test & starts]
        ax.plot(rec[monitor], series[monitor], ".", ms=2.5)
        ax.axhline(limit, color="black", ls="--", label="Healthy limit")
        ax.axvline(onset, color="tab:red", ls=":", label="Damage begins")
        ax.set_ylabel(f"{label} score")
        rows.append({"Score": label, "Threshold": round(float(limit), 4),
                     "Healthy flagged (%)": round(100 * alarm[healthy_test].mean(), 1),
                     "Damaged flagged (%)": round(100 * alarm[damaged_test].mean(), 1),
                     "Healthy alarm episodes": int(starts[healthy_test].sum()),
                     "First new alarm delay": str(int(new[0] - onset)) if new.size else "None"})
    axes[0].set_title(name)
    axes[0].legend()
    axes[1].set_xlabel("Test recording number")
    return mo.vstack([fig, mo.ui.table(pd.DataFrame(rows), selection=None)])


@app.cell
def _(calibrate, components, damaged_test, estimated, fit, healthy_test, quantile, weight):
    _z = StandardScaler().fit(estimated[fit]).transform(estimated)
    _pca = PCA(n_components=components.value).fit(_z[fit])
    q_scores = ((_z - _pca.inverse_transform(_pca.transform(_z))) ** 2).sum(axis=1)
    detector_view(q_scores, "Frequency PCA · reconstruction error", fit, calibrate,
                  healthy_test, damaged_test, quantile.value, weight.value)
    return (q_scores,)


@app.function
def welch_spectra(signals):
    frequency, power = welch(signals, fs=128, nperseg=512, noverlap=256, scaling="spectrum", axis=-1)
    keep = (frequency >= 1) & (frequency <= 40)
    return frequency[keep], np.log10(np.maximum(np.sqrt(power[..., keep]), 1e-8)).astype(np.float32)


@app.cell
def _(signals):
    frequency, log_spectra = welch_spectra(signals)
    return frequency, log_spectra


@app.cell(hide_code=True)
def _():
    training_form = mo.ui.dictionary({
        "latent": mo.ui.slider(4, 64, step=4, value=48, label="Latent dimension", show_value=True),
        "lr": mo.ui.dropdown({"0.0003": 3e-4, "0.001": 1e-3, "0.003": 3e-3}, value="0.001", label="Learning rate"),
        "loss": mo.ui.dropdown(["Peak-weighted MSE", "MSE"], value="Peak-weighted MSE", label="Training loss"),
        "deeper": mo.ui.checkbox(label="Add a hidden layer to the encoder and decoder"),
        "epochs": mo.ui.dropdown({"Baseline · 40 + 25 epochs": (40, 25), "Short · 8 + 4 epochs": (8, 4)},
                                 value="Baseline · 40 + 25 epochs", label="Training schedule"),
    }).form(submit_button_label="Train autoencoder")
    mo.vstack([mo.md("""
    ## Learn a healthy vibration spectrum

    Each sensor contributes 157 Welch bins from 1 to 40 Hz. The encoder compresses both
    spectra into one latent vector. Fit the full network on healthy training data, then freeze
    the encoder and refine the decoder. Each stage restores its best healthy validation checkpoint.

    🟩 **Change one setting.** Predict what happens to validation error when you halve the latent
    dimension. Train, record the result, then try a different learning rate or loss.
    """), training_form])
    return (training_form,)


@app.function
def train_autoencoder(log_spectra, fit, validate, config):
    import copy
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(42)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    x = torch.from_numpy(log_spectra)
    train = x[torch.from_numpy(fit)]
    valid = x[torch.from_numpy(validate)]
    center = train.mean(0)
    shape = tuple(x.shape[1:])
    width = int(np.prod(shape))
    latent = config["latent"]

    def hidden_layers():
        return [nn.Linear(192, 192), nn.GELU()] if config["deeper"] else []

    encoder = nn.Sequential(nn.Flatten(), nn.Linear(width, 192), nn.GELU(),
                            *hidden_layers(), nn.Linear(192, latent))
    decoder = nn.Sequential(nn.Linear(latent, 192), nn.GELU(), *hidden_layers(),
                            nn.Linear(192, width), nn.Unflatten(1, shape))
    model = nn.ModuleList([encoder, decoder])

    def loss(batch):
        residual = decoder(encoder(batch - center)) + center - batch
        if config["loss"] == "MSE":
            return residual.square().mean()
        background = F.avg_pool1d(F.pad(batch, (4, 4), mode="replicate"), 9, stride=1)
        weights = 1 + 3 * (batch - background).clamp(0, 1)
        return (weights * residual.square()).mean()

    history = []
    for stage, epochs in zip(("Full model", "Decoder only"), config["epochs"]):
        if stage == "Decoder only":
            encoder.requires_grad_(False)
        opt = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=config["lr"])
        best_loss = np.inf
        for epoch in range(1, epochs + 1):
            model.train()
            total = 0.0
            for ids in torch.randperm(len(train)).split(64):
                opt.zero_grad()
                objective = loss(train[ids])
                objective.backward()
                opt.step()
                total += objective.item() * len(ids)
            model.eval()
            with torch.no_grad():
                val = loss(valid).item()
            history.append((stage, epoch, total / len(train), val))
            if val < best_loss:
                best_loss = val
                checkpoint = copy.deepcopy(model.state_dict())
        model.load_state_dict(checkpoint)

    with torch.inference_mode():
        embeddings = encoder(x - center)
        reconstructed = 10 ** (decoder(embeddings) + center)
        measured = 10 ** x
        score = (measured - reconstructed).square().mean((1, 2)).sqrt() / measured.square().mean((1, 2)).sqrt().clamp_min(1e-12)
    return embeddings.numpy(), reconstructed.numpy(), score.numpy(), pd.DataFrame(
        history, columns=["Stage", "Epoch", "Training", "Validation"]
    )


@app.cell
def _(fit, log_spectra, training_form, validate):
    mo.stop(training_form.value is None, mo.md("Press **Train autoencoder** to inspect reconstructions and discover loads."))
    with mo.status.spinner("Training the CPU autoencoder"):
        embeddings, reconstructed, ae_scores, history = train_autoencoder(log_spectra, fit, validate, training_form.value)
    _fig = Figure(figsize=(9, 3), layout="constrained")
    for _ax, (_name, _rows) in zip(_fig.subplots(1, 2), history.groupby("Stage", sort=False)):
        _ax.plot(_rows.Epoch, _rows.Training, label="Training")
        _ax.plot(_rows.Epoch, _rows.Validation, label="Validation")
        _ax.set(title=_name, xlabel="Epoch", ylabel="Objective")
        _ax.legend()
    mo.vstack([_fig, mo.md(f"Mean relative RMS error on healthy validation recordings: **{ae_scores[validate].mean():.3f}**.")])
    return ae_scores, embeddings, reconstructed


@app.cell
def _(ae_scores, calibrate, damaged_test, fit, healthy_test, quantile, weight):
    detector_view(ae_scores, "Welch autoencoder · relative RMS reconstruction error", fit, calibrate,
                  healthy_test, damaged_test, quantile.value, weight.value)
    return


@app.cell(hide_code=True)
def _(onset, rec):
    inspect_id = mo.ui.slider(1, int(rec[-1]), value=int(onset), include_input=True, debounce=True, label="Inspect recording")
    inspect_id
    return (inspect_id,)


@app.cell
def _(frequency, inspect_id, log_spectra, reconstructed):
    _i = inspect_id.value - 1
    _fig = Figure(figsize=(10, 3.2), layout="constrained")
    for _j, _ax in enumerate(_fig.subplots(1, 2, sharey=True)):
        _ax.semilogy(frequency, 10 ** log_spectra[_i, _j], label="Measured")
        _ax.semilogy(frequency, reconstructed[_i, _j], label="Reconstructed", alpha=0.8)
        _ax.set(xlabel="Frequency (Hz)", title=f"Sensor at {(3, 6)[_j]} m")
    _fig.axes[0].set_ylabel("Welch amplitude (m/s²)")
    _fig.axes[0].legend()
    mo.vstack([_fig, mo.md("🟦 **Inspect the residual.** Compare a healthy and a damaged recording. Which peaks contribute most of the error?")])
    return


@app.cell(hide_code=True)
def _():
    neighbors = mo.ui.dropdown({"8": 8, "15": 15, "30": 30}, value="15", label="UMAP neighbors")
    mo.vstack([mo.md("""
    ## Identify loads without a crossing log

    Project the healthy test embeddings into two dimensions, then fit three clusters.
    Each cross marks a recorded member nearest its cluster center. Inspect the traces
    before assigning names. Changing the neighborhood size recomputes the map.
    """), neighbors])
    return (neighbors,)


@app.cell
def _(embeddings, healthy_test, neighbors, rec):
    import plotly.graph_objects as go
    from sklearn.cluster import KMeans
    from umap import UMAP

    test_ids = rec[healthy_test]
    _standard = StandardScaler().fit_transform(embeddings[healthy_test])
    xy = UMAP(n_components=2, n_neighbors=neighbors.value, min_dist=0.1, random_state=42, n_jobs=1).fit_transform(_standard)
    _kmeans = KMeans(n_clusters=3, n_init=20, random_state=42).fit(xy)
    cluster_ids = _kmeans.labels_
    representatives = []
    for _c, _center in enumerate(_kmeans.cluster_centers_):
        _members = np.flatnonzero(cluster_ids == _c)
        representatives.append(int(_members[np.linalg.norm(xy[_members] - _center, axis=1).argmin()]))
    _palette = np.array(["#2171b5", "#c65c20", "#418351"])
    _rep_mask = np.isin(np.arange(len(test_ids)), representatives)
    _fig = go.Figure(go.Scatter(x=xy[:, 0].tolist(), y=xy[:, 1].tolist(), mode="markers",
                                marker=dict(color=_palette[cluster_ids].tolist(), size=np.where(_rep_mask, 14, 7).tolist(),
                                            symbol=np.where(_rep_mask, "x", "circle").tolist()),
                                text=[f"Recording {r} · cluster {c + 1}" for r, c in zip(test_ids, cluster_ids)],
                                hovertemplate="%{text}<extra></extra>"))
    for _c, _row in enumerate(representatives):
        _fig.add_annotation(x=xy[_row, 0], y=xy[_row, 1], text=f"C{_c + 1} · #{test_ids[_row]}",
                            showarrow=True, ax=35, ay=-24, bgcolor="white")
    _fig.update_layout(xaxis_title="UMAP 1", yaxis_title="UMAP 2", height=370,
                       dragmode="select", clickmode="event+select", margin=dict(t=25, b=30))
    map_picker = mo.ui.plotly(_fig)
    mo.vstack([map_picker, mo.md("Click a point or drag a selection to inspect its first recording beside its representative.")])
    return cluster_ids, map_picker, representatives, test_ids, xy


@app.cell
def _(map_picker, cluster_ids, healthy_test, representatives, signals, test_ids):
    _member = map_picker.indices[0] if map_picker.indices else representatives[0]
    _center = representatives[cluster_ids[_member]]
    _test = signals[healthy_test]
    _fig = Figure(figsize=(10, 3.1), layout="constrained")
    for _ax, _i, _title in zip(_fig.subplots(1, 2), (_member, _center), ("Selected recording", "Nearest to center")):
        for _s, _location in enumerate((3, 6)):
            _ax.plot(time_grid(128), _test[_i, _s], lw=0.6, label=f"{_location} m")
        _ax.set(title=f"{_title} · #{test_ids[_i]}", xlabel="Time (s)")
    _fig.axes[0].set_ylabel("Acceleration (m/s²)")
    _fig.axes[0].legend()
    _fig
    return


@app.cell
def _(healthy_test, representatives, signals, test_ids):
    _fig = Figure(figsize=(10, 5), layout="constrained")
    _test = signals[healthy_test]
    for _c, (_ax, _row) in enumerate(zip(_fig.subplots(3, 1, sharex=True), representatives)):
        _ax.plot(time_grid(128), _test[_row].T, lw=0.6)
        _ax.set_ylabel("Accel. (m/s²)")
        _ax.set_title(f"Cluster {_c + 1} · #{test_ids[_row]}", fontsize=10)
    _fig.axes[-1].set_xlabel("Time (s)")
    naming = mo.ui.dictionary({str(i): mo.ui.dropdown(["Unassigned", "Cyclist", "Runner", "Wind"],
                               value="Unassigned", label=f"Cluster {i + 1}") for i in range(3)})
    mo.vstack([_fig, mo.md("Which trace shows repeated footfalls? Which stays irregular for all eight seconds? Assign your hypotheses below."), naming])
    return (naming,)


@app.cell
def _(cluster_ids, data, healthy_test, naming, xy):
    _fig = Figure(figsize=(10, 3.8), layout="constrained")
    _rows = data.loc[healthy_test]
    for _ax, _field, _label in zip(_fig.subplots(1, 2), ("speed_m_s", "mass_kg"), ("Speed (m/s)", "Mass (kg)")):
        _v = _rows[_field].to_numpy()
        _moving = _v > 0
        _norm = Normalize(_v[_moving].min(), _v[_moving].max())
        for _c, _marker in enumerate(("o", "^", "s")):
            _mask = cluster_ids == _c
            _on = _mask & _moving
            _points = _ax.scatter(xy[_on, 0], xy[_on, 1], c=_v[_on], norm=_norm, cmap="viridis", s=13,
                                  marker=_marker, label=f"C{_c + 1} · {naming.value[str(_c)]}")
            _off = _mask & ~_moving
            _ax.scatter(xy[_off, 0], xy[_off, 1], color="0.7", s=10, marker=_marker)
        _fig.colorbar(_points, ax=_ax, label=_label)
        _ax.set(xlabel="UMAP 1", ylabel="UMAP 2")
    _fig.axes[0].legend(fontsize=8)
    mo.vstack([mo.md("### Compare your labels with the simulated crossing conditions\n\nColor shows speed and mass on separate copies of the same map. Gray points have no moving load."), _fig])
    return


if __name__ == "__main__":
    app.run()
