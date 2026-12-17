# /// script
# requires-python = ">=3.11,<3.14"
# dependencies = [
#     "marimo>=0.26.1,<0.27", "dynaresp[optuna]==0.6.0", "matplotlib>=3.8",
#     "numpy>=1.26", "pandas>=2.2", "scipy>=1.12", "scikit-learn>=1.5",
#     "torch>=2.4; sys_platform != 'emscripten'",
#     "umap-learn>=0.5.7; sys_platform != 'emscripten'", "plotly>=5.20",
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
app = marimo.App(width="medium", app_title="How does a bridge reveal damage?")

with app.setup:
    import sys
    import marimo as mo
    import dynaresp as dr
    import numpy as np
    import pandas as pd
    from matplotlib.colors import Normalize
    from matplotlib.figure import Figure
    from scipy.signal import resample_poly, welch
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler

    in_browser = sys.platform == "emscripten"
    if in_browser:
        from threading import RLock as _RLock
        from tqdm.auto import tqdm as _tqdm

        # DynaResp creates a progress bar even for a serial, silent campaign.
        # Its default process lock and monitor thread are unavailable in Molab.
        _tqdm.set_lock(_RLock())
        _tqdm.monitor_interval = 0


@app.cell(hide_code=True)
def _():
    mo.vstack([
        mo.md("# How does a bridge reveal damage?"),
        crossing_illustrations(),
        mo.md("""
        A cyclist and a runner cross the same 12 m footbridge. Two accelerometers record very different
        vibrations. Which differences tell you **who crossed**, and which might tell you **the bridge changed**?

        Move two sensors to catch all eight modes, then replay a crossing in slow motion.
        Press **Run monitoring campaign** to hunt for damage in a longer record.
        """),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.sidebar(mo.outline(label="Lab sections"))
    return


@app.function(hide_code=True)
def make_beam(temperature=15.0, stiffness_loss=0.0, damping=0.0, n_modes=8):
    return dr.Beam(
        length=12.0, section=("rectangular", 0.28, 0.22),
        young_modulus=210e9 * (1 - 0.01 * (temperature - 15)), density=7850,
        damping_ratio=damping, n_elements=12, n_modes=n_modes,
        stiffness_reductions={4: stiffness_loss, 5: stiffness_loss},
    )


@app.function(hide_code=True)
def time_grid(rate):
    return np.arange(8 * rate) / rate


@app.function(hide_code=True)
def run_case(beam, load, positions, rate):
    spec = dr.SimulationSpec(
        system=beam, load=load,
        sensors=tuple(dr.sensors.Accelerometer(position=x) for x in positions),
        time=time_grid(rate), positions=np.arange(13),
    )
    return dr.run_simulation(spec, seed=42)


@app.function(hide_code=True)
def fft_amplitude(signal, rate):
    n = signal.shape[-1]
    window = np.hanning(n)
    centered = signal - signal.mean(axis=-1, keepdims=True)
    amplitude = np.abs(np.fft.rfft(centered * window, axis=-1)) / window.sum()
    amplitude[..., 1:(n + 1) // 2] *= 2
    return np.fft.rfftfreq(n, 1 / rate), amplitude


@app.function(hide_code=True)
def sensor_recording(values, output_rate=128):
    """Filter the 512 Hz simulation along time, then decimate."""
    return resample_poly(values, up=1, down=512 // output_rate, axis=-1)


@app.function(hide_code=True)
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
    if np.any(acceleration):
        axes[1, 1].set_yscale("log")
    else:
        axes[1, 1].text(0.5, 0.25, "Both supports stay still. Move a sensor inward.",
                        transform=axes[1, 1].transAxes, ha="center", fontsize=9)
    axes[1, 1].legend()
    axes[0, 0].set_title("Time histories")
    axes[0, 1].set_title("One-sided amplitudes")
    axes[1, 0].set_xlabel("Time (s)")
    axes[1, 1].set_xlabel("Frequency (Hz)")
    return fig


@app.cell(hide_code=True)
def _():
    beam = make_beam()
    span_grid = np.linspace(0, 12, 241)
    modes = beam.modal_analysis(span_grid)
    return beam, modes, span_grid


@app.cell(hide_code=True)
def _():
    mode = mo.ui.slider(1, 8, value=3, label="Bending mode", show_value=True)
    sensor_a = mo.ui.slider(0, 12, step=0.25, value=3, label="Sensor 1 (m)", show_value=True, debounce=True)
    sensor_b = mo.ui.slider(0, 12, step=0.25, value=6, label="Sensor 2 (m)", show_value=True, debounce=True)
    mo.vstack([mo.md("## Where can a sensor see a mode?"),
               mo.hstack([mode, sensor_a, sensor_b], wrap=True)])
    return mode, sensor_a, sensor_b


@app.cell(hide_code=True)
def _(sensor_a, sensor_b):
    sensor_positions = [sensor_a.value, sensor_b.value]
    return (sensor_positions,)


@app.cell(hide_code=True)
def _(mode, modes, sensor_positions, span_grid):
    _i = mode.value - 1
    _normalized = modes.mode_shapes / np.max(np.abs(modes.mode_shapes), axis=1, keepdims=True)
    _visibility = np.array([np.interp(sensor_positions, span_grid, row) for row in _normalized])
    _best = np.max(np.abs(_visibility), axis=1)
    _covered = _best >= 0.60
    _player = bridge_player({
        "mode": mode.value, "frequency": round(modes.frequencies_hz[_i], 2),
        "shape": _normalized[_i].tolist(), "sensors": sensor_positions,
        "peaks": _visibility[_i].tolist(),
    })
    _tiles = []
    for _n, (_hz, _ratio, _ok) in enumerate(zip(modes.frequencies_hz, _best, _covered)):
        _color = "#087f75" if _ok else "#bd572c"
        _border = "2px solid currentColor" if _n == _i else "2px solid transparent"
        _tiles.append(f"""
            <div style="padding:6px;border:{_border};border-radius:8px;text-align:center">
                <strong>Mode {_n+1}</strong><br>{_hz:.2f} Hz
                <div style="background:#87939a38;border-radius:4px;overflow:hidden;margin:5px 0">
                    <div style="height:5px;width:{100*_ratio:.2f}%;background:{_color}"></div>
                </div>
                {'✓' if _ok else '↓'} {_ratio:.0%}
            </div>""")
    _meter = mo.Html('<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(80px,1fr));'
                     'font-size:13px;font-variant-numeric:tabular-nums">' + "".join(_tiles) + '</div>')
    if _covered.all():
        _feedback = "All eight covered! Try moving one sensor to midspan. Which modes become harder to see?"
    elif 6 in sensor_positions:
        _feedback = "Midspan misses every even mode. Try moving that sensor first."
    else:
        _feedback = f"Try mode {np.argmin(_best) + 1}. Move one sensor away from a node."
    mo.vstack([_player,
               mo.md(f"**{_covered.sum()} of 8 modes covered.** Place the sensors so at least one sees "
                     f"60% of the peak amplitude of each mode. {_feedback}"),
               _meter,
               mo.accordion({"Why does a sensor miss a mode?": mo.md(
                   "At a **node**, the deck stays still for that mode. Try mode 3 at **4 m and 8 m** "
                   "or mode 2 at **6 m**. The bars show the larger absolute mode shape at your two sensors, "
                   "relative to the peak along the span. The 60% target is a placement exercise.")})])
    return


@app.cell(hide_code=True)
def _():
    wind_x = mo.ui.slider(1, 11, step=0.25, value=3, label="Wind position (m)", show_value=True, debounce=True)
    rate_choice = mo.ui.dropdown({"64 Hz": 64, "128 Hz": 128, "256 Hz": 256}, value="128 Hz", label="Recorder rate")
    mo.vstack([mo.md("## A windy bridge\n\nTwo accelerometers record eight seconds of motion. Compare the blue and orange peaks with the natural frequencies above."),
               mo.hstack([wind_x, rate_choice])])
    return rate_choice, wind_x


@app.cell(hide_code=True)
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


@app.cell(hide_code=True)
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


@app.function(hide_code=True)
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


@app.cell(hide_code=True)
def _(ambient, cadence, loss, mass, span_grid, speed):
    _beam = make_beam(ambient.value, loss.value / 100, damping=0.012, n_modes=3)
    crossings = {}
    for _kind in ("Cyclist", "Runner", "Wind"):
        _load = crossing_load(_kind, mass.value, speed.value, cadence.value, 10)
        crossings[_kind] = run_case(_beam, _load, (3, 6), 128)
    _shapes = _beam.modal_analysis(span_grid).mode_shapes
    _cases = {}
    for _kind, _sample in crossings.items():
        # Send the three modal coordinates instead of a full deck mesh per frame.
        _cases[_kind] = {
            "motion": _sample.displacement.tolist(),
            "peak": float(np.max(np.abs(_shapes.T @ _sample.displacement))),
            "signals": _sample.signal.tolist(),
            "forces": [{"x": p.positions.tolist(), "y": np.where(p.active, p.values, 0).tolist()}
                       for p in _sample.point_forces],
        }
    mo.vstack([
        bridge_player({"cases": _cases, "shapes": _shapes.tolist(), "rate": 128,
                       "sensors": [3, 6], "damage": loss.value}),
        mo.md("Arrows mark the applied forces. Deck motion is magnified separately for each load. "
              "Click either trace after the last footfall or wheel to inspect the free vibration."),
    ])
    return (crossings,)


@app.cell(hide_code=True)
def _(cadence, crossings):
    _fig = Figure(figsize=(11, 6), layout="constrained")
    _axes = _fig.subplots(3, 3, sharex="row")
    for _col, (_kind, _sample) in enumerate(crossings.items()):
        _force = _sample.load_values
        _signals = _sample.signal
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
               mo.accordion({"Calculate contact time": mo.md(f"The period is **{1/cadence.value:.3f} s**. One foot loads the deck for 43% of that period, or **{0.43/cadence.value:.3f} s**.")}),
               mo.md("🟨 **Is that peak a footstep or a bridge resonance?** Keep temperature and damage fixed. "
                     "Change the runner’s cadence. Which peaks follow the footsteps? Which persist at the same frequency? "
                     "Look at the vibration after the crossing and compare both sensors.")])
    return


@app.function(hide_code=True)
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
        return make_beam(temp, loss, 0.012, n_modes=3), crossing_load(("Cyclist", "Runner", "Wind")[kind], mass, speed, 3, wind)

    dataset = dr.generate_dataset(
        n_samples=count, make_case=make_case,
        sensors=[dr.sensors.Accelerometer(position=x, noise=dr.sensors.GaussianNoise(snr_db=32)) for x in (3, 6)],
        time=time_grid(128), positions=(3, 6),
        record=[dr.Record.signal, dr.Record.modal_parameter.frequencies_hz, dr.Record.case_parameter],
        storage_dtype=np.float32, seed=42,
    )
    return np.asarray(dataset.signal), dataset.properties()


@app.cell(hide_code=True)
def _():
    campaign_form = mo.ui.dictionary({
        "count": mo.ui.dropdown({"Full · 4,500": 4500, "Practice · 450": 450},
                                value="Practice · 450" if in_browser else "Full · 4,500", label="Recordings"),
        "damage": mo.ui.slider(5, 40, step=5, value=30, label="Local stiffness loss (%)", show_value=True),
    }).form(submit_button_label="Run monitoring campaign")
    mo.vstack([mo.md("""
    ## Monitor the bridge over time

    We now retain the **first three bending modes** and simulate eight seconds directly at **128 Hz**.
    Each sensor at **3 m or 6 m** produces 1,024 samples per recording. Temperature, mass,
    speed and wind strength vary between recordings. Local damage begins in the final test period.
    The full campaign has **2,900 training, 300 validation, 300 calibration, 500 healthy test and
    500 damaged test** recordings in chronological order. Practice uses one tenth of each count.
    Generating the full simulation can take several minutes on CPU.
    """), campaign_form])
    return (campaign_form,)


@app.cell(hide_code=True)
def _(campaign_form):
    mo.stop(campaign_form.value is None, mo.md("Choose a campaign and press **Run monitoring campaign** to open the detector exercises."))
    settings = campaign_form.value
    with mo.status.spinner("Simulating bridge recordings at 128 Hz"):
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
    mo.md(f"**{len(rec):,} recordings ready.** Healthy training **{fit.sum():,}** · "
          f"validation **{validate.sum()}** · calibration **{calibrate.sum()}** · "
          f"healthy test **{healthy_test.sum()}** · damaged test **{damaged_test.sum()}**.")
    return calibrate, damaged_test, data, fit, healthy_test, onset, rec, signals, validate


@app.cell(hide_code=True)
def _(rec):
    freq_noise = mo.ui.slider(0, 4, step=0.25, value=1.5, label="Frequency estimate noise (%)", show_value=True, debounce=True)
    show_temperature = mo.ui.checkbox(value=True, label="Overlay temperature")
    reveal_damage = mo.ui.checkbox(label="Reveal damage onset")
    onset_guess = mo.ui.slider(1, len(rec), value=len(rec) // 2, debounce=True, include_input=True,
                               label="First damaged recording", full_width=True)
    mo.vstack([mo.md("## Can you spot the onset of damage?\n\n"
                     "These estimates use the simulator’s natural frequencies plus random error. "
                     "Move the purple line to your best guess, then reveal the onset. "
                     "What distinguishes the change from earlier temperature cycles?"),
               mo.hstack([freq_noise, show_temperature, reveal_damage], wrap=True), onset_guess])
    return freq_noise, onset_guess, reveal_damage, show_temperature


@app.cell(hide_code=True)
def _(data, freq_noise, rec):
    _exact = data[["f1_hz", "f2_hz", "f3_hz"]].to_numpy(dtype=float)
    _rng = np.random.default_rng(42)
    estimated = _exact + _rng.normal(size=_exact.T.shape).T * _exact * freq_noise.value / 100
    return (estimated,)


@app.cell(hide_code=True)
def _(data, estimated, onset, onset_guess, rec, reveal_damage, show_temperature):
    _fig = Figure(figsize=(10, 4.8), layout="constrained")
    _axes = _fig.subplots(3, 1, sharex=True)
    for _i, _ax in enumerate(_axes):
        _ax.scatter(rec, estimated[:, _i], s=3, alpha=0.55, color="#176593")
        _ax.set_ylabel(f"Mode {_i + 1} (Hz)", color="#176593")
        if show_temperature.value:
            _temp = _ax.twinx()
            _temp.plot(rec, data["temperature_c"], color="#b35522", alpha=0.4, lw=0.65)
            _temp.set_ylabel("Temp. (°C)", color="#b35522")
        _ax.axvline(onset_guess.value, color="#7441aa", lw=1.5)
        if reveal_damage.value:
            _ax.axvline(onset, ls="--", color="#182e40", lw=1.5)
    _axes[-1].set_xlabel("Recording number")
    _i = onset_guess.value - 1
    _details = f"**#{_i + 1}** · {data.temperature_c.iloc[_i]:.1f} °C · " + " / ".join(
        f"{v:.2f} Hz" for v in estimated[_i]
    )
    if reveal_damage.value:
        _delta = onset_guess.value - onset
        _timing = "exactly right" if _delta == 0 else (
            f"{abs(_delta)} recording{'s' if abs(_delta) != 1 else ''} {'early' if _delta < 0 else 'late'}"
        )
        _details += f"\n\nDamage began at **#{onset}** (dashed line). Your guess was **{_timing}**."
    mo.vstack([_fig, mo.md(_details)])
    return


@app.cell(hide_code=True)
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
    components = mo.ui.slider(1, 2, value=1, label="PCA components retained", show_value=True)
    quantile = mo.ui.slider(90, 99.9, step=0.1, value=99, label="PCA calibration percentile", show_value=True, debounce=True)
    weight = mo.ui.slider(0.01, 1, step=0.01, value=0.01, label="EWMA weight", show_value=True, debounce=True)
    mo.vstack([mo.md("## Detect a change with PCA\n\nFit PCA to the three standardized frequencies from healthy training. "
                     "The score is the sum of the three squared reconstruction errors. Retaining all three components "
                     "would reconstruct every observation, including damaged ones. Compare one component with two."),
               mo.hstack([components, quantile, weight], wrap=True)])
    return components, quantile, weight


@app.function(hide_code=True)
def detector_view(scores, name, fit, calibrate, healthy_test, damaged_test, percentile, weight):
    rec = np.arange(1, len(scores) + 1)
    monitor = healthy_test | damaged_test
    onset = rec[damaged_test][0]
    smooth = ewma_scores(scores, fit, weight)
    fig = Figure(figsize=(10, 4.6), layout="constrained")
    axes = fig.subplots(2, 1, sharex=True)
    rows = []
    for ax, series, label in zip(axes, (scores, smooth), ("Raw", "Smoothed")):
        limit = np.percentile(series[calibrate], percentile)
        alarm = monitor & (series > limit)
        starts = alarm & ~np.r_[False, alarm[:-1]]
        new = rec[damaged_test & starts]
        ax.plot(rec[monitor], series[monitor], "." if label == "Raw" else "-", color="#276098", lw=1, ms=3)
        ax.scatter(rec[alarm], series[alarm], s=9, color="#b3401e", label="Above limit", zorder=3)
        ax.axhline(limit, color="#24374b", ls="--", label=f"{percentile:g}% healthy limit")
        ax.axvline(onset, color="#24374b", ls=":", label="Damage begins")
        ax.set_ylabel(f"{label} score")
        rows.append({"Score": label, "Threshold": round(float(limit), 4),
                     "Healthy flagged (%)": round(100 * alarm[healthy_test].mean(), 1),
                     "Damaged flagged (%)": round(100 * alarm[damaged_test].mean(), 1),
                     "Healthy alarm episodes": int(starts[healthy_test].sum()),
                     "First new alarm delay": str(int(new[0] - onset)) if new.size else "None"})
    axes[0].set_title(name)
    axes[0].legend(ncol=3, fontsize=8)
    axes[1].set_xlabel("Test recording number")
    return mo.vstack([fig, mo.ui.table(pd.DataFrame(rows), selection=None)])


@app.cell(hide_code=True)
def _(calibrate, components, damaged_test, estimated, fit, healthy_test, quantile, weight):
    _z = StandardScaler().fit(estimated[fit]).transform(estimated)
    _pca = PCA(n_components=components.value).fit(_z[fit])
    q_scores = ((_z - _pca.inverse_transform(_pca.transform(_z))) ** 2).sum(axis=1)
    detector_view(q_scores, "Frequency PCA · reconstruction error", fit, calibrate,
                  healthy_test, damaged_test, quantile.value, weight.value)
    return (q_scores,)


@app.function(hide_code=True)
def ewma_scores(scores, fit, weight):
    smooth = np.empty_like(scores)
    previous = scores[fit].mean()
    for i, current in enumerate(scores):
        previous = weight * current + (1 - weight) * previous
        smooth[i] = previous
    return smooth


@app.cell(hide_code=True)
def _(healthy_test):
    _n = int(healthy_test.sum())
    alarm_budget = mo.ui.slider(0, _n // 5, value=_n // 50, show_value=True,
                                label=f"Allowed false flags per {_n} healthy recordings")
    alarm_score = mo.ui.radio(["Raw", "Smoothed"], value="Raw", inline=True, label="PCA score")
    mo.vstack([
        mo.md("### Set an alarm budget\n\nHow many false flags can you investigate? "
              "Switch scores and see how many damaged recordings you catch within that budget."),
        mo.hstack([alarm_budget, alarm_score], wrap=True),
    ])
    return alarm_budget, alarm_score


@app.cell(hide_code=True)
def _(alarm_budget, alarm_score, calibrate, damaged_test, fit, healthy_test, q_scores, quantile, weight):
    _scores = q_scores if alarm_score.value == "Raw" else ewma_scores(q_scores, fit, weight.value)
    _flags = _scores > np.percentile(_scores[calibrate], quantile.value)
    _excess = int(_flags[healthy_test].sum()) - alarm_budget.value
    _status = "Within budget" if _excess <= 0 else f"Over budget by {_excess}"

    def _strip(mask, label, color):
        _tiles = "".join(
            f'<span title="Recording {i + 1} · {"flagged" if _flags[i] else "clear"}" '
            f'style="background:{color if _flags[i] else "#88949f33"};border-radius:2px"></span>'
            for i in np.flatnonzero(mask)
        )
        return mo.Html(
            f'<div>{label} &nbsp; <b>{_flags[mask].sum()} / {mask.sum()}</b></div>'
            '<div style="display:grid;grid-template-columns:repeat(50,minmax(0,1fr));'
            f'grid-auto-rows:10px;gap:2px;margin-top:5px">{_tiles}</div>'
        )

    mo.vstack([
        mo.md(f"**{_status}** · Each tile is one test recording in time order. Colored tiles triggered alarms."),
        _strip(healthy_test, "Healthy recordings flagged", "#bd572c"),
        _strip(damaged_test, "Damaged recordings detected", "#087f75"),
    ])
    return


@app.function(hide_code=True)
def welch_spectra(signals):
    frequency, power = welch(signals, fs=128, nperseg=512, noverlap=256, scaling="spectrum", axis=-1)
    keep = (frequency >= 1) & (frequency <= 40)
    return frequency[keep], np.log10(np.maximum(np.sqrt(power[..., keep]), 1e-8)).astype(np.float32)


@app.cell(hide_code=True)
def _(signals):
    frequency, log_spectra = welch_spectra(signals)
    return frequency, log_spectra


@app.cell(hide_code=True)
def _():
    spectral_rank = mo.ui.dropdown({"8": 8, "24": 24, "48": 48}, value="48", label="Welch PCA components")
    mo.vstack([mo.md("## What if we keep the whole spectrum?\n\n"
                     "A peak can change height even when its frequency stays the same. From 1 to 40 Hz, each sensor "
                     "contributes 157 Welch amplitudes. Both sensors together give **314 features per recording**. "
                     "Start with a linear reconstruction of the log amplitudes. "
                     "To score a recording, convert back to linear amplitudes and divide the RMS error by the measured RMS."),
               spectral_rank])
    return (spectral_rank,)


@app.cell(hide_code=True)
def _(fit, log_spectra, spectral_rank):
    _flat = log_spectra.reshape(len(log_spectra), -1)
    _pca = PCA(n_components=spectral_rank.value, svd_solver="full").fit(_flat[fit])
    _measured = 10.0 ** _flat
    _reconstruction = 10.0 ** _pca.inverse_transform(_pca.transform(_flat))
    welch_scores = np.linalg.norm(_reconstruction - _measured, axis=1) / np.linalg.norm(_measured, axis=1)
    mo.md(f"The retained components explain **{_pca.explained_variance_ratio_.sum():.1%}** of the healthy training variance.")
    return (welch_scores,)


@app.cell(hide_code=True)
def _(calibrate, damaged_test, fit, healthy_test, quantile, weight, welch_scores):
    mo.vstack([detector_view(welch_scores, "Welch PCA · relative RMS error", fit, calibrate,
                            healthy_test, damaged_test, quantile.value, weight.value),
               mo.md("🟨 **Read both charts.** Does one crossing distinguish damage? How many separate "
                     "false alarms occur before damage begins? Consecutive flags after onset come from one damage episode.")])
    return


@app.cell(hide_code=True)
def _():
    training_form = mo.ui.dictionary({
        "latent": mo.ui.slider(4, 64, step=4, value=48, label="Latent dimension", show_value=True),
        "hidden": mo.ui.dropdown({"192": 192, "384": 384}, value="384", label="Hidden units per layer"),
        "lr": mo.ui.dropdown({"0.0003": 3e-4, "0.001": 1e-3, "0.002": 2e-3}, value="0.002", label="Learning rate"),
        "deeper": mo.ui.checkbox(label="Add a hidden layer to the encoder and decoder"),
        "epochs": mo.ui.dropdown({"Session · 140 epochs": 140, "120 epochs": 120, "40 epochs": 40, "Quick · 8 epochs": 8},
                                 value="Quick · 8 epochs" if in_browser else "Session · 140 epochs", label="Training schedule"),
    }).form(submit_button_label="Train autoencoder")
    mo.vstack([mo.md("""
    ## Reconstruct spectra with an autoencoder

    Each sensor contributes 157 Welch bins from 1 to 40 Hz. The encoder compresses both
    spectra into one latent vector. Train the encoder and decoder together on healthy recordings
    by minimizing the mean squared error (MSE) across all sensor and frequency bins in log amplitude.
    The checkpoint with the lowest healthy validation loss supplies the reconstructions and embeddings.

    🟩 **Read the network.** Trace 314 inputs through 384 hidden units to 48 latent values.
    Predict which peaks will be harder to reconstruct with eight latent values. Change only that control,
    press **Train autoencoder** again, and compare the healthy validation error and the peaks.
    """), mo.md("Browser training uses a scikit-learn ReLU autoencoder." if in_browser
                else "Native training uses a PyTorch GELU autoencoder."), training_form])
    return (training_form,)


@app.function(hide_code=True)
def train_browser_autoencoder(log_spectra, fit, validate, config):
    from sklearn.neural_network import MLPRegressor

    x = log_spectra.reshape(len(log_spectra), -1)
    train, valid = x[fit], x[validate]
    hidden = (config["hidden"],) * (2 if config["deeper"] else 1)
    model = MLPRegressor(hidden_layer_sizes=(*hidden, config["latent"], *hidden),
                         activation="relu", solver="adam", learning_rate_init=config["lr"],
                         batch_size=min(64, len(train)), random_state=np.random.RandomState(42))
    best_loss = np.inf
    history = []
    for epoch in range(1, config["epochs"] + 1):
        model.partial_fit(train, train)
        val = ((model.predict(valid) - valid) ** 2).mean()
        history.append((epoch, ((model.predict(train) - train) ** 2).mean(), val))
        if val < best_loss:
            best_loss = val
            weights = [w.copy() for w in model.coefs_]
            biases = [b.copy() for b in model.intercepts_]

    activation = x
    for layer, (w, b) in enumerate(zip(weights, biases)):
        activation = activation @ w + b
        if layer < len(weights) - 1:
            activation = np.maximum(activation, 0)
        if layer == len(hidden):
            embeddings = activation
    reconstructed = 10 ** activation
    measured = 10 ** x
    scores = np.linalg.norm(reconstructed - measured, axis=1) / np.linalg.norm(measured, axis=1)
    return embeddings, reconstructed.reshape(log_spectra.shape), scores, pd.DataFrame(
        history, columns=["Epoch", "Training", "Validation"]
    )


@app.function(hide_code=True)
def train_autoencoder(log_spectra, fit, validate, config):
    if in_browser:
        return train_browser_autoencoder(log_spectra, fit, validate, config)

    import copy
    import torch
    from torch import nn
    from torch.nn import functional as F

    torch.manual_seed(42)
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    x = torch.from_numpy(log_spectra)
    train = x[torch.from_numpy(fit)]
    valid = x[torch.from_numpy(validate)]
    shape = tuple(x.shape[1:])
    width = int(np.prod(shape))
    latent = config["latent"]
    hidden = config["hidden"]

    def hidden_layers():
        return [nn.Linear(hidden, hidden), nn.GELU()] if config["deeper"] else []

    encoder = nn.Sequential(nn.Flatten(), nn.Linear(width, hidden), nn.GELU(),
                            *hidden_layers(), nn.Linear(hidden, latent))
    decoder = nn.Sequential(nn.Linear(latent, hidden), nn.GELU(), *hidden_layers(),
                            nn.Linear(hidden, width), nn.Unflatten(1, shape))
    model = nn.Sequential(encoder, decoder)

    history = []
    opt = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    best_loss = np.inf
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        total = 0.0
        for ids in torch.randperm(len(train)).split(64):
            opt.zero_grad()
            batch = train[ids]
            objective = F.mse_loss(model(batch), batch)
            objective.backward()
            opt.step()
            total += objective.item() * len(ids)
        model.eval()
        with torch.no_grad():
            val = F.mse_loss(model(valid), valid).item()
        history.append((epoch, total / len(train), val))
        if val < best_loss:
            best_loss = val
            checkpoint = copy.deepcopy(model.state_dict())
    model.load_state_dict(checkpoint)

    with torch.inference_mode():
        embeddings = encoder(x)
        reconstructed = 10 ** decoder(embeddings)
        measured = 10 ** x
        score = (measured - reconstructed).square().mean((1, 2)).sqrt() / measured.square().mean((1, 2)).sqrt().clamp_min(1e-12)
    return embeddings.numpy(), reconstructed.numpy(), score.numpy(), pd.DataFrame(
        history, columns=["Epoch", "Training", "Validation"]
    )


@app.cell(hide_code=True)
def _(fit, log_spectra, training_form, validate):
    mo.stop(training_form.value is None, mo.md("Press **Train autoencoder** to inspect reconstructions and discover loads."))
    with mo.status.spinner("Training the CPU autoencoder"):
        embeddings, reconstructed, ae_scores, history = train_autoencoder(log_spectra, fit, validate, training_form.value)
    _fig = Figure(figsize=(9, 3.8), layout="constrained")
    _ax = _fig.subplots()
    _curves = history.set_index("Epoch")
    _curves.plot(ax=_ax)
    _ax.set(title="Autoencoder training", ylabel="MSE (log amplitude)")
    _ax.legend(loc="upper left")
    _zoom = _ax.inset_axes([0.60, 0.48, 0.36, 0.38])
    _tail = _curves.tail(min(10, len(_curves) // 2))
    _tail.plot(ax=_zoom, legend=False)
    _zoom.set(xlabel="", title=f"Last {len(_tail)} epochs")
    _zoom.tick_params(labelsize=8)
    _ax.indicate_inset_zoom(_zoom, edgecolor="gray")
    _best = history.loc[history["Validation"].idxmin()]
    mo.vstack([_fig, mo.md(f"Best healthy validation MSE **{_best.Validation:.5f}** at epoch **{int(_best.Epoch)}**. "
                           f"Mean validation relative RMS error **{ae_scores[validate].mean():.3f}**.")])
    return ae_scores, embeddings, reconstructed


@app.cell(hide_code=True)
def _():
    ae_percentile = mo.ui.slider(90, 99.9, step=0.1, value=95, label="Autoencoder calibration percentile", show_value=True, debounce=True)
    mo.vstack([mo.md("### Autoencoder control chart\n\nThe session uses a 95th-percentile limit for this detector. "
                     "Set it to the same percentile as PCA for a comparison at the same calibration setting."),
               ae_percentile])
    return (ae_percentile,)


@app.cell(hide_code=True)
def _(ae_percentile, ae_scores, calibrate, damaged_test, fit, healthy_test, weight):
    detector_view(ae_scores, "Welch autoencoder · relative RMS reconstruction error", fit, calibrate,
                  healthy_test, damaged_test, ae_percentile.value, weight.value)
    return


@app.cell(hide_code=True)
def _():
    inspect_load = mo.ui.dropdown(["Cyclist", "Runner", "Wind"], value="Cyclist", label="Load")
    inspect_condition = mo.ui.radio(["Healthy", "Damaged"], value="Healthy", inline=True, label="Test period")
    mo.vstack([mo.md("### Compare reconstruction by load\n\n"
                     "Use the simulator’s labels to inspect the predictions. Each example starts at the recording "
                     "nearest the median error for the selected load and condition."),
               mo.hstack([inspect_load, inspect_condition], justify="start", wrap=True)])
    return inspect_condition, inspect_load


@app.cell(hide_code=True)
def _(ae_scores, damaged_test, data, healthy_test, inspect_condition, inspect_load, rec):
    _code = ("Cyclist", "Runner", "Wind").index(inspect_load.value)
    _period = healthy_test if inspect_condition.value == "Healthy" else damaged_test
    _rows = np.flatnonzero(_period & (data["load_type"].to_numpy() == _code))
    _example = _rows[np.argmin(np.abs(ae_scores[_rows] - np.median(ae_scores[_rows])))]
    inspect_id = mo.ui.dropdown(rec[_rows].tolist(), value=int(rec[_example]), searchable=True, label="Recording")
    inspect_id
    return (inspect_id,)


@app.cell(hide_code=True)
def _(ae_scores, frequency, inspect_id, log_spectra, reconstructed):
    _i = inspect_id.value - 1
    _fig = Figure(figsize=(10, 3.2), layout="constrained")
    for _j, _ax in enumerate(_fig.subplots(1, 2, sharey=True)):
        _ax.semilogy(frequency, 10 ** log_spectra[_i, _j], color="#175a86", label="Measured")
        _ax.semilogy(frequency, reconstructed[_i, _j], color="#b35522", ls="--", label="Reconstructed")
        _ax.set(xlabel="Frequency (Hz)", title=f"Sensor at {(3, 6)[_j]} m")
    _fig.axes[0].set_ylabel("Welch amplitude (m/s²)")
    _fig.axes[0].legend()
    mo.vstack([_fig, mo.md(f"Recording **{inspect_id.value}** has relative RMS error **{ae_scores[_i]:.3f}**. "
                           "Which resonance is hardest to reconstruct?")])
    return


@app.cell(hide_code=True)
def _(ae_percentile, ae_scores, calibrate, damaged_test, data, healthy_test):
    _fig = Figure(figsize=(10, 3.2), layout="constrained")
    _limit = np.percentile(ae_scores[calibrate], ae_percentile.value)
    for _code, _ax in enumerate(_fig.subplots(1, 3, sharey=True)):
        _load = data["load_type"].to_numpy() == _code
        _boxes = _ax.boxplot([ae_scores[_load & healthy_test], ae_scores[_load & damaged_test]],
                             patch_artist=True, widths=0.5, medianprops={"color": "black"})
        for _box, _color in zip(_boxes["boxes"], ["#a6cee3", "#f7b78a"]):
            _box.set_facecolor(_color)
        _ax.axhline(_limit, color="#24374b", ls=":", label=f"{ae_percentile.value:g}% calibration limit")
        _ax.set_xticks([1, 2], ["Healthy", "Damaged"])
        _ax.set_title(("Cyclist", "Runner", "Wind")[_code])
    _fig.axes[0].set_ylabel("Relative RMS error")
    _fig.axes[0].legend(fontsize=8)
    mo.vstack([_fig, mo.md("🟨 **One threshold for three loads.** Which load has the largest healthy error? "
                           "Where do the healthy and damaged distributions overlap most?")])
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


@app.function(hide_code=True)
async def project_embeddings(values, n_neighbors):
    if in_browser:
        from js import Object
        from pyodide.code import run_js
        from pyodide.ffi import create_proxy, to_js

        # umap-js runs in the notebook's worker and needs no Numba/LLVM build.
        module = await run_js("import('https://cdn.jsdelivr.net/npm/umap-js@1.4.0/+esm')")
        random = create_proxy(np.random.default_rng(42).random)
        try:
            options = to_js({"nNeighbors": n_neighbors, "nComponents": 2, "minDist": 0.1,
                             "random": random}, dict_converter=Object.fromEntries)
            points = module.UMAP.new(options).fit(to_js(values.tolist()))
            return np.asarray(points.to_py())
        finally:
            random.destroy()

    from umap import UMAP

    return UMAP(n_components=2, n_neighbors=n_neighbors, min_dist=0.1,
                random_state=42, n_jobs=1).fit_transform(values)


@app.cell(hide_code=True)
async def _(embeddings, healthy_test, neighbors, rec):
    import plotly.graph_objects as go
    from sklearn.cluster import KMeans

    test_ids = rec[healthy_test]
    _standard = StandardScaler().fit_transform(embeddings[healthy_test])
    xy = await project_embeddings(_standard, neighbors.value)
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


@app.cell(hide_code=True)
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


@app.cell(hide_code=True)
def _(healthy_test, representatives, signals, test_ids):
    _fig = Figure(figsize=(10, 5), layout="constrained")
    _test = signals[healthy_test]
    for _c, (_ax, _row) in enumerate(zip(_fig.subplots(3, 1, sharex=True), representatives)):
        _ax.plot(time_grid(128), _test[_row].T, lw=0.6)
        _ax.set_ylabel("Accel. (m/s²)")
        _ax.set_title(f"Cluster {_c + 1} · #{test_ids[_row]}", fontsize=10)
    _fig.axes[-1].set_xlabel("Time (s)")
    load_names = ("Cyclist", "Runner", "Wind")
    naming = mo.ui.dictionary({
        str(i): mo.ui.dropdown(["Unassigned", *load_names], value="Unassigned", label=f"Cluster {i + 1}")
        for i in range(3)
    })
    mo.vstack([_fig, mo.md("Which trace shows repeated footfalls? Which stays irregular for all eight seconds? "
                           "Name all three clusters, then check your guesses. You can use a name more than once."), naming])
    return load_names, naming


@app.cell(hide_code=True)
def _(naming):
    reveal_labels = mo.ui.checkbox(label="Reveal simulator labels", disabled="Unassigned" in naming.value.values())
    reveal_labels
    return (reveal_labels,)


@app.cell(hide_code=True)
def _(cluster_ids, data, healthy_test, load_names, naming, reveal_labels):
    mo.stop(not reveal_labels.value or "Unassigned" in naming.value.values())
    _actual = data.loc[healthy_test, "load_type"].to_numpy(dtype=int)
    _counts = np.zeros((3, len(load_names)), dtype=int)
    np.add.at(_counts, (cluster_ids, _actual), 1)
    _guesses = [naming.value[str(i)] for i in range(3)]
    _matches = _counts[np.arange(3), [load_names.index(name) for name in _guesses]]
    _correct = _matches.sum()
    _best = _counts.max(axis=1).sum()
    _rows = ["| Cluster | Your guess | Cyclist | Runner | Wind | Matched |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for _i, (_guess, _row, _hits) in enumerate(zip(_guesses, _counts, _matches)):
        _rows.append(f"| {_i + 1} | {_guess} | {_row[0]} | {_row[1]} | {_row[2]} | {_hits}/{_row.sum()} |")
    _tip = ("Your choices give the highest possible score for these clusters." if _correct == _best else
            f"Choosing the most frequent load in each row would match **{_best}** recordings.")
    mo.vstack([mo.md(f"**{_correct} of {len(_actual)} healthy test recordings matched ({_correct / len(_actual):.1%}).** "
                     f"{_tip} Each row counts the simulated loads in one cluster."),
               mo.md("\n".join(_rows))])
    return


@app.cell(hide_code=True)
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


@app.function(hide_code=True)
def bridge_player(payload):
    """Animate only in the browser so scrubbing never triggers a simulation."""
    import json

    html = """
    <!doctype html>
    <html lang="en"><meta charset="utf-8">
    <style>
      * { box-sizing:border-box }
      body { margin:0; color:#e4f2f6; background:#0e2638; border-radius:14px;
             font:14px/1.35 system-ui,sans-serif; font-variant-numeric:tabular-nums }
      header,footer,.readings { display:flex; align-items:center; gap:10px; padding:12px 16px }
      header,.readings { justify-content:space-between; flex-wrap:wrap }
      header { border-bottom:1px solid #28465a }
      footer { background:#173347; border-radius:0 0 14px 14px }
      button,select { font:inherit; font-weight:600; color:inherit; background:#24465b;
                      border:1px solid #497184; border-radius:7px; padding:6px 10px; cursor:pointer }
      button:hover,select:hover { border-color:#83e5d4 }
      #play { color:#102d38; background:#80e7d0; width:76px; border:none }
      input { accent-color:#80e7d0; cursor:pointer }
      input[type=range] { flex:1; min-width:35px }
      canvas { display:block; width:100% }
      .readings { font-size:13px; padding-top:4px }
      #s1 { color:#7dd5ff }
      #s2 { color:#ffc489 }
      #measure { color:#ffdf89 }
      output { white-space:nowrap; min-width:56px; text-align:right }
      @media (max-width:480px) {
        header,footer,.readings { padding:9px; gap:6px; font-size:12px }
        #play { width:56px }
        button,select { padding:6px }
      }
    </style>
    <header>
      <strong id="title"></strong>
      <label id="nodesLabel"><input id="nodes" type="checkbox"> Show interior nodes</label>
      <select aria-label="Replay load" id="load" hidden></select>
    </header>
    <canvas id="deck" role="img"></canvas>
    <div class="readings"><span id="s1"></span><span id="s2"></span><span id="measure"></span></div>
    <footer>
      <button id="play">Play</button>
      <input id="timeline" type="range" min="0" step="1">
      <output id="time"></output>
      <select aria-label="Replay speed" id="speed" hidden>
        <option value="0.125">⅛×</option><option value="0.25">¼×</option>
        <option value="0.5" selected>½×</option><option value="1">1×</option>
      </select>
    </footer>
    <script>
    const data = __BRIDGE_DATA__;
    const el = id => document.getElementById(id);
    const canvas = el("deck"), ctx = canvas.getContext("2d");
    const slider = el("timeline"), load = el("load"), speed = el("speed");
    const replay = Boolean(data.cases);
    const colors = ["#7dd5ff", "#ffc489"];
    const height = replay ? 309 : 204;
    const center = 98;
    let width, record, tracePeak, frame, lastTick, animation;
    let playing = false;
    const x = metres => 26 + (width - 52) * metres / 12;
    const line = (points, color, size = 1) => {
        ctx.beginPath();
        for (const [px, py] of points) ctx.lineTo(px, py);
        ctx.strokeStyle = color;
        ctx.lineWidth = size;
        ctx.stroke();
    };
    function dot(px, py, radius, color) {
        ctx.beginPath();
        ctx.arc(px, py, radius, 0, Math.PI * 2);
        ctx.fillStyle = color;
        ctx.fill();
    }
    function text(label, px, py, color = "#bed2dd") {
        ctx.fillStyle = color;
        ctx.fillText(label, px, py);
    }
    function traces(index) {
        const cursor = 26 + (width - 52) * index / slider.max;
        line([[0, 192], [width, 192]], "#28465a");
        record.signals.forEach((samples, i) => {
            const baseline = 219 + 40 * i;
            const y = value => baseline - 18 * value / tracePeak;
            line([[26, baseline], [width - 26, baseline]], "#36546a");
            line(samples.map((v, j) => [26 + (width - 52) * j / slider.max, y(v)]), colors[i]);
            dot(cursor, y(samples[index]), 3, colors[i]);
        });
        line([[cursor, 198], [cursor, 280]], "#ffffffbb");
        for (let second = 0; second <= 8; second += 2) {
            text(second + " s", 26 + (width - 52) * second / 8, 297);
        }
    }
    function draw() {
        const index = Math.round(frame);
        slider.value = index;
        ctx.clearRect(0, 0, width, height);
        ctx.font = "12px system-ui";
        ctx.textAlign = "center";
        for (let m = 0; m <= 12; m++) {
            line([[x(m), 12], [x(m), 162]], "#203e52");
            if (m % 2 === 0) text(m + " m", x(m), 180);
        }
        line([[x(0), center], [x(12), center]], "#56778a");
        for (const end of [x(0), x(12)]) {
            line([[end - 11, 117], [end, center], [end + 11, 117], [end - 11, 117]], "#a3c4d2", 2);
            line([[end - 15, 121], [end + 15, 121]], "#a3c4d2", 2);
        }
        const phase = Math.cos(index * Math.PI / 180);
        const points = replay ? data.shapes[0] : data.shape;
        // Reconstruct physical displacement from the retained modes at this instant.
        const y = j => replay
            ? center + 40 * data.shapes.reduce((sum, shape, k) =>
                sum + shape[j] * record.motion[k][index], 0) / record.peak
            : center - 56 * points[j] * phase;
        const deck = points.map((_, j) => [x(12 * j / (points.length - 1)), y(j)]);
        if (!replay) {
            ctx.setLineDash([4, 4]);
            for (const sign of [-1, 1]) {
                line(points.map((v, j) => [deck[j][0], center + sign * 56 * v]), "#638fa0");
            }
            ctx.setLineDash([]);
        }
        line(deck, "#206c70", 9);
        line(deck, "#82e8ce", 4);
        if (data.damage) {
            line(deck.filter(([px]) => px >= x(4) && px <= x(6)), "#ff876b", 5);
            text(data.damage + "% loss", x(5), 156, "#ffaf98");
        }
        if (el("nodes").checked) {
            for (let n = 1; n < data.mode; n++) {
                const px = x(12 * n / data.mode);
                line([[px, 30], [px, 158]], "#ffdf89");
                text((12 * n / data.mode).toFixed(2) + " m", px, 23, "#ffdf89");
            }
        }
        data.sensors.forEach((pos, i) => {
            const py = y(Math.round(pos * (points.length - 1) / 12));
            const samePosition = data.sensors[0] === data.sensors[1];
            const px = x(pos) + (samePosition ? (i === 0 ? -10 : 10) : 0);
            dot(px, py, 11, "#0e2638");
            dot(px, py, 9, colors[i]);
            text(String(i + 1), px, py + 4, "#0e2638");
            const value = replay ? record.signals[i][index].toFixed(3) + " m/s²"
                                 : Math.round(100 * Math.abs(data.peaks[i])) + "% of peak";
            const label = "S" + (i + 1) + " · " + pos + " m · " + value;
            const reading = el("s" + (i + 1));
            if (reading.textContent !== label) reading.textContent = label;
        });
        if (replay) {
            let force = 0;
            for (const point of record.forces) {
                const pos = point.x[index], value = point.y[index];
                if (pos < 0 || pos > 12 || !value) continue;
                force += value;
                const px = x(pos), direction = Math.sign(value);
                const tip = y(Math.round(pos * (points.length - 1) / 12)) - 13 * direction;
                line([[px, tip - 35 * direction], [px, tip]], "#ffdf89", 3);
                line([[px-6, tip-9*direction], [px, tip], [px+6, tip-9*direction]], "#ffdf89", 3);
            }
            el("measure").textContent = "Load " + Math.round(force) + " N";
            el("time").value = (index / data.rate).toFixed(3) + " s";
            traces(index);
        } else {
            el("time").value = index + "°";
        }
    }
    function tick(now) {
        // The first animation timestamp can precede the Play click.
        const elapsed = Math.max(0, Math.min(now - lastTick, 100)) / 1000;
        lastTick = now;
        frame += elapsed * (replay ? data.rate * Number(speed.value) : 120);
        if (frame > slider.max) frame = 0;
        draw();
        animation = requestAnimationFrame(tick);
    }
    function play(active) {
        if (active === playing) return;
        playing = active;
        el("play").textContent = playing ? "Pause" : "Play";
        if (playing) {
            lastTick = performance.now();
            animation = requestAnimationFrame(tick);
        } else {
            cancelAnimationFrame(animation);
        }
    }
    function chooseLoad() {
        record = data.cases[load.value];
        tracePeak = Math.max(...record.signals.flat().map(Math.abs));
        slider.max = record.signals[0].length - 1;
    }
    el("play").onclick = () => play(!playing);
    slider.oninput = () => { play(false); frame = Number(slider.value); draw(); };
    slider.setAttribute("aria-label", replay ? "Recording sample" : "Mode phase in degrees");
    el("nodes").onchange = draw;
    el("nodesLabel").hidden = replay;
    load.hidden = speed.hidden = !replay;
    if (replay) {
        el("title").textContent = "Crossing replay · " + data.rate + " Hz";
        canvas.setAttribute("aria-label", "Magnified deck motion, point forces and acceleration at both sensors");
        canvas.onpointermove = event => {
            canvas.style.cursor = event.offsetY > 192 ? "crosshair" : "default";
        };
        canvas.onclick = event => {
            if (event.offsetY <= 192) return;
            play(false);
            const fraction = (event.offsetX - 26) / (width - 52);
            frame = Math.max(0, Math.min(Number(slider.max), Math.round(fraction * slider.max)));
            draw();
        };
        for (const name of Object.keys(data.cases)) load.add(new Option(name));
        load.onchange = () => { chooseLoad(); draw(); };
        frame = data.rate;
    } else {
        el("title").textContent = "Mode " + data.mode + " · " + data.frequency.toFixed(2) + " Hz";
        canvas.setAttribute("aria-label", "Normalized bending shape with both sensor positions");
        el("measure").textContent = "Slow motion · 3 s/cycle";
        slider.max = 360;
        frame = 0;
    }
    function resize() {
        width = canvas.clientWidth;
        const scale = window.devicePixelRatio || 1;
        canvas.width = width * scale;
        canvas.height = height * scale;
        canvas.style.height = height + "px";
        ctx.setTransform(scale, 0, 0, scale, 0, 0);
        draw();
    }
    if (replay) chooseLoad();
    resize();
    window.addEventListener("resize", resize);
    play(!replay && !matchMedia("(prefers-reduced-motion: reduce)").matches);
    </script></html>
    """
    return mo.iframe(html.replace("__BRIDGE_DATA__", json.dumps(payload, allow_nan=False)),
                     height="475px" if "cases" in payload else "355px")


@app.function(hide_code=True)
def crossing_illustrations():
    """Keep the session illustrations available when Molab opens this single file."""
    bicycle = (
        "data:image/webp;base64,"
        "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"
        "dOHgCj+WEuDXAAAA"
    )
    runner = (
        "data:image/webp;base64,"
        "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"
        "6AAAAA=="
    )
    return mo.hstack([
        mo.image(bicycle, alt="Cyclist on the bridge above two deck sensors", width="100%"),
        mo.image(runner, alt="Runner crossing the same instrumented bridge", width="100%"),
    ], widths="equal", gap=0.75)


if __name__ == "__main__":
    app.run()
