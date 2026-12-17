# /// script
# requires-python = ">=3.11,<3.15"
# dependencies = [
#     "marimo>=0.26.1,<0.27",
#     "numpy>=1.26",
#     "matplotlib>=3.8",
#     "scikit-learn>=1.5",
# ]
# ///

import marimo

__generated_with = "0.26.1"
app = marimo.App(width="medium", app_title="Bridge-1D · Who crossed the bridge?")

with app.setup:
    import io
    import sys
    import warnings
    from pathlib import Path

    import marimo as mo
    import numpy as np
    from matplotlib.figure import Figure
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import confusion_matrix
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    names = ("Cyclist", "Runner", "Wind")
    colors = ("#00796f", "#c55220", "#5554ad")
    train = np.arange(3000)
    test = np.arange(3000, 4000)
    changed = np.arange(4000, 4500)
    sweep_widths = np.array([1, 2, 4, 6, 8, 12, 16, 24, 32, 64, 128])


@app.cell(hide_code=True)
def _():
    mo.vstack([
        mo.Html('<div style="font:700 12px system-ui;letter-spacing:.14em;color:#0d9488">AI FOR SHM　 /　 EXPLORATION 01　 /　 BRIDGE-1D</div>'),
        mo.md("""
        # Who crossed the bridge?

        A **cyclist**, a **runner**, or just the **wind**? You get four seconds of vibration
        from a 12 m footbridge. Can a classifier still identify the load if the recorder starts late?

        First, change the timing. Then give the same model a different view of the signal.
        Finally, train wider neural networks and look for **double descent**.
        """),
    ])
    return


@app.cell(hide_code=True)
async def _():
    # The companion script computes these summaries from the original Zarr cache.
    _file = "bridge_1d.npz"
    _url = "https://raw.githubusercontent.com/YacineBelHadj/AI-for-SHM/bridge-1d/exploration/" + _file
    archive = None
    if sys.platform == "emscripten":
        from pyodide.http import pyfetch as _fetch
        from pyodide.ffi import JsException as _JsException

        try:
            _response = await _fetch(_url)
            if _response.ok:
                archive = await _response.bytes()
        except (OSError, _JsException):
            pass  # An uploaded notebook can also use its companion file directly.
    else:
        _local = Path(__file__).resolve().with_name(_file)
        if _local.is_file():
            archive = _local.read_bytes()
        else:
            from urllib.request import urlopen as _urlopen

            try:
                with _urlopen(_url, timeout=20) as _response:
                    archive = _response.read()
            except OSError:
                pass

    upload = mo.ui.file(filetypes=[".npz"], label="Choose bridge_1d.npz")
    mo.vstack([mo.md("**Load the companion data.** Select `bridge_1d.npz` from the exploration folder."), upload]) if archive is None else None
    return archive, upload


@app.cell(hide_code=True)
def _(archive, upload):
    _archive = archive if archive is not None else upload.contents()
    mo.stop(_archive is None)
    with np.load(io.BytesIO(_archive), allow_pickle=False) as _data:
        means, strengths = _data["mean"], _data["rms"]
        labels, examples = _data["labels"].astype(int), _data["examples"]
        assert means.shape == strengths.shape == (4500, 2, 32)
        assert np.array_equal(_data["loss"] > 0, np.arange(4500) >= 4000)
        assert np.array_equal(np.bincount(labels), [1500] * 3)
    return examples, labels, means, strengths


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 1　Move the recording window

    The highlighted four seconds go to the classifier. Both sensors start together,
    but each recording gets its own random delay. Try **0 s** for a synchronized start,
    then **4 s** for the widest range. Each row has its own vertical scale.
    """)
    return


@app.cell(hide_code=True)
def _():
    delay = mo.ui.slider(0, 4, step=0.25, value=4, debounce=True, show_value=True,
                         label="Maximum delay (s)")
    sensors = mo.ui.dropdown({"Both sensors": [0, 1], "3 m": [0], "6 m": [1]},
                             value="Both sensors", label="Use")
    example_set = mo.ui.slider(1, 4, value=1, show_value=True, label="Example set")
    mo.hstack([delay, sensors, example_set], justify="start", gap=1.5, wrap=True)
    return delay, example_set, sensors


@app.cell
def _(delay, labels):
    # A quarter of a second contains 32 samples. One offset per recording.
    starts = np.random.default_rng(42).integers(0, round(delay.value * 4) + 1, len(labels))
    return (starts,)


@app.cell(hide_code=True)
def _(example_set, examples, sensors, starts):
    _fig = Figure(figsize=(9, 4.65), layout="constrained", facecolor="#f8fafc")
    _axes = _fig.subplots(3, 1, sharex=True)
    for _i, _ax in enumerate(_axes):
        _row = 3 * (example_set.value - 1) + _i
        _t0 = starts[_row] / 4
        _color = colors[_i]
        _ax.set_facecolor("#f8fafc")
        _ax.axvspan(_t0, _t0 + 4, color=_color, alpha=.12, lw=0)
        for _s in sensors.value:
            _ax.plot(np.arange(1024) / 128, examples[_row, _s], lw=.9,
                     color=_color if _s == sensors.value[0] else "#334155",
                     alpha=.94 if _s == sensors.value[0] else .63)
        _ax.set_title(f"{names[_i]}   /   #{_row + 1}", loc="left", fontsize=11,
                      fontweight="bold", color=_color)
        _ax.set_title(f"{_t0:.2f} – {_t0 + 4:.2f} s", loc="right", fontsize=10, color="#475569")
        _ax.spines[:].set_visible(False)
        _ax.tick_params(length=0, colors="#475569", labelsize=9)
        _ax.set_xlim(0, 8)
    _axes[1].set_ylabel("Acceleration (m/s²)", color="#334155")
    _axes[-1].set_xlabel("Time from trigger (s)", color="#334155")
    _legend = "Color shows the 3 m sensor and gray shows the 6 m sensor." if len(sensors.value) == 2 else f"Showing the {sensors.selected_key} sensor."
    mo.vstack([_fig, mo.md(f"*{_legend}*  Which late clips contain mostly the vibration after a crossing?")])
    return


@app.cell(hide_code=True)
def _():
    mo.accordion({"Where do these 4,500 recordings come from?": mo.md("""
    We use the [AI for SHM bridge simulation](https://github.com/YacineBelHadj/AI-for-SHM/blob/e5a37e56b31c8d68a394ed8041d29044d7ebdbc9/notebooks/bridge_monitoring_ae.ipynb).
    DynaResp simulates eight seconds at 128 Hz at 3 m and 6 m. The 12 waveforms above are full
    recordings. For all 4,500 trials we keep the signed mean and root mean square (RMS)
    acceleration of each quarter-second block. The random crop is an extra experiment here.

    | Recording IDs | Use | Bridge condition |
    |---|---|---|
    | 1–3,000 | Fit the linear models | Healthy |
    | 3,001–4,000 | Compare predictions | Healthy |
    | 4,001–4,500 | Test a change in conditions | 30% stiffness loss from 4 to 6 m |

    Labels cycle in order. **Recording number would give away the answer.** Only acceleration
    features enter the models. They never receive IDs, mass, speed, temperature or damage status.
    """)})
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 2　Can a linear classifier handle a late start?

    A quarter-second block contains 32 acceleration samples. The **signed mean** lets
    positive and negative motion cancel. **RMS** measures vibration strength regardless of sign.
    We divide both by the overall RMS of the selected clip so loudness alone cannot decide the class.

    Each model uses logistic regression and 16 values per sensor. The first always starts at
    zero. The other two see exactly the same delayed windows.
        The metric is **load classification accuracy** on 1,000 unseen healthy recordings.
    """)
    return


@app.function
def clip_features(means, strengths, starts, channels):
    """Select a 4 s crop without wrapping or padding either sensor."""
    index = starts[:, None, None] + np.arange(16)
    signed, rms = [
        np.take_along_axis(blocks[:, channels], index, axis=2)
        for blocks in (means, strengths)
    ]
    scale = np.sqrt(np.mean(rms**2, axis=(1, 2), keepdims=True))
    return tuple((x / np.maximum(scale, 1e-10)).reshape(len(x), -1) for x in (signed, rms))


@app.cell
def _(means, sensors, starts, strengths):
    aligned, _ = clip_features(means, strengths, np.zeros_like(starts), sensors.value)
    delayed, energy = clip_features(means, strengths, starts, sensors.value)
    return aligned, delayed, energy


@app.cell
def _(aligned, delayed, energy, labels):
    predictions = {}
    for _name, _features in [
        ("Aligned · mean", aligned), ("Delayed · mean", delayed), ("Delayed · RMS", energy)
    ]:
        _scaler = StandardScaler().fit(_features[train])
        _x = _scaler.transform(_features)
        _model = LogisticRegression(max_iter=1000).fit(_x[train], labels[train])
        predictions[_name] = _model.predict(_x)
    return (predictions,)


@app.cell(hide_code=True)
def _(labels, predictions):
    _scores = np.array([
        [np.mean(p[rows] == labels[rows]) for rows in (test, changed)]
        for p in predictions.values()
    ])
    _rows = ""
    for _name, (_healthy, _damage), _color in zip(predictions, _scores, colors):
        _rows += f"""
        <div style="display:grid;grid-template-columns:2fr 3fr 1fr;gap:12px;align-items:center;margin:15px 0;font-size:14px">
          <strong>{_name}</strong>
          <div style="background:#e2e8f0;border-radius:4px;position:relative">
            <div style="background:{_color};border-radius:4px;height:24px;width:{100*_healthy}%"></div>
            <div style="position:absolute;top:-3px;bottom:-3px;left:33.333%;border-left:2px dashed #64748b"></div>
          </div>
          <strong style="text-align:right;font-size:17px;font-variant-numeric:tabular-nums">{_healthy:.1%}</strong>
        </div>"""
    _bars = mo.Html(f"""<div style="padding:18px 22px 10px;background:#f8fafc;color:#183446;border:1px solid #dce5ed;border-radius:12px">
        <div style="font:700 12px system-ui;letter-spacing:.07em">ACCURACY　 /　 1,000 HEALTHY TEST CLIPS</div>
        {_rows}<p style="font-size:12px;color:#475569">Dashed line　·　Uniform guessing (33.3%)</p></div>""")
    _detail = "\n".join(f"| {k} | {h:.1%} | {d:.1%} | {(d-h)*100:+.1f} pp |"
                        for k, (h, d) in zip(predictions, _scores))
    _shift = mo.md(
        "The last 500 clips come from the same bridge after a stiffness change. "
        "We keep the classifiers fixed and still ask **which load was present**.\n\n"
        "| Input | Healthy | After damage | Change |\n|---|---:|---:|---:|\n" + _detail
        + "\n\nChanges are in percentage points. All 500 clips share one damage event."
    )
    mo.vstack([
        _bars,
        mo.md(f"Timing changed accuracy by **{100*(_scores[1,0]-_scores[0,0]):+.1f} percentage points**. "
              f"Switching the delayed clips from mean to RMS changed it by **{100*(_scores[2,0]-_scores[1,0]):+.1f} points**."),
        mo.accordion({"Do the models still work after damage?": _shift}),
    ])
    return


@app.cell(hide_code=True)
def _(predictions):
    inspect_model = mo.ui.radio(list(predictions), value="Delayed · RMS", inline=True,
                                label="Inspect errors")
    inspect_model
    return (inspect_model,)


@app.cell(hide_code=True)
def _(inspect_model, labels, predictions):
    _cm = confusion_matrix(labels[test], predictions[inspect_model.value][test], labels=[0, 1, 2])
    _lines = "\n".join(f"| **{name}** | {a} | {b} | {c} |" for name, (a,b,c) in zip(names, _cm))
    _wrong = _cm.copy()
    np.fill_diagonal(_wrong, 0)
    _i, _j = np.unravel_index(_wrong.argmax(), _wrong.shape)
    _message = (f"The most frequent mistake was **{names[_i].lower()} → {names[_j].lower()}** "
                f"({_wrong[_i,_j]} clips)." if _wrong.sum() else "Every healthy test clip was classified correctly.")
    mo.md("| Actual ↓ / Predicted → | Cyclist | Runner | Wind |\n|---|---:|---:|---:|\n"
          + _lines + "\n\n" + _message + " Try a single sensor and check which class changes most.")
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ## 3　Does a wider network generalize better?

    A one-hidden-layer network can learn nonlinear patterns. It can also **memorize a wrong label**.
    Train it on a fixed set of 180 healthy recordings, 60 of each load. Make some training labels
    wrong on purpose. Each seed reuses the same wrong labels at every width and for a fresh
        logistic regression comparison. The 1,000 test labels stay clean.

    **Predict the curve.** Test error sometimes falls, rises near the point where a model fits
    the entire training set, then falls again. This is called **double descent**.
    Look for that pattern in these data. A smooth decline or a flat curve is also possible.
    """)
    return


@app.cell(hide_code=True)
def _():
    sweep_input = mo.ui.radio(["Signed mean", "RMS"], value="Signed mean",
                              inline=True, label="Delayed clips")
    noise = mo.ui.slider(0, 40, step=5, value=20, show_value=True,
                         label="Wrong training labels (%)")
    repeats = mo.ui.slider(1, 5, value=2, show_value=True, label="Seeds")
    steps = mo.ui.dropdown({"Quick · 150": 150, "Standard · 400": 400, "Long · 1,500": 1500},
                           value="Quick · 150", label="Adam steps")
    run_sweep = mo.ui.run_button(label="Run width sweep")
    mo.vstack([
        mo.hstack([sweep_input, noise], justify="start", gap=1.5, wrap=True),
        mo.hstack([repeats, steps, run_sweep], justify="start", gap=1.5, wrap=True),
        mo.md("*The sweep uses your delay and sensor settings from section 1. Start with Quick in a browser.*"),
    ])
    return noise, repeats, run_sweep, steps, sweep_input


@app.function
def noisy_targets(clean, fraction, seed):
    """Change an exact number of labels. Reuse the same mistakes at every width."""
    rng = np.random.default_rng(seed)
    noisy = clean.copy()
    rows = rng.permutation(len(clean))[:round(fraction * len(clean))]
    noisy[rows] = (noisy[rows] + rng.integers(1, 3, size=len(rows))) % 3
    return noisy


@app.function
def width_experiment(features, labels, fraction, seeds, steps, progress=None):
    """Fit the same sample at each width with full-batch Adam and no weight decay."""
    rng = np.random.default_rng(17)
    chosen = np.concatenate([
        rng.choice(train[labels[train] == load], 60, replace=False) for load in range(3)
    ])
    scaler = StandardScaler().fit(features[chosen])
    x_fit, x_test = scaler.transform(features[chosen]), scaler.transform(features[test])
    widths = sweep_widths
    # Input weights + hidden biases + output weights + three output biases.
    params = (x_fit.shape[1] + 1) * widths + (widths + 1) * 3
    errors = np.empty((len(widths), seeds, 2))
    linear_errors = []
    for seed in range(seeds):
        target = noisy_targets(labels[chosen], fraction, seed)
        linear = LogisticRegression(max_iter=1000).fit(x_fit, target)
        linear_errors.append(np.mean(linear.predict(x_test) != labels[test]))
        for i, width in enumerate(widths):
            model = MLPClassifier(
                hidden_layer_sizes=(int(width),), activation="relu", solver="adam",
                learning_rate_init=0.01, batch_size=len(chosen), shuffle=False,
                alpha=0, random_state=seed, max_iter=steps, n_iter_no_change=steps + 1,
            )
            # Hitting the fixed optimization budget is expected, especially at small widths.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                model.fit(x_fit, target)
            errors[i, seed] = (
                np.mean(model.predict(x_fit) != target),
                np.mean(model.predict(x_test) != labels[test]),
            )
            if progress is not None:
                progress.update()
    return widths, params, errors, np.mean(linear_errors)


@app.cell(hide_code=True)
def _(delayed, energy, labels, noise, repeats, run_sweep, steps, sweep_input):
    mo.stop(not run_sweep.value, mo.md("Select **Run width sweep** to train 11 networks per seed and draw the error curves."))
    _features = delayed if sweep_input.value == "Signed mean" else energy
    with mo.status.progress_bar(total=len(sweep_widths) * repeats.value, title="Training the networks",
                                remove_on_exit=True) as _bar:
        widths, params, errors, linear_error = width_experiment(
            _features, labels, noise.value / 100, repeats.value, steps.value, progress=_bar
        )
    return errors, linear_error, params, widths


@app.cell(hide_code=True)
def _(errors, linear_error, noise, params, repeats, steps, widths):
    _avg = errors.mean(axis=1)
    _train_error, _test_error = _avg.T
    _fits = np.flatnonzero(_train_error == 0)
    _fig = Figure(figsize=(9, 4.7), layout="constrained", facecolor="#f8fafc")
    _ax = _fig.subplots()
    _ax.set_facecolor("#f8fafc")
    _ax.spines[:].set_visible(False)
    _ax.tick_params(colors="#475569", length=0)
    _ax.grid(axis="y", color="#dce4ec", lw=.8)
    for _i, (_name, _color) in enumerate(zip(("Train", "Test"), colors)):
        _values = errors[:, :, _i] * 100
        if repeats.value > 1:
            _ax.fill_between(params, _values.min(axis=1), _values.max(axis=1), color=_color, alpha=.12)
        _ax.plot(params, _avg[:, _i] * 100, "o-", color=_color, lw=2.3, label=_name, ms=5)
    _ax.axhline(100 * linear_error, color=colors[2], linestyle="--", label="Logistic regression")
    if _fits.size:
        _at = _fits[0]
        _ax.axvline(params[_at], color="#475569", ls=":", lw=1.6, label="First exact fit")
        _fit_note = (f"The first width with zero training errors across all seeds is **{widths[_at]}** "
                     f"({params[_at]:,} parameters). Test error there is **{_test_error[_at]:.1%}**.")
    else:
        _fit_note = "No tested width reached zero training error across all seeds."
    _ax.set_xscale("log")
    _ax.set_xticks(params, [f"{n:,}" for n in params], rotation=40)
    _ax.set_ylim(-1.5, max(errors.max(), linear_error) * 100 + 6)
    _ax.set_xlabel("Trainable parameters (log scale)", color="#334155")
    _ax.set_ylabel("Misclassified clips (%)", color="#334155")
    _ax.legend(loc="lower center", bbox_to_anchor=(.5, 1.01), ncol=4, frameon=False,
               labelcolor="#334155", fontsize=9)
    _rows = "\n".join(f"| {w} | {n:,} | {tr:.1%} | {te:.1%} |"
                      for w,n,(tr,te) in zip(widths, params, _avg))
    _table = mo.md("| Hidden units | Parameters | Train error | Test error |\n|---:|---:|---:|---:|\n" + _rows)
    _band = " Shading spans the smallest and largest errors across seeds." if repeats.value > 1 else ""
    mo.vstack([
        _fig,
        mo.md(f"""{_fit_note}

        Logistic regression made **{linear_error:.1%}** test errors on average when trained on
        the same 180 clips with {round(180*noise.value/100)} incorrect labels.
        The widest network made **{_test_error[-1]:.1%}** test errors.{_band}

        **Try it again.** Set label noise to zero. Then repeat with RMS. Does the shape survive
        more seeds or a longer training budget? Each network gets {steps.value:,} Adam updates,
        so some may still be learning when training stops.
        """),
        mo.accordion({"Inspect the numbers": _table}),
    ])
    return


@app.cell(hide_code=True)
def _():
    mo.md("""
    ---

    **What can we conclude?** These are simulated loads on one bridge. A late crop can miss
    the crossing altogether. For a field study, keep new bridges and days aside for final
    evaluation after exploring settings here.

    Inspired by [Vincent’s MNIST-1D experiment](https://molab.marimo.io/notebooks/nb_Xx5QTDJevPJW5TsUo6Kbkn).
    The inputs here are the [AI for SHM bridge recordings](https://github.com/YacineBelHadj/AI-for-SHM).
    """)
    return


if __name__ == "__main__":
    app.run()
