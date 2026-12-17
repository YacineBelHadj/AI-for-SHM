"""Plots used in the bridge-monitoring lesson."""

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots


def load_explorer(xy, recordings, signals, time_s, sensor_x_m):
    """Overlay simulated crossing properties after the clusters have been interpreted."""
    figure = go.FigureWidget(make_subplots(
        rows=2, cols=2, row_heights=[0.6, 0.4], vertical_spacing=0.19,
        horizontal_spacing=0.18, specs=[[{}, {}], [{"colspan": 2}, None]],
        subplot_titles=("Crossing speed", "Load mass", "Raw acceleration"),
    ))
    rms = np.sqrt(np.mean(signals ** 2, axis=(1, 2)))
    clusters = recordings["cluster"].to_numpy()
    names = recordings["inferred_load"].to_numpy()
    masses = recordings["mass_kg"].to_numpy()
    speeds = recordings["speed_m_s"].to_numpy()
    # The simulator stores zeros for both crossing properties when the deck is empty.
    has_crossing = (masses > 0) & (speeds > 0)
    panels = ((speeds, "coloraxis"), (masses, "coloraxis2"))

    for cluster, symbol in zip(np.unique(clusters), ("circle", "triangle-up", "diamond")):
        members = np.flatnonzero(clusters == cluster)
        label = f"Cluster {cluster} · {names[members[0]]}"
        for subgroup, available in enumerate(np.unique(has_crossing[members])):
            rows = members[has_crossing[members] == available]
            details = np.column_stack((rows, masses[rows], speeds[rows], rms[rows]))
            hover = "Recording %{id}"
            if available:
                hover += " · Mass %{customdata[1]:.1f} kg · Speed %{customdata[2]:.2f} m/s"
            hover += " · RMS %{customdata[3]:.4g} m/s²"
            for column, (values, axis) in enumerate(panels, start=1):
                marker = dict(symbol=symbol, size=7, color="gray", opacity=0.75)
                if available:
                    marker.update(color=values[rows], coloraxis=axis)
                figure.add_trace(go.Scatter(
                    x=xy[rows, 0], y=xy[rows, 1], ids=recordings.index[rows].astype(str),
                    customdata=details, name=label, mode="markers", marker=marker,
                    legendgroup=label, showlegend=(column == 1 and subgroup == 0),
                    hovertemplate=hover,
                ), row=1, col=column)

    points = tuple(figure.data)
    for position in sensor_x_m:
        figure.add_trace(go.Scatter(x=time_s, mode="lines", name=f"Sensor at {position:g} m"),
                         row=2, col=1)
    waveforms = figure.data[len(points):]
    figure.update_layout(
        height=720, clickmode="event", template="plotly_white",
        coloraxis=dict(colorscale="Viridis", colorbar=dict(
            title="m/s", thickness=12, x=figure.layout.xaxis.domain[1], len=0.47, y=0.76,
        )),
        coloraxis2=dict(colorscale="Plasma", colorbar=dict(
            title="kg", thickness=12, x=1.01, len=0.47, y=0.76,
        )),
        legend=dict(orientation="h", y=-0.14),
    )
    figure.update_xaxes(title_text="UMAP 1", row=1)
    figure.update_yaxes(title_text="UMAP 2", row=1, col=1)
    figure.update_xaxes(matches="x", row=1, col=2)
    figure.update_yaxes(matches="y", showticklabels=False, row=1, col=2)
    figure.update_xaxes(title_text="Time (s)", row=2, col=1)
    figure.update_yaxes(title_text="Acceleration (m/s²)", row=2, col=1)

    def show_recording(row):
        with figure.batch_update():
            for trace, acceleration in zip(waveforms, signals[row]):
                trace.y = acceleration
            figure.layout.annotations[-1].text = (
                f"Recording {recordings.index[row]} · Cluster {clusters[row]} · {names[row]}"
                f" · RMS {rms[row]:.4g} m/s²"
            )
            figure.update_yaxes(autorange=True, row=2, col=1)

    def on_click(trace, selection, state):
        if selection.point_inds:
            row = int(trace.customdata[selection.point_inds[0]][0])
            show_recording(row)

    for trace in points:
        trace.on_click(on_click)
    show_recording(0)
    return figure
