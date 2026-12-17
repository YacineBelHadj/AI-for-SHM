"""Export the bridge notebook's cached accelerations for the 1D Molab exercise."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import zarr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Path to the 4,500-recording Zarr cache")
    parser.add_argument("--output", type=Path, default=Path(__file__).with_name("bridge_1d.npz"))
    args = parser.parse_args()

    cache = zarr.open_group(args.cache, mode="r")
    signals = cache["signal"][:]
    labels = cache["parameters/load_type"][:]
    loss = cache["parameters/stiffness_loss"][:]

    if signals.shape != (4500, 2, 1024) or signals.dtype != np.float32:
        parser.error("Expected 4,500 float32 recordings from two sensors with 1,024 samples each")
    if not np.isfinite(signals).all():
        parser.error("Accelerations contain missing or infinite values")
    if not np.array_equal(cache["time"][:], np.arange(1024) / 128):
        parser.error("Expected eight seconds sampled at 128 Hz, starting at zero")
    if not np.array_equal(labels, np.arange(4500) % 3):
        parser.error("Expected alternating cyclist (0), runner (1) and wind (2) recordings")
    expected_loss = np.zeros(4500, dtype=np.float32)
    expected_loss[4000:] = 0.30
    if not np.array_equal(loss, expected_loss):
        parser.error("Expected a healthy bridge until 30% stiffness loss begins at recording 4,001")

    # Each block spans 32 samples, or a quarter of a second at 128 Hz.
    blocks = signals.reshape(4500, 2, 32, 32)
    with np.errstate(over="raise", invalid="raise"):
        mean = blocks.mean(axis=-1)
        rms = np.sqrt(np.mean(blocks**2, axis=-1))

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent) as temp:
        archive = Path(temp) / "bridge_1d.npz"
        np.savez_compressed(
            archive, mean=mean, rms=rms, labels=labels.astype(np.uint8),
            loss=loss.astype(np.float32), examples=signals[:12],
        )
        archive.replace(args.output)
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
