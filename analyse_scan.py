"""Calibration factors [µm/px] and camera tilt from a mover scan (record_scan.py).

Every beam frame minus the mean background is fitted with multi-otr-emittance's
2D Gaussian; the centroids (u, v) [px] of the frames with a successful fit are
fitted by straight lines in the mover position [mm]:

    x scan:  u = u0 + a·X,  v = v0 + c·X        y scan:  u = u0 + b·Y,  v = v0 + d·Y

The factors h, v [µm/px] make each 1 mm step 1000 µm long in the image:
(a·h)² + (c·v)² = (b·h)² + (d·v)² = 1000², solved for h², v². The tilts, in µm:
from the x scan atan(c·v / (a·h)), from the y scan atan(−b·h / (d·v)) [mrad].
A camera rotated by θ (counterclockwise in the image) gives θ in both; a difference
between them means non-orthogonal image or mover axes. Errors: the slopes are drawn
from their line-fit standard errors (Monte Carlo)::

    /opt/FlightSimulator/.venv-tutorials/bin/python analyse_scan.py OTR2_20261214_150949.h5
"""

import argparse
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "multi-otr-emittance"))

from multi_otr_emittance.imaging.fits import gauss2d, subtract_background    # noqa: E402


def centroids(f, axis, background):
    """Mover position and fitted centroid (u, v) [px] of every frame with a successful fit."""
    rows = []
    for name in sorted(f[axis]):
        step = f[axis][name]
        for raw in step["images"]:
            res = gauss2d(subtract_background(raw, background), 1.0, 1.0)
            if res["success"]:
                rows.append((step.attrs["position_mm"], res["x"], res["y"]))
    return np.array(rows).reshape(-1, 3)


def line(pos, val):
    """Slope and its standard error of val = c + slope·pos."""
    p, cov = np.polyfit(pos, val, 1, cov=True)
    return p[0], np.sqrt(cov[0, 0]), p


def calibration(a, b, c, d):
    """h, v [µm/px], tilt from the x scan, tilt from the y scan [mrad]; arrays of slopes [px/mm]."""
    det = a ** 2 * d ** 2 - b ** 2 * c ** 2
    h = np.sqrt(1e6 * (d ** 2 - c ** 2) / det)
    v = np.sqrt(1e6 * (a ** 2 - b ** 2) / det)
    return h, v, 1e3 * np.arctan(c * v / (a * h)), 1e3 * np.arctan(-b * h / (d * v))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("file")
    ap.add_argument("--plot", help="save the figure here instead of showing it")
    args = ap.parse_args()

    with h5py.File(args.file, "r") as f:
        screen = f.attrs["screen"]
        background = f["background/images"][()]
        data = {axis: centroids(f, axis, background) for axis in ("x", "y") if axis in f}
        frames = {axis: sum(len(f[axis][s]["images"]) for s in f[axis]) for axis in data}

    fig, axes = plt.subplots(2, 2, figsize=(10, 7), sharex="col", squeeze=False)
    slopes = {}
    for col, (axis, d) in enumerate(data.items()):
        print(f"{axis} scan: {len(d)} of {frames[axis]} frames fitted")
        for row, label in enumerate(("u", "v")):
            if len(np.unique(d[:, 0])) < 2:
                continue
            slope, err, p = line(d[:, 0], d[:, 1 + row])
            slopes[axis, label] = slope, err
            ax = axes[row, col]
            ax.plot(d[:, 0], d[:, 1 + row], ".", alpha=0.5)
            ax.plot(d[:, 0], np.polyval(p, d[:, 0]), "-", label=f"{slope:+.2f} ± {err:.2f} px/mm")
            ax.set(xlabel=f"{axis.upper()} mover [mm]", ylabel=f"{label} [px]")
            ax.legend()
    fig.suptitle(f"{screen}: {Path(args.file).name}")
    fig.tight_layout()

    if len(slopes) == 4:
        keys = [("x", "u"), ("y", "u"), ("x", "v"), ("y", "v")]                # a, b, c, d
        best = calibration(*(slopes[k][0] for k in keys))
        rng = np.random.default_rng(0)
        mc = calibration(*(rng.normal(*slopes[k], 10000) for k in keys))
        for name, unit, value, sample in zip(("horizontal", "vertical", "tilt from x scan", "tilt from y scan"),
                                             ("µm/px", "µm/px", "mrad", "mrad"), best, mc):
            print(f"{name:17s} {value:+9.4f} ± {np.nanstd(sample):.4f} {unit}")
    else:
        print("both scans with at least two positions are needed for the calibration")
    if args.plot:
        fig.savefig(args.plot, dpi=120)
    else:
        plt.show()


if __name__ == "__main__":
    main()
