"""Mover scan of one OTR on the real ATF2 machine: camera and target move as one unit.

Background frames with the target out, insert, scan the horizontal mover, back to
its start, scan the vertical mover, back to its start, extract. Positions are the
absolute set values [mm] of mOTR$:X/Y:WRITE:Position, np.linspace(start, stop, steps); each
is followed by mOTR$:X/Y:WRITE:Move = 1::

    /opt/FlightSimulator/.venv-tutorials/bin/python record_scan.py OTR2 \\
        --x -0.5 0.5 5 --y -0.3 0.3 5

writes OTR2_<yyyymmdd_hhmmss>.h5 in the current folder unless --out is given.

The file is written step by step, so a stopped scan keeps what was recorded.
Analysis: analyse_scan.py.
"""

import argparse
import sys
import time
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "multi-otr-emittance"))

from multi_otr_emittance.acquisition import ATF2ExtAdapter    # noqa: E402

FIRST_WAIT_S = 5.0           # after the first step of a scan
STEP_WAIT_S = 2.0            # after every further step


def write_frames(group, frames):
    images = np.stack([f.image for f in frames]).astype(np.uint16)
    group.create_dataset("images", data=images, chunks=(1,) + images.shape[1:],
                         compression="gzip", compression_opts=4, shuffle=True)
    group.create_dataset("time", data=np.array([f.time for f in frames], float))
    group.create_dataset("charge", data=np.array([f.charge for f in frames], float))


def scan(f, axis, prefix, positions, grab, shots):
    """Set each position, wait, record; the mover is set back to its start value in all cases.
    A move is <prefix>:WRITE:Position = value [mm], then <prefix>:WRITE:Move = 1."""
    from epics import PV
    pv, go = PV(f"{prefix}:WRITE:Position"), PV(f"{prefix}:WRITE:Move")

    def move(value):
        pv.put(float(value), wait=True)
        go.put(1)

    start = pv.get()
    if start is None:
        raise RuntimeError(f"cannot read {pv.pvname}")
    g = f.create_group(axis)
    g.attrs.update(pv=pv.pvname, start_mm=float(start), positions_mm=positions)
    try:
        for i, pos in enumerate(positions):
            print(f"{axis} = {pos:+.4f} mm ({i + 1}/{len(positions)})")
            move(pos)
            time.sleep(FIRST_WAIT_S if i == 0 else STEP_WAIT_S)
            frames = [next(grab) for _ in range(shots)]
            step = g.create_group(f"step_{i:03d}")
            step.attrs["position_mm"] = float(pos)
            write_frames(step, frames)
            f.flush()
    finally:
        print(f"{axis}: back to {start:+.4f} mm")
        move(start)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("screen", choices=["OTR0", "OTR1", "OTR2", "OTR3"])
    ap.add_argument("--x", nargs=3, type=float, required=True, metavar=("START", "STOP", "STEPS"),
                    help="horizontal mover positions [mm]")
    ap.add_argument("--y", nargs=3, type=float, required=True, metavar=("START", "STOP", "STEPS"),
                    help="vertical mover positions [mm]")
    ap.add_argument("--shots", type=int, default=10, help="beam frames per position")
    ap.add_argument("--background", type=int, default=5, help="background frames, target out")
    ap.add_argument("--out", help="HDF5 file, must not exist (default: <screen>_<timestamp>.h5)")
    args = ap.parse_args()
    out = args.out or f"{args.screen}_{time.strftime('%Y%m%d_%H%M%S')}.h5"
    x_pos = np.linspace(args.x[0], args.x[1], int(args.x[2]))
    y_pos = np.linspace(args.y[0], args.y[1], int(args.y[2]))

    from machine_interfaces_atf2.InterfaceATF2_Ext import InterfaceATF2_Ext
    interface = InterfaceATF2_Ext()
    adapter = ATF2ExtAdapter(interface)
    screen = f"{args.screen}X"                                     # the interface's name, e.g. OTR2X
    base = interface.screen_pv_names[screen]                       # e.g. mOTR2
    grab = adapter._real_frames(screen)

    with h5py.File(out, "x") as f:
        f.attrs.update(screen=args.screen, created=time.strftime("%Y-%m-%d %H:%M:%S"),
                       ict_names=adapter.ict_names, first_wait_s=FIRST_WAIT_S, step_wait_s=STEP_WAIT_S)
        try:
            interface.extract_screen(screen)
            print(f"{args.background} background frames")
            write_frames(f.create_group("background"), [next(grab) for _ in range(args.background)])
            interface.insert_screen(screen)
            scan(f, "x", f"{base}:X", x_pos, grab, args.shots)
            scan(f, "y", f"{base}:Y", y_pos, grab, args.shots)
        finally:
            interface.extract_screen(screen)
    print(f"written: {out}")


if __name__ == "__main__":
    main()
