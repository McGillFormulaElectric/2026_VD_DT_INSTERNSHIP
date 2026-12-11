import copy
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

# Path to the Lap Sim folder
LAPSIM_ROOT = Path(__file__).resolve().parents[3]   # folder that holds CarProperties.py
sys.path.insert(0, str(LAPSIM_ROOT))

from TrackMap import loadTrack
from CarProperties import MFE26
from Tire import Tire
from Acceleration import AccelSolver
from SkidPad import SkidPadSolver
from Autocross import solve
from Endurance import solve as endurance_solve

TIRE_DIR = LAPSIM_ROOT / "1. Data" / "Tire"
TRACK_DIR = LAPSIM_ROOT / "1. Data" / "Track"

car_base = MFE26()
tire_base = Tire(TIRE_DIR / "MF61_Parameters.mat", TIRE_DIR / "FZ_Reference.mat")   # correlated defaults in Tire.py
track_autocross = loadTrack(TRACK_DIR, "Michigan2026_Autocross")
track_endurance = loadTrack(TRACK_DIR, "Michigan2026_Endurance")

# event name: function that takes a car and a tire and returns the event time [s]
EVENTS = {
    "Accel":     lambda car, tire: AccelSolver().simulate(tire, car)["lap_time"],
    "Skidpad":   lambda car, tire: SkidPadSolver().simulate(tire, car)["lap_time"],
    "Autocross": lambda car, tire: solve(tire, car, track_autocross)["lap_time"],
    "Endurance": lambda car, tire: endurance_solve(tire, car, track_endurance)["total_time"],
}

# ── changes to test, edit these ───────────────────────────────
# (label, "car" or "tire", attribute, change in %), each one is run alone from the baseline
CHANGES = [
    ("MUX +5 %",                 "tire", "muxScale",      +5),   # longitudinal grip
    ("MUY +5 %",                 "tire", "muyScale",      +5),   # lateral grip
    ("ClA +5 %",                 "car",  "CLA",           +5),
    ("CdA -5 %",                 "car",  "CDA",           -5),
    ("Mass -5 %",                "car",  "mass_total",    -5),   # total mass with driver, removed from mass_no_driver
    ("CG height -5 %",           "car",  "CG_height",     -5),
]

def apply_change(car, tire, where, attr, pct):
    # applies one change in % to a copy of the car or tire
    f = 1 + pct / 100
    if attr == "mass_total":
        car.mass_no_driver -= car.mass_total * (1 - f)   # kg, driver and aero mass kept fixed
        return
    target = tire if where == "tire" else car
    setattr(target, attr, getattr(target, attr) * f)    # a tire scale rebuilds its grip table on set

# baseline
base = {name: run_event(car_base, tire_base) for name, run_event in EVENTS.items()}
print("baseline:")
for name, t in base.items():
    print(f"  {name:10s} {t:.3f} s")

# loop over changes, one run per event and change
dt = {name: np.zeros(len(CHANGES)) for name in EVENTS}   # s, change in event time vs baseline
for c, (label, where, attr, pct) in enumerate(CHANGES):
    car = copy.deepcopy(car_base)
    tire = copy.deepcopy(tire_base)
    apply_change(car, tire, where, attr, pct)
    for name, run_event in EVENTS.items():
        dt[name][c] = run_event(car, tire) - base[name]
    print(f"\rsensitivity: {(c + 1) / len(CHANGES) * 100:5.1f} %  ({c + 1}/{len(CHANGES)}, {label})", end="")
print()

# table, negative = faster
labels = [label for label, _, _, _ in CHANGES]
print(f"\nchange in event time vs baseline [s], negative = faster")
print(f"{'':24s}" + "".join(f"{name:>12s}" for name in EVENTS))
for c, label in enumerate(labels):
    print(f"{label:24s}" + "".join(f"{dt[name][c]:>+12.3f}" for name in EVENTS))

# plot: one page per event, vertical bars in the CHANGES order, MATLAB default colours
MATLAB_COLORS = ["#0072BD", "#D95319", "#EDB120", "#7E2F8E", "#77AC30", "#4DBEEE", "#A2142F"]
x = np.arange(len(CHANGES))
for name in EVENTS:
    gain = -dt[name] / base[name] * 100                # %, positive = faster
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.bar(x, gain, color=[MATLAB_COLORS[i % len(MATLAB_COLORS)] for i in x], edgecolor="k", linewidth=0.5, width=0.8)
    ax.axhline(0, color="k", linewidth=0.8)
    ax.set_xticks(x, labels, rotation=30, ha="right", fontsize=13)
    ax.tick_params(axis="y", labelsize=13)
    ax.set_ylabel("(%)", fontsize=14)
    ax.set_title(f"Relative Decrease in {name} Time From MFE26 Baseline", fontweight="bold", fontsize=14)
    plt.tight_layout()

plt.show()