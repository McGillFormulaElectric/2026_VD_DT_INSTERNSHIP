import copy
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

# Path to the Lap Sim folder
LAPSIM_ROOT = Path(__file__).resolve().parents[3]   # folder that holds CarProperties.py, change the number if this file moves
sys.path.insert(0, str(LAPSIM_ROOT))

from TrackMap import loadTrack
from CarProperties import MFE26
from Tire import Tire
from Endurance import solve as endurance_solve

TIRE_DIR = LAPSIM_ROOT / "1. Data" / "Tire"
TRACK_DIR = LAPSIM_ROOT / "1. Data" / "Track"

car_base = MFE26()
tire_base = Tire(TIRE_DIR / "MF61_Parameters.mat", TIRE_DIR / "FZ_Reference.mat")   # correlated defaults in Tire.py
track_endurance = loadTrack(TRACK_DIR, "Michigan2026_Endurance")
N_LAPS = track_endurance.n_laps

TARGET_LAP = 58.0   # s, endurance lap time to drive at
TOL = 0.02          # s, stop when the lap is this close to the target


def scale(where, attr, pct):
    # returns a function that changes one car or tire value by pct %
    def change(car, tire):
        f = 1 + pct / 100
        if attr == "mass_total":
            car.mass_no_driver -= car.mass_total * (1 - f)   # kg, driver and aero mass kept fixed
            return
        target = tire if where == "tire" else car
        setattr(target, attr, getattr(target, attr) * f)    # a tire scale rebuilds its grip table on set
    return change


def regen_on(car, tire):
    car.regen = True                          # motors brake up to max_regen_torque, energy back in the pack


def perf(f):
    # driver at a fraction f of the car: power, torque and tyre grip all scaled by f
    # (power alone is not enough: the car is grip limited most of the lap)
    def change(car, tire):
        car.power_cap *= f                    # W
        car.torque_scale *= f                 # -
        tire.muxScale *= f                    # -, rebuilds the grip table on set
        tire.muyScale *= f                    # -
    return change


def run(car, tire):
    r = endurance_solve(tire, car, track_endurance)
    return r["total_energy_kWh"], r["total_time"]   # kWh, s


def lap_at(f):
    car, tire = copy.deepcopy(car_base), copy.deepcopy(tire_base)
    perf(f)(car, tire)
    return run(car, tire)[1] / N_LAPS                # s per lap


# baseline
E0, T0 = run(car_base, tire_base)
print(f"baseline endurance: {E0:.3f} kWh, {T0:.1f} s, {T0 / N_LAPS:.2f} s per lap")

# find the performance fraction that gives TARGET_LAP (bisection: lower f = slower lap)
lo, hi = 0.30, 1.00
if lap_at(lo) < TARGET_LAP:
    raise SystemExit(f"even {lo * 100:.0f} % performance is faster than {TARGET_LAP} s, lower lo")
for i in range(20):
    PERF = 0.5 * (lo + hi)
    lap = lap_at(PERF)
    print(f"  try {PERF * 100:5.1f} % performance -> {lap:.2f} s per lap")
    if abs(lap - TARGET_LAP) < TOL:
        break
    if lap > TARGET_LAP:
        lo = PERF           # too slow, more performance
    else:
        hi = PERF           # too fast, less performance
print(f"{PERF * 100:.1f} % performance gives {lap:.2f} s per lap (target {TARGET_LAP} s)")

# ── changes to test, edit these ───────────────────────────────
# (label, function that changes a copy of the car and tire), each one is run alone from the baseline
CHANGES = [
    ("Regen on",                                     regen_on),
    (f"{PERF * 100:.0f} % performance ({TARGET_LAP:.0f} s lap)", perf(PERF)),
    ("CdA -5 %",                                     scale("car",  "CDA",        -5)),
    ("Mass -5 %",                                    scale("car",  "mass_total", -5)),
]

# loop over changes
E = np.zeros(len(CHANGES))   # kWh
T = np.zeros(len(CHANGES))   # s
for c, (label, change) in enumerate(CHANGES):
    car = copy.deepcopy(car_base)
    tire = copy.deepcopy(tire_base)
    change(car, tire)
    E[c], T[c] = run(car, tire)
    print(f"\rsensitivity: {(c + 1) / len(CHANGES) * 100:5.1f} %  ({c + 1}/{len(CHANGES)}, {label})", end="")
print()

# table, negative = less energy / faster
labels = [label for label, _ in CHANGES]
print(f"\nendurance energy and time vs baseline, negative = less energy / faster")
print(f"{'':28s}{'energy':>10s}{'change':>11s}{'change':>9s}{'time':>10s}{'change':>10s}{'lap':>9s}")
print(f"{'':28s}{'kWh':>10s}{'kWh':>11s}{'%':>9s}{'s':>10s}{'s':>10s}{'s':>9s}")
print(f"{'Baseline':28s}{E0:>10.3f}{'':>11s}{'':>9s}{T0:>10.1f}{'':>10s}{T0 / N_LAPS:>9.2f}")
for c, label in enumerate(labels):
    print(f"{label:28s}{E[c]:>10.3f}{E[c] - E0:>+11.3f}{(E[c] / E0 - 1) * 100:>+8.1f}%{T[c]:>10.1f}{T[c] - T0:>+10.1f}{T[c] / N_LAPS:>9.2f}")

# plot: same style as the sensitivity sweep, positive = less energy
MATLAB_COLORS = ["#0072BD", "#D95319", "#EDB120", "#7E2F8E", "#77AC30", "#4DBEEE", "#A2142F"]
x = np.arange(len(CHANGES))
saving = -(E / E0 - 1) * 100                 # %, positive = less energy
fig, ax = plt.subplots(figsize=(10, 7))
ax.bar(x, saving, color=[MATLAB_COLORS[i % len(MATLAB_COLORS)] for i in x], edgecolor="k", linewidth=0.5, width=0.8)
ax.axhline(0, color="k", linewidth=0.8)
ax.set_xticks(x, labels, rotation=30, ha="right", fontsize=13)
ax.tick_params(axis="y", labelsize=13)
ax.set_ylabel("(%)", fontsize=14)
ax.set_title("Relative Decrease in Endurance Energy From MFE26 Baseline", fontweight="bold", fontsize=14)
plt.tight_layout()
plt.show()