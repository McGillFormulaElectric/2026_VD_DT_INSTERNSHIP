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
from Acceleration import AccelSolver
from SkidPad import SkidPadSolver
from Autocross import solve
from Endurance import solve as endurance_solve

TIRE_DIR = LAPSIM_ROOT / "1. Data" / "Tire"
TRACK_DIR = LAPSIM_ROOT / "1. Data" / "Track"

tire = Tire(TIRE_DIR / "MF61_Parameters.mat", TIRE_DIR / "FZ_Reference.mat")   # correlated defaults in Tire.py
track_autocross = loadTrack(TRACK_DIR, "Michigan2026_Autocross")
track_endurance = loadTrack(TRACK_DIR, "Michigan2026_Endurance")

# ── no aero car, change these ─────────────────────────────────
NO_AERO_CLA = 0.0    # m^2, no wings, no downforce
NO_AERO_CDA = 0.8    # m^2, drag of the bare car (body, wheels, driver), CHECK with the aero team

aero = MFE26()
no_aero = copy.deepcopy(aero)
no_aero.CLA = NO_AERO_CLA
no_aero.CDA = NO_AERO_CDA
no_aero.mass_aero = 0.0   # kg, wings removed, mass_total drops by the aero mass
print(f"aero:    ClA {aero.CLA:.2f} m^2, CdA {aero.CDA:.2f} m^2, mass {aero.mass_total:.1f} kg")
print(f"no aero: ClA {no_aero.CLA:.2f} m^2, CdA {no_aero.CDA:.2f} m^2, mass {no_aero.mass_total:.1f} kg")

# event name: function that takes a car and returns the event time [s]
EVENTS = {
    "Acceleration":         lambda car: AccelSolver().simulate(tire, car)["lap_time"],
    "Skidpad":              lambda car: SkidPadSolver().simulate(tire, car)["lap_time"],
    "AutoX":                lambda car: solve(tire, car, track_autocross)["lap_time"],
    "Endurance (per lap)":  lambda car: endurance_solve(tire, car, track_endurance)["total_time"] / track_endurance.n_laps,
}

# run both cars
T_aero = np.array([run(aero) for run in EVENTS.values()])        # s
T_no = np.array([run(no_aero) for run in EVENTS.values()])       # s

# table, negative = aero is faster
print(f"\n{'event':<22}{'aero':>10}{'no aero':>10}{'aero - no aero':>16}")
for name, a, b in zip(EVENTS, T_aero, T_no):
    print(f"{name:<22}{a:>8.3f} s{b:>8.3f} s{a - b:>+12.3f} s ({(a / b - 1) * 100:+.1f} %)")

# plot: grouped bars, MATLAB default blue and orange
x = np.arange(len(EVENTS))
w = 0.3   # bar width
fig, ax = plt.subplots(figsize=(10, 7))
b1 = ax.bar(x - w / 2 - 0.02, T_aero, w, color="#0072BD", edgecolor="k", linewidth=0.5, label="Aero")
b2 = ax.bar(x + w / 2 + 0.02, T_no, w, color="#D95319", edgecolor="k", linewidth=0.5, label="no Aero")
ax.bar_label(b1, fmt="%.2f", fontsize=9, padding=2)   # time on top, so the short events are readable
ax.bar_label(b2, fmt="%.2f", fontsize=9, padding=2)
ax.set_xticks(x, list(EVENTS), fontsize=11)
ax.set_ylabel("Event Time (s)", fontsize=12)
ax.set_title("Aero vs no Aero, MFE26", fontweight="bold", fontsize=13)
ax.legend(loc="upper left", edgecolor="k")
ax.grid(True, alpha=0.4)
ax.set_axisbelow(True)
plt.tight_layout()

# ── speed trace, autocross ────────────────────────────────────
r_no = solve(tire, no_aero, track_autocross)
r_aero = solve(tire, aero, track_autocross)
gain = (1 - r_aero["lap_time"] / r_no["lap_time"]) * 100   # %, lap time saved with aero

fig2, ax2 = plt.subplots(figsize=(12, 6))
ax2.plot(r_no["s"], r_no["v"], color="#0072BD", linewidth=2, label="No Aero")
ax2.plot(r_aero["s"], r_aero["v"], color="#D95319", linewidth=2, label="With Aero")
ax2.set_xlabel("Distance (m)", fontsize=12)
ax2.set_ylabel("Velocity (m/s)", fontsize=12)
ax2.set_title(f"Aero Speed Trace, AutoX: {gain:.1f} % faster lap time with aero", fontweight="bold", fontsize=13)
ax2.legend(loc="upper right", edgecolor="k")
ax2.set_xlim(0, max(r_no["s"][-1], r_aero["s"][-1]))
plt.tight_layout()
plt.show()