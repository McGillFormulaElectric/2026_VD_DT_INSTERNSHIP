import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

# Path to the Lap Sim folder
LAPSIM_ROOT = Path(__file__).resolve().parents[3]   # folder that holds CarProperties.py, change the number if this file moves
sys.path.insert(0, str(LAPSIM_ROOT))

import Physics as ph
import Limits
from TrackMap import loadTrack
from CarProperties import MFE26, MFE27
from Tire import Tire
from SolverFunctions import corner_speed_ceiling, lap_profile, ellipse

TIRE_DIR = LAPSIM_ROOT / "1. Data" / "Tire"
TRACK_DIR = LAPSIM_ROOT / "1. Data" / "Track"

tire = Tire(TIRE_DIR / "MF61_Parameters.mat", TIRE_DIR / "FZ_Reference.mat")   # correlated defaults in Tire.py
track = loadTrack(TRACK_DIR, "Michigan2026_Endurance")

# car name: car
CARS = {
    "MFE26 AMK":    MFE26(),
    "MFE27 Fisher": MFE27(),
}

# top speed: v = rpm_cap / gear_ratio * 2 pi / 60 * tire_radius
MATCH_TOP_SPEED = True   # True = Fisher rev limit lowered so it has the same top speed as the AMK car
amk, fisher = CARS["MFE26 AMK"], CARS["MFE27 Fisher"]
if MATCH_TOP_SPEED:
    fisher.rpm_cap = amk.rpm_cap * (fisher.gear_ratio / amk.gear_ratio) * (amk.tire_radius / fisher.tire_radius)   # rpm

# what limits the car at each point, and its colour on the map
LIMITS = {
    "Grip":    "#0072BD",   # cornering at the grip limit, or tyres can't take more drive force
    "Torque":  "#EDB120",   # motor torque curve / torque cap
    "Power":   "#D95319",   # pack power cap
    "RPM":     "#7E2F8E",   # rev limit, top speed
    "Braking": "#808080",   # braking for the next corner (tyre grip limited)
}


def classify(car):
    # flying lap, then the same checks as forward_pass at every point
    # returns limit name per point [-], time per point [s], lap time [s]
    v_max = np.asarray(corner_speed_ceiling(track, car, tire))                 # m/s
    v, v_fwd, v_bwd = (np.asarray(a) for a in lap_profile(track, car, tire, v_max, standing_start=False))
    v_rev = ph.vehicle_speed(car, car.rpm_cap)                                 # m/s
    n = len(v)
    lim = []
    for i in range(n):
        vi = max(v[i], 0.1)                                                    # m/s
        if v_bwd[i] < v_fwd[i] - 0.01:
            lim.append("Braking")                                              # backward pass sets the speed
            continue
        if vi >= 0.999 * v_rev:
            lim.append("RPM")
            continue
        if vi >= 0.999 * v_max[i]:
            lim.append("Grip")                                                 # at the cornering speed limit
            continue
        ax = (v[i + 1]**2 - v[i]**2) / (2 * track.ds) if i < n - 1 else 0.0   # m/s^2
        DF = ph.downforce(car, vi)                                             # N
        ay = vi**2 * abs(track.k[i])                                           # m/s^2
        Fz = [max(f(car, DF, ay, ax), 0.0) for f in (ph.FL_Fz, ph.FR_Fz, ph.RL_Fz, ph.RR_Fz)]   # N
        r = Limits.tractive_force_4wd(tire, car, *Fz, vi)
        e = ellipse(vi, v_max[i]) if v_max[i] < 0.999 * v_rev else 1.0
        if r["grip_total"] * e < r["Fx_total"]:
            lim.append("Grip")                                                 # friction ellipse, cornering takes the grip
        elif r["PackPower"] >= 0.99 * car.power_cap:
            lim.append("Power")
        elif not all(r["torque_limited"]):
            lim.append("Grip")                                                 # at least one wheel at its traction limit
        else:
            lim.append("Torque")
    dt = track.ds / np.maximum(v, 0.1)                                         # s per point
    return np.array(lim), dt, dt.sum()


res = {name: classify(car) for name, car in CARS.items()}

# ── table ─────────────────────────────────────────────────────
print(f"endurance, one flying lap, what limits the car")
print(f"{'':10s}" + "".join(f"{name:>26s}" for name in CARS))
print(f"{'':10s}" + "".join(f"{'% time':>13s}{'% distance':>13s}" for _ in CARS))
for L in LIMITS:
    row = f"{L:10s}"
    for name in CARS:
        lim, dt, T = res[name]
        k = lim == L
        row += f"{dt[k].sum() / T * 100:>12.1f}%{k.mean() * 100:>12.1f}%"
    print(row)
print(f"{'lap time':10s}" + "".join(f"{res[name][2]:>24.2f} s" for name in CARS))

# ── track map: AMK on the track, Fisher inside ────────────────
OFFSET = 3.0   # m, gap between the two lines
X, Y = np.asarray(track.y), np.asarray(track.x)                       # m, east on the horizontal axis, north up
dX, dY = np.gradient(X), np.gradient(Y)
Lg = np.hypot(dX, dY)
nX, nY = -dY / Lg, dX / Lg                                            # unit normal, left of the driving direction
inside = np.sign(np.sum(X[:-1] * np.diff(Y) - Y[:-1] * np.diff(X)))   # +1 if the lap goes anticlockwise (left = inside)

fig, ax = plt.subplots(figsize=(10, 8))
for n_car, name in enumerate(CARS):
    d = n_car * OFFSET * inside                                       # first car on the track, second one inside
    pts = np.column_stack([X + d * nX, Y + d * nY])[:, None, :]
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)                # one segment per track step
    lim = res[name][0][:len(segs)]
    ax.add_collection(LineCollection(segs, colors=[LIMITS[L] for L in lim], linewidth=3))
d = 0.5 * OFFSET * inside
ax.plot(X + d * nX, Y + d * nY, color="w", linewidth=1, zorder=3)     # thin white gap between the cars
ax.autoscale()
ax.set_aspect("equal")
ax.set_xlabel("east [m]")
ax.set_ylabel("north [m]")
names = list(CARS)
ax.set_title(f"outside line: {names[0]}    inside line: {names[1]}", fontsize=10)
ax.legend(handles=[Line2D([0], [0], color=c, linewidth=4, label=L) for L, c in LIMITS.items()], loc="best")
fig.suptitle("Endurance, one lap: what limits the car", fontweight="bold")
plt.show()