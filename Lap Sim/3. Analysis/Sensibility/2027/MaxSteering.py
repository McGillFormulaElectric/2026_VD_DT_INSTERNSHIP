import sys
from pathlib import Path
import numpy as np
from scipy.ndimage import median_filter

# Path to the Lap Sim folder
LAPSIM_ROOT = Path(__file__).resolve().parents[3]   # folder that holds CarProperties.py, change the number if this file moves
sys.path.insert(0, str(LAPSIM_ROOT))

from TrackMap import loadTrack
from CarProperties import MFE27
from Tire import Tire
from Autocross import solve

# Max steering angle needed on the Michigan 2026 tracks.
# Wheel angle = geometry (Ackermann) + understeer at the corner's lateral g:
#   bicycle:      delta = atan(L / R)
#   inner wheel:  atan(L / (R - t/2))     outer wheel: atan(L / (R + t/2))     (100 % Ackermann)
#   understeer:   + K_US * ay              (front slip - rear slip at the limit)
#   steering wheel angle = wheel angle * STEERING_RATIO

# ── inputs, change these ──────────────────────────────────────
TRACKS = ["Michigan2026_Autocross", "Michigan2026_Endurance"]
STEERING_RATIO = 1 / 0.225   # deg steering wheel per deg wheel (e.g. 5.0), None = print wheel angles only
K_US = 1.0              # deg per g, understeer gradient (front slip - rear slip per g), 0 = neutral car
SMOOTH_M = 1.0          # m, median filter on curvature to remove GPS spikes in slow corners
N_SHOW = 5              # tightest corners to print
R_RULE = 3.5            # m, FSAE hairpin: 9 m min outside diameter -> car centre path about 3.8 m, tighter is GPS noise

car = MFE27()
tire = Tire(LAPSIM_ROOT / "1. Data" / "Tire" / "MF61_Parameters.mat", LAPSIM_ROOT / "1. Data" / "Tire" / "FZ_Reference.mat")
L, t = car.wheelbase, car.track   # m

def deg(x):
    return np.degrees(x)

for name in TRACKS:
    track = loadTrack(LAPSIM_ROOT / "1. Data" / "Track", name)
    s, k = np.asarray(track.s), np.asarray(track.k)
    k = median_filter(np.abs(k), size=max(int(SMOOTH_M / track.ds), 3))   # 1/m, spikes removed
    R = 1 / np.maximum(k, 1e-4)                                            # m, corner radius

    res = solve(tire, car, track)
    v = np.interp(s, np.asarray(res["s"]), np.asarray(res["v"]))          # m/s, sim speed
    ay = v**2 / R / car.g                                                  # g

    d_bike = deg(np.arctan(L / R))                                         # deg, Ackermann (centre)
    d_in = deg(np.arctan(L / np.maximum(R - t / 2, 0.5)))                  # deg, inner front wheel
    d_out = deg(np.arctan(L / (R + t / 2)))                                # deg, outer front wheel
    d_total = d_in + K_US * ay                                             # deg, inner wheel + understeer

    # one row per corner: local minimum radius, corners at least 10 m apart
    order = np.argsort(R)
    picked = []
    for i in order:
        if all(abs(s[i] - s[j]) > 10 for j in picked):
            picked.append(i)
        if len(picked) == N_SHOW:
            break

    print(f"\n── {name} ──   (L = {L:.3f} m, track = {t:.3f} m, K_US = {K_US} deg/g)")
    head = f"{'s [m]':>7}{'R [m]':>7}{'v [m/s]':>8}{'ay [g]':>7}{'centre':>8}{'inner':>8}{'outer':>8}{'inner+US':>10}"
    if STEERING_RATIO:
        head += f"{'wheel [deg]':>13}"
    print(head + "        (wheel angles in deg)")
    for i in picked:
        row = f"{s[i]:>7.0f}{R[i]:>7.1f}{v[i]:>8.1f}{ay[i]:>7.2f}{d_bike[i]:>8.1f}{d_in[i]:>8.1f}{d_out[i]:>8.1f}{d_total[i]:>10.1f}"
        if STEERING_RATIO:
            row += f"{d_total[i] * STEERING_RATIO:>13.0f}"
        print(row)

    i = picked[0]
    print(f"max needed: {d_total[i]:.1f}° at the inner wheel (R = {R[i]:.1f} m)"
          + (f", {d_total[i] * STEERING_RATIO:.0f}° at the steering wheel" if STEERING_RATIO else ""))
    if R[i] < R_RULE:
        print(f"  warning: R = {R[i]:.1f} m is tighter than the {R_RULE} m FSAE hairpin, likely GPS noise. Raise SMOOTH_M.")