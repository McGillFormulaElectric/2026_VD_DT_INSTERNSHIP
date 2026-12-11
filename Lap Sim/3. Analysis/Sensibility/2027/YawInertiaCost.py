import copy
import sys
from pathlib import Path
import numpy as np
from scipy.signal import savgol_filter

# Path to the Lap Sim folder
LAPSIM_ROOT = Path(__file__).resolve().parents[2]   # folder that holds CarProperties.py, change the number if this file moves
sys.path.insert(0, str(LAPSIM_ROOT))

from MotecData import MotecData
from TrackMap import loadTrack
from CarProperties import MFE26
from Tire import Tire
from Autocross import solve
from SolverFunctions import corner_speed_ceiling

# Grip spent rotating the car.
# To change the yaw rate the tyres must make a yaw moment: Fy_front * a - Fy_rear * b = Izz * yaw_acc
# That force is not available for cornering. Lateral grip lost:  d_ay = Izz * |yaw_acc| / (m * L)
# The QSS sim has no yaw inertia, so this is a post-process on the sim speed trace and on a log.
# Grip lost in % is turned into lap time with the MUY sensitivity: +5 % lateral grip is worth dt_muy seconds.

# ── inputs, change these ──────────────────────────────────────
IZZ = 84.0           # kg m^2, total yaw inertia from YawInertia.py
IZZ_AERO = 10.62     # kg m^2, front wing + rear wing part of it, from YawInertia.py
AY_MAX = 1.366       # g, correlated skidpad lateral grip
HARD = 0.8           # -, log: car counts as grip limited above HARD * AY_MAX
NEAR_LIMIT = 0.98    # -, sim: car counts as grip limited above NEAR_LIMIT * v_max
MUY_STEP = 5.0       # %, lateral grip step used for the sensitivity
LOG = "TorontoShootout2026.mat"
TRACK = "TorontoShootout2026"
R_X = -0.255         # m, IMU is 255 mm behind the CG (x forward)
WHEELS = ["FL", "FR", "RL", "RR"]

TIRE_DIR = LAPSIM_ROOT / "1. Data" / "Tire"
car = MFE26()
tire = Tire(TIRE_DIR / "MF61_Parameters.mat", TIRE_DIR / "FZ_Reference.mat")   # correlated defaults in Tire.py
track = loadTrack(LAPSIM_ROOT / "1. Data" / "Track", TRACK)
G = car.g
m = car.mass_total       # kg
L = car.wheelbase        # m


def grip_lost(yaw_acc):
    # lateral grip spent on yaw acceleration, in g and in % of AY_MAX
    d_ay = IZZ * np.abs(yaw_acc) / (m * L) / G   # g
    return d_ay, d_ay / AY_MAX * 100


def summary(name, dt, yaw_acc, limited):
    # dt: time spent at each point [s], yaw_acc [rad/s^2], limited: True where the car is grip limited
    d_ay, pct = grip_lost(yaw_acc)
    lap = dt.sum()
    zone = dt[limited].sum()
    low = np.sum(pct[limited] * dt[limited]) / zone      # %, only the loss that happens while grip limited
    high = np.sum(pct * dt) / zone                       # %, all the loss over the lap, as if it all happened at the limit
    return {"name": name, "lap": lap, "zone": zone / lap * 100,
            "acc95": np.percentile(np.abs(yaw_acc), 95), "acc_max": np.percentile(np.abs(yaw_acc), 99.5),
            "loss95": np.percentile(d_ay, 95), "loss_max": np.percentile(d_ay, 99.5),
            "pct95": np.percentile(pct, 95), "low": low, "high": high}


# ── 1. sim: yaw acceleration from the speed trace ─────────────
res = solve(tire, car, track)
s = np.asarray(res["s"])                                   # m
v = np.maximum(np.asarray(res["v"]), 0.5)                  # m/s
k = np.interp(s, np.asarray(track.s), np.asarray(track.k)) # 1/m
ds = np.mean(np.diff(s))                                   # m
win = max(int(3.0 / ds) // 2 * 2 + 1, 5)                   # ~3 m smoothing window, odd
yaw_rate = savgol_filter(v * k, win, 2)                    # rad/s, = v * k
yaw_acc_sim = v * np.gradient(yaw_rate, s)                 # rad/s^2, d(yaw rate)/dt = v * d(yaw rate)/ds
dt_sim = ds / v                                            # s per point
v_max = np.interp(s, np.asarray(track.s), np.asarray(corner_speed_ceiling(track, car, tire)))   # m/s
lim_sim = v >= NEAR_LIMIT * v_max                          # at the cornering limit
sim = summary("sim", dt_sim, yaw_acc_sim, lim_sim)

# ── 2. log: yaw acceleration from the gyro ────────────────────
data = MotecData(LAPSIM_ROOT / "1. Data" / "Motec" / LOG)
t = data.getTime("velX")                                   # s
dt_log = np.full(len(t), np.mean(np.diff(t)))              # s per sample
V = np.sqrt(data.getValue("velX")**2 + data.getValue("velY")**2)   # m/s, GPS
r = savgol_filter(data.getValue("gyrZ_HR"), 31, 2)         # rad/s
yaw_acc_log = savgol_filter(np.gradient(r, t), 31, 2)      # rad/s^2
roll = np.radians(data.getValue("Roll"))                   # rad
ay_log = savgol_filter(-(data.getValue("accY") - G * np.sin(roll)) - R_X * yaw_acc_log, 31, 2) / G   # g, at the CG
moving = V > 3.0                                           # m/s, ignore the car stopped in the pits
lim_log = (np.abs(ay_log) >= HARD * AY_MAX)[moving]
log = summary("log", dt_log[moving], yaw_acc_log[moving], lim_log)

# ── 3. lap time per % lateral grip, from the sim ──────────────
tire_up = copy.deepcopy(tire)
tire_up.muyScale *= 1 + MUY_STEP / 100                     # rebuilds the grip table on set
t_base = res["lap_time"]
t_up = solve(tire_up, car, track)["lap_time"]
s_per_pct = (t_base - t_up) / MUY_STEP                     # s of autocross per 1 % lateral grip

# ── print ─────────────────────────────────────────────────────
print(f"Izz {IZZ:.1f} kg m^2 (aero {IZZ_AERO:.2f}, {IZZ_AERO / IZZ * 100:.1f} %), mass {m:.1f} kg, wheelbase {L:.3f} m")
print(f"grip lost = Izz * yaw_acc / (m * L) = {IZZ / (m * L) / G:.4f} g per rad/s^2")
print(f"autocross {t_base:.3f} s, MUY +{MUY_STEP:.0f} % -> {t_up:.3f} s, so {s_per_pct * 1000:.0f} ms per 1 % lateral grip")

print(f"\n{'':34s}{'sim':>10s}{'log':>10s}")
print(f"{'lap / log time [s]':34s}{sim['lap']:>10.1f}{log['lap']:>10.1f}")
print(f"{'time at the grip limit [%]':34s}{sim['zone']:>10.1f}{log['zone']:>10.1f}")
print(f"{'yaw acc, 95th pct [rad/s^2]':34s}{sim['acc95']:>10.2f}{log['acc95']:>10.2f}")
print(f"{'yaw acc, peak [rad/s^2]':34s}{sim['acc_max']:>10.2f}{log['acc_max']:>10.2f}")
print(f"{'grip lost, 95th pct [g]':34s}{sim['loss95']:>10.3f}{log['loss95']:>10.3f}")
print(f"{'grip lost, peak [g]':34s}{sim['loss_max']:>10.3f}{log['loss_max']:>10.3f}")
print(f"{'grip lost, 95th pct [% of AY_MAX]':34s}{sim['pct95']:>10.1f}{log['pct95']:>10.1f}")
print(f"{'avg grip lost at limit, low [%]':34s}{sim['low']:>10.2f}{log['low']:>10.2f}")
print(f"{'avg grip lost at limit, high [%]':34s}{sim['high']:>10.2f}{log['high']:>10.2f}")

print(f"\nlap time cost of yaw inertia, autocross (low to high estimate)")
print(f"{'':34s}{'sim':>18s}{'log':>18s}")
rows = [("all of Izz [s]", 1.0), ("aero part of Izz [s]", IZZ_AERO / IZZ), ("per 10 kg m^2 of Izz [s]", 10.0 / IZZ)]
for label, f in rows:
    cs = [d[key] * s_per_pct * f for d in (sim, log) for key in ("low", "high")]
    print(f"{label:34s}{cs[0]:>8.3f} to {cs[1]:<7.3f}{cs[2]:>8.3f} to {cs[3]:<7.3f}")
print("\nlow  = only the grip lost while the car is at the grip limit counts")
print("high = all grip lost over the lap counts, as if it all happened at the limit")
print(f"log uses the sim's {s_per_pct * 1000:.0f} ms per 1 % grip, its own track may be worth more or less")