import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("TkAgg")
import matplotlib.pyplot as plt

# Path to the Lap Sim folder
LAPSIM_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(LAPSIM_ROOT))

from TrackMap import loadTrack
from CarProperties import MFE26
from Tire import Tire
from Endurance import solve as endurance_solve
from SolverFunctions import wheel_loads
import Physics as ph

# settings
LIMIT_FRAC = 0.8                                    # -, keep |ay| > LIMIT_FRAC * max
K_CORNER = 1 / 150                                  # 1/m, corner if R < 150 m
MIN_CORNER_LEN = 3.0                                # m
SLOW_KPH, FAST_KPH = 40, 60                         # km/h, corner type from min speed
CAMBERS = np.arange(-6.0, 6.01, 0.25)               # deg, tyre frame
LOSSES = [0.005, 0.01]                              # -, Fy loss for lap time and camber window
DESIGN_G = {"lat": 1.91, "accel": 1.09, "brake": 1.70}   # g
FZ_BINS = 30

# setup
TIRE_DIR = LAPSIM_ROOT / "1. Data" / "Tire"
TRACK_DIR = LAPSIM_ROOT / "1. Data" / "Track"
car = MFE26()
tire = Tire(TIRE_DIR / "MF61_Parameters.mat", TIRE_DIR / "FZ_Reference.mat")
track = loadTrack(TRACK_DIR, "Michigan2026_Endurance")
g = car.g


def corner_ids(k, ds):
    """Corner ID per point (1, 2, ...), -1 on straights, new ID when k changes sign."""
    ids = np.full(len(k), -1)
    cid = 0
    for i in range(len(k)):
        if abs(k[i]) > K_CORNER:
            if i == 0 or ids[i - 1] < 0 or np.sign(k[i]) != np.sign(k[i - 1]):
                cid += 1
            ids[i] = cid
    for c in range(1, cid + 1):
        if np.sum(ids == c) * ds < MIN_CORNER_LEN:
            ids[ids == c] = -1
    keep = np.unique(ids[ids > 0])
    return np.array([np.searchsorted(keep, c) + 1 if c > 0 else -1 for c in ids])


def wpct(x, w, q):
    """Weighted percentile, q in 0 to 100."""
    o = np.argsort(x)
    c = (np.cumsum(w[o]) - 0.5 * w[o]) / w.sum()
    return np.interp(np.asarray(q) / 100, c, x[o])


def fy_cam(fz, cam_car):
    """Peak Fy (N) at car camber (deg, neg = top in). Tyre frame = -car (SAE fit)."""
    return tire.grip(fz, -cam_car)[2]


def best_camber(fz):
    """Car camber (deg) for peak Fy at load fz."""
    return -abs(CAMBERS[np.argmax([tire.grip(fz, c)[2] for c in CAMBERS])])


# run
en = endurance_solve(tire, car, track)
v = en["v"]                                         # m/s
wl = wheel_loads(track, car, v, closed=True)
ayg = wl["ay"] / g                                  # g
dt = track.ds / np.maximum(v, 0.1)                  # s
cid_all = corner_ids(track.k, track.ds)
m = np.abs(ayg) > LIMIT_FRAC * np.abs(ayg).max()    # near limit

# outside wheel = higher load per axle
Fz = {"front": np.maximum(wl["FzFL"], wl["FzFR"])[m],   # N
      "rear": np.maximum(wl["FzRL"], wl["FzRR"])[m]}
w = dt[m]
cid = cid_all[m]
steer = np.degrees(car.wheelbase * np.abs(track.k))[m]   # deg, kinematic, no slip

# inside wheel = lower load per axle
Fz_in = {"front": np.minimum(wl["FzFL"], wl["FzFR"])[m],   # N
         "rear": np.minimum(wl["FzRL"], wl["FzRR"])[m]}
share = {"front": car.CGx, "rear": 1 - car.CGx}            # axle share of lateral force

print(f"\n{'axle':<7}{'Fz out':>8}{'Fz in':>8}{'Fy out':>8}{'Fy in':>8}{'Fy axle':>9}")
print(f"{'':<7}{'[N]':>8}{'[N]':>8}{'[N]':>8}{'[N]':>8}{'[N]':>9}")
for axle in ("front", "rear"):
    Fy_ax = car.mass_total * np.abs(wl["ay"][m]) * share[axle]   # N, axle lateral force
    Fo, Fi = Fz[axle], Fz_in[axle]
    Fy_o = Fy_ax * Fo / (Fo + Fi)                                # N, split by load
    Fy_i = Fy_ax - Fy_o
    med = lambda x: wpct(x, w, 50)                               # time weighted median
    print(f"{axle:<7}{med(Fo):>8.0f}{med(Fi):>8.0f}{med(Fy_o):>8.0f}{med(Fy_i):>8.0f}{med(Fy_ax):>9.0f}")

# Fx per wheel, straight line (L = R), + drive, - brake
mt = car.mass_total
b, bb = car.torque_split, car.brake_bias_front      # -, front share of drive and brake
F_res = ph.drag(car, v) + ph.rolling_resistance(car, v, mt * g + ph.downforce(car, v))   # N
Fx_tot = mt * wl["ax"] + F_res                      # N, tyre force over the lap
Fx_sim = {"front drive": np.max(Fx_tot) * b / 2, "rear drive": np.max(Fx_tot) * (1 - b) / 2,
          "front brake": -np.min(Fx_tot) * bb / 2, "rear brake": -np.min(Fx_tot) * (1 - bb) / 2}
Fx_des = {"front drive": mt * DESIGN_G["accel"] * g * b / 2, "rear drive": mt * DESIGN_G["accel"] * g * (1 - b) / 2,
          "front brake": mt * DESIGN_G["brake"] * g * bb / 2, "rear brake": mt * DESIGN_G["brake"] * g * (1 - bb) / 2}
print(f"\n{'Fx per wheel':<13}{'sim max':>9}{'design':>9}")
print(f"{'':<13}{'[N]':>9}{'[N]':>9}")
for k in Fx_des:
    print(f"{k:<13}{Fx_sim[k]:>9.0f}{Fx_des[k]:>9.0f}")

# design cases at speed of max ay
v_d = v[np.argmax(np.abs(ayg))]                     # m/s
DF = ph.downforce(car, v_d)                         # N
ay, axa, axb = DESIGN_G["lat"] * g, DESIGN_G["accel"] * g, -DESIGN_G["brake"] * g
design = {"front": {"lat": ph.FR_Fz(car, DF, ay, 0), "brake": ph.FL_Fz(car, DF, 0, axb)},
          "rear": {"lat": ph.RR_Fz(car, DF, ay, 0), "accel": ph.RL_Fz(car, DF, 0, axa)}}

print(f"\nsim max vs design [g], design at {v_d * 3.6:.0f} km/h")
print(f"{'':<10}{'ay':>7}{'accel':>7}{'brake':>7}")
print(f"{'design':<10}{DESIGN_G['lat']:>7.2f}{DESIGN_G['accel']:>7.2f}{DESIGN_G['brake']:>7.2f}")
print(f"{'sim':<10}{np.abs(ayg).max():>7.2f}{wl['ax'].max() / g:>7.2f}{-wl['ax'].min() / g:>7.2f}")

# camber vs Fz curve
Fz_grid = np.linspace(min(Fz["front"].min(), Fz["rear"].min()),
                      max(Fz["front"].max(), Fz["rear"].max(), design["rear"]["lat"]), 40)   # N
best = np.array([best_camber(f) for f in Fz_grid])   # deg, car
if np.any(np.abs(best) >= CAMBERS[-1]):
    print("WARNING: best camber at sweep edge, widen CAMBERS")

# design load per axle
print(f"\n{'axle':<7}{'P10':>7}{'median':>8}{'P90':>7}{'cam P10':>9}{'cam med':>9}{'cam P90':>9}{'spread':>8}")
print(f"{'':<7}{'[N]':>7}{'[N]':>8}{'[N]':>7}{'[deg]':>9}{'[deg]':>9}{'[deg]':>9}{'[deg]':>8}")
cam_med = {}
for axle in ("front", "rear"):
    p = wpct(Fz[axle], w, [10, 50, 90])
    c = np.interp(p, Fz_grid, best)
    cam_med[axle] = c[1]
    print(f"{axle:<7}{p[0]:>7.0f}{p[1]:>8.0f}{p[2]:>7.0f}{c[0]:>9.2f}{c[1]:>9.2f}{c[2]:>9.2f}{abs(c[2] - c[0]):>8.2f}")

# design cases: best camber for that force, and loss at the lateral target
IDX = {"accel": 0, "brake": 1, "lat": 2}            # grip(): drive, brake, lateral
print(f"\n{'axle':<7}{'case':<7}{'Fz':>7}{'best':>7}{'loss at lat target':>20}")
print(f"{'':<7}{'':<7}{'[N]':>7}{'[deg]':>7}{'[%]':>20}")
for axle in ("front", "rear"):
    for case, fz in design[axle].items():
        F = np.array([tire.grip(fz, c)[IDX[case]] for c in CAMBERS])   # N
        F_t = tire.grip(fz, -cam_med[axle])[IDX[case]]                  # N
        print(f"{axle:<7}{case:<7}{fz:>7.0f}{-abs(CAMBERS[np.argmax(F)]):>7.2f}{100 * (F_t / F.max() - 1):>20.1f}")

# per corner
print(f"\n{'ID':>3} {'type':<7}{'R min':>7}{'v min':>8}{'t lim':>7}{'ay':>6}{'Fz F':>7}{'Fz R':>7}{'steer':>7}")
print(f"{'':>3} {'':<7}{'[m]':>7}{'[km/h]':>8}{'[s]':>7}{'[g]':>6}{'[N]':>7}{'[N]':>7}{'[deg]':>7}")
for c in np.unique(cid[cid > 0]):
    i, a = cid == c, cid_all == c
    v_min = v[a].min() * 3.6                        # km/h
    typ = "slow" if v_min < SLOW_KPH else "fast" if v_min > FAST_KPH else "medium"
    avg = lambda x: np.average(x[i], weights=w[i])
    print(f"{c:>3} {typ:<7}{1 / np.abs(track.k[a]).max():>7.1f}{v_min:>8.1f}{w[i].sum():>7.2f}"
          f"{avg(np.abs(ayg[m])):>6.2f}{avg(Fz['front']):>7.0f}{avg(Fz['rear']):>7.0f}{avg(steer):>7.1f}")
print(f"{100 * w[cid < 0].sum() / w.sum():.1f} % of near limit time at R > {1 / K_CORNER:.0f} m")

# lap time cost of Fy loss, all 4 tyres
mu0 = tire.muyScale
print(f"\n{'Fy loss':>8}{'lap':>9}{'d lap':>8}{'d total':>9}")
print(f"{'[%]':>8}{'[s]':>9}{'[s]':>8}{'[s]':>9}")
for L in LOSSES:
    tire.muyScale = mu0 * (1 - L)                   # setter rebuilds the table
    e = endurance_solve(tire, car, track)
    print(f"{100 * L:>8.1f}{e['flying_lap_time']:>9.3f}{e['flying_lap_time'] - en['flying_lap_time']:>8.3f}"
          f"{e['total_time'] - en['total_time']:>9.2f}")
tire.muyScale = mu0

# camber window at median load
cam_car = np.arange(-6.0, 2.001, 0.05)              # deg, car
print(f"\n{'axle':<7}{'Fz med':>7}{'best':>7}" + "".join(f"{f'window {100 * (1 - L):.1f} %':>18}" for L in LOSSES))
fig3, a3 = plt.subplots(figsize=(9, 5))
for axle in ("front", "rear"):
    fz = wpct(Fz[axle], w, 50)                      # N
    F = np.array([fy_cam(fz, c) for c in cam_car])  # N
    pct = 100 * F / F.max()
    i0 = np.argmax(pct)
    line, = a3.plot(cam_car, pct, lw=2, label=f"{axle}, Fz {fz:.0f} N")
    row = f"{axle:<7}{fz:>7.0f}{cam_car[i0]:>7.2f}"
    for L in LOSSES:
        thr = 100 * (1 - L)
        lo, hi = i0, i0
        while lo > 0 and pct[lo - 1] >= thr:
            lo -= 1
        while hi < len(pct) - 1 and pct[hi + 1] >= thr:
            hi += 1
        a3.plot([cam_car[lo], cam_car[hi]], [thr, thr], color=line.get_color(), lw=4, alpha=0.4)
        row += f"{cam_car[lo]:>9.2f} to {cam_car[hi]:>5.2f}"
    print(row)
for L in LOSSES:
    a3.axhline(100 * (1 - L), color="grey", ls=":", lw=1)
a3.set_ylim(95, 100.3)
a3.set_xlabel("car camber [deg], neg = top in")
a3.set_ylabel("Fy [% of peak]")
a3.set_title("camber window at median outside load")
a3.grid(True, alpha=0.3)
a3.legend()
plt.tight_layout()

# histogram per axle, time weighted, best camber on right axis
bins = np.linspace(Fz_grid[0], Fz_grid[-1], FZ_BINS + 1)
fig, axs = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for a, axle in zip(axs, ("front", "rear")):
    a.hist(Fz[axle], bins=bins, weights=100 * w / w.sum(), histtype="step", lw=2)
    p10, p50, p90 = wpct(Fz[axle], w, [10, 50, 90])
    a.axvline(p50, color="C0", ls="--")             # median
    a.axvspan(p10, p90, color="C0", alpha=0.08)     # P10 to P90
    for case, fz in design[axle].items():
        a.axvline(fz, color="grey", ls=":")
        a.text(fz, a.get_ylim()[1] * 0.95, f" {case} {DESIGN_G[case]:.2f} g", rotation=90, va="top", fontsize=8, color="grey")
    a.set_title(f"outside {axle} Fz, |ay| > {LIMIT_FRAC:.1f} x max")
    a.set_xlabel("Fz [N]")
    a.grid(True, alpha=0.3)
    b = a.twinx()
    b.plot(Fz_grid, best, "k", lw=1.5)
    b.set_ylabel("camber for peak Fy [deg], neg = top in")
axs[0].set_ylabel("time near limit [%]")
plt.tight_layout()

# Fz vs speed, colour = corner, size = dt
fig2, axs2 = plt.subplots(1, 2, figsize=(14, 5), sharey=True)
for a, axle in zip(axs2, ("front", "rear")):
    a.scatter(Fz[axle], v[m] * 3.6, c=cid, s=2000 * w, cmap="tab20")
    for c in np.unique(cid[cid > 0]):
        i = cid == c
        a.annotate(str(c), (np.median(Fz[axle][i]), np.median(v[m][i]) * 3.6), fontsize=8)
    a.set_title(f"outside {axle} Fz vs speed, number = corner ID")
    a.set_xlabel("Fz [N]")
    a.grid(True, alpha=0.3)
axs2[0].set_ylabel("speed [km/h]")
plt.tight_layout()

# track map from curvature, colour = |ay|, red = analysis points, top 3 corners by near limit time
from matplotlib.collections import LineCollection
psi = np.cumsum(track.k) * track.ds                 # rad, heading (flip sign if mirrored)
x = np.cumsum(np.cos(psi)) * track.ds               # m
y = np.cumsum(np.sin(psi)) * track.ds               # m
t_c = {c: w[cid == c].sum() for c in np.unique(cid[cid > 0])}   # s near limit per corner
top = sorted(t_c, key=t_c.get, reverse=True)[:3]

fig4, a4 = plt.subplots(figsize=(10, 8))
seg = np.stack([np.c_[x[:-1], y[:-1]], np.c_[x[1:], y[1:]]], axis=1)
lc = LineCollection(seg, cmap="viridis", lw=4)
lc.set_array(np.abs(ayg[:-1]))
a4.add_collection(lc)
fig4.colorbar(lc, ax=a4, label="|ay| [g]")
a4.scatter(x[m], y[m], s=40, facecolors="none", edgecolors="r", lw=1, label=f"|ay| > {LIMIT_FRAC:.1f} x max")
for c in np.unique(cid_all[cid_all > 0]):
    idx = np.flatnonzero(cid_all == c)
    i = idx[len(idx) // 2]                          # mid corner
    big = c in top
    a4.annotate(str(c), (x[i], y[i]), xytext=(8, 8), textcoords="offset points",
                fontsize=14 if big else 8, fontweight="bold" if big else "normal",
                color="r" if big else "k")
n = int(15 / track.ds)                              # 15 m ahead
a4.annotate("", xy=(x[n], y[n]), xytext=(x[0], y[0]),
            arrowprops=dict(arrowstyle="->", lw=2.5, color="k"))   # start, driving direction
a4.text(x[0], y[0], "  start", fontsize=10, va="top")
a4.set_aspect("equal")
a4.autoscale()
a4.set_xlabel("x [m]")
a4.set_ylabel("y [m]")
a4.set_title(f"endurance, |ay| and near limit points, top 3: {', '.join(map(str, top))}")
a4.legend(loc="upper right")
plt.tight_layout()
plt.show()