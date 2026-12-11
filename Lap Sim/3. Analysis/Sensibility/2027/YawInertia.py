import numpy as np

# Yaw inertia contribution of each part: Izz = m * d^2, d = distance from the part CG to the car CG (seen from above)
# Parts and positions from the MFE simplified analysis table, car CG / wheelbase / track / masses from CarProperties (MFE26)

WHEELBASE = 1.525          # m, CarProperties
TRACK = 1.150              # m, CarProperties
CGX_FRONT = 0.4437         # -, fraction of weight on the front axle, CarProperties
X_CG = WHEELBASE * (1 - CGX_FRONT)   # m, car CG behind the front axle

# (name, how many, mass of one [kg], x from front axle [m, + rearward], y from centreline [m])
PARTS = [
    ("Front wheels (x2)", 2, 16.00,  0.000,     TRACK / 2),
    ("Rear wheels (x2)",  2, 16.00,  WHEELBASE, TRACK / 2),
    ("Accumulator",       1, 46.00,  1.340,     0.000),
    ("Front wing",        1,  3.20, -0.683,     0.001),
    ("Rear wing",         1,  5.00,  1.638,     0.000),
    ("Driver",            1, 70.00,  0.660,     0.000),
    ("Inverter",          1,  5.00,  1.283,     0.000),
    ("Chassis",           1, 27.00,  0.860,     0.000),
]

n = np.array([p[1] for p in PARTS])
m = n * np.array([p[2] for p in PARTS])                          # kg, all of that part
d = np.hypot(np.array([p[3] for p in PARTS]) - X_CG,
             np.array([p[4] for p in PARTS]))                    # m, distance to the car CG
Izz = m * d**2                                                   # kg m^2
I_tot = Izz.sum()

print(f"car CG {X_CG:.3f} m behind the front axle (CarProperties)\n")
print(f"{'Part':<20}{'Mass (kg)':>10}{'Dist. to CG (m)':>17}{'Izz (kg m^2)':>14}{'Share':>9}{'Izz per kg':>12}")
for i in np.argsort(Izz)[::-1]:                                  # biggest first
    print(f"{PARTS[i][0]:<20}{m[i]:>10.1f}{d[i]:>17.3f}{Izz[i]:>14.2f}{Izz[i] / I_tot * 100:>8.1f}%{Izz[i] / m[i]:>12.2f}")
print(f"{'Total':<20}{m.sum():>10.1f}{'':>17}{I_tot:>14.2f}{100:>8.1f}%")