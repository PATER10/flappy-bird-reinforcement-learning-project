"""Offline kinematic reachability check for Flappy Rabby (level 100)."""

# Physics & geometry from Unity Inspector
G_EFF = 9.81 * 4.5          # Gravity Scale = 4.5 -> 44.145 u/s^2
V_FLAP = 20.0               # Flap Strength (u/s)
DX_CENTER = 22.0            # Pipe Horizontal Spacing (u)
PIPE_W = 4.28               # BoxCollider2D Size X (u)
BIRD_R = 0.15               # CircleCollider2D radius (u)
HEIGHT_OFFSET = 7.0         # Pipe spawn Y offset in [-7, +7]

# Prefab local gap edges (base gap = 14.58 u, shrink at lvl 75 = 7.5 u)
TOP_LOCAL = (16.89 - 9.5) - 3.75      # 3.64
BOT_LOCAL = (-17.74 + 10.55) + 3.75   # -3.44
GAP_0 = 14.58
GAP_75 = GAP_0 - 7.5
FREE_GAP_75 = GAP_75 - 2 * BIRD_R

# Level 100 horizontal speed & timings
V_X = 10.0 + 0.05 * (100 - 10)        # 14.5 u/s
DT_FLIGHT = (DX_CENTER - PIPE_W) / V_X
DT_INSIDE = PIPE_W / V_X
T_EXIT = DT_FLIGHT + DT_INSIDE

# Allowed bird-center Y inside Pipe A (+7) and Pipe B (-7)
YA_CENTER = HEIGHT_OFFSET + (TOP_LOCAL + BOT_LOCAL) / 2
YA_TOP = HEIGHT_OFFSET + TOP_LOCAL - BIRD_R
YB_BOT = -HEIGHT_OFFSET + BOT_LOCAL + BIRD_R
YB_TOP = -HEIGHT_OFFSET + TOP_LOCAL - BIRD_R


def check_single_flap_window(y0, v0, strict_floor=False, dt=0.002):
    """Find valid single catch-flap times t_f (semi-implicit Euler)."""
    steps = int(T_EXIT / dt) + 1
    valid = []
    for k in range(400, 1301):  # t_f in [0.400, 1.300] s, step 1 ms
        t_f = k * 0.001
        y, v, flapped, ok = y0, v0, False, True
        for s in range(steps):
            t = s * dt
            if not flapped and t >= t_f:
                v = V_FLAP
                flapped = True
            v -= G_EFF * dt
            y += v * dt
            t_next = (s + 1) * dt
            if strict_floor and y < YB_BOT:
                ok = False
                break
            if DT_FLIGHT <= t_next <= T_EXIT and not (YB_BOT <= y <= YB_TOP):
                ok = False
                break
        if ok:
            valid.append(t_f)
    return (valid[0], valid[-1], round((valid[-1] - valid[0]) * 1000)) if valid else None


# 1. Basic kinematics
h_flap = V_FLAP ** 2 / (2 * G_EFF)
v_avg_024 = V_FLAP - 0.5 * G_EFF * 0.24
climb_024 = v_avg_024 * DT_FLIGHT
drop_free = 0.5 * G_EFF * DT_FLIGHT ** 2
v_max_exit = (YB_TOP - YA_CENTER + drop_free) / DT_FLIGHT
t_last_flap = (V_FLAP - v_max_exit) / G_EFF

print(f"g_eff={G_EFF:.3f} | v_x(100)={V_X:.2f} | gap(75)={GAP_75:.2f} | free={FREE_GAP_75:.2f}")
print(f"h_wzn={h_flap:.2f} u ({h_flap / FREE_GAP_75 * 100:.1f}% wolnej szczeliny)")
print(f"dt_przelot={DT_FLIGHT:.3f} s | dt_rura={DT_INSIDE:.3f} s")
print(f"Dol->gora (T=0.24 s): {climb_024:.2f} u | Gora->dol (v0=0): {drop_free:.2f} u")
print(f"Ostatni skok min. przed wylotem z rury A: {t_last_flap:.3f} s (v_max={v_max_exit:.2f})")

# 2. Exit case after flapping right at Pipe A's left edge
v_after_a = V_FLAP - G_EFF * DT_INSIDE
y_after_a = (HEIGHT_OFFSET + BOT_LOCAL + BIRD_R) + (V_FLAP * DT_INSIDE - 0.5 * G_EFF * DT_INSIDE ** 2)

cases = [
    ("Srodek A (v0=0)", YA_CENTER, 0.0),
    ("Gorna krawedz A (v0=0)", YA_TOP, 0.0),
    ("Po skoku na wejsciu A", y_after_a, v_after_a),
]

for label, y0, v0 in cases:
    w_free = check_single_flap_window(y0, v0, strict_floor=False)
    w_strict = check_single_flap_window(y0, v0, strict_floor=True)
    print(f"{label:24s} -> z zapasem: {w_free[2]} ms [{w_free[0]:.3f}, {w_free[1]:.3f}]"
          f" | scisly y>={YB_BOT:.2f}: {w_strict[2]} ms [{w_strict[0]:.3f}, {w_strict[1]:.3f}]")