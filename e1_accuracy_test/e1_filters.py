r"""E1 filter comparison: raw radar vs cleaned radar, on the same session and the same scoring.

    lidar-env\Scripts\python e1_filters.py e1_data\session_YYYYMMDD_HHMM
    (or: python e1_filters.py ...  when lidar-env is active)

Runs separately from e1_analysis.py, which it doesn't change. Every method is calibrated and scored
exactly the same way (standing marks, leave-one-out), so the only thing that differs is the filter.

Methods
  lidar          reference (raw LiDAR)
  radar_raw      radar target 1, as logged
  radar_median   median of the last MEDIAN_N detections (0.5 s)
  radar_kalman   constant-velocity Kalman filter with Mahalanobis gating (details in kalman())
  radar_kal_room Kalman + room check: readings outside room.csv are treated as rejected
                 (only if room.csv exists in the session folder: columns x_m,y_m, wall corners in order)

Outputs (in the session folder, all starting "filters_")
  filters_summary.csv   error and detection per method x condition
  filters_zones.csv     zone accuracy per method, with SHORT_S (nudges) and LONG_S (descriptor) smoothing
  filters_latency.csv   delay vs the camera per method
  filters_sweep.csv     Kalman settings tried one at a time (change one variable at a time)
  filters_errors.png, filters_zones.png, filters_pray.png
"""
import os
import sqlite3
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.path import Path

# ---------------- settings ----------------
RADAR_DB = r"C:\SIoT\SIoT_submission\siot_radar.db"
TRIM_S = 1.0                 # ignore first/last second of each trial
MEDIAN_N = 5                 # median filter length (detections)
SHORT_S, LONG_S = 5.0, 20.0  # zone majority-vote windows: nudges vs daily descriptor

# Kalman filter (positions in metres, sensor's own coordinates)
KF = dict(
    sigma_meas=0.15,         # radar position noise (m): about its jitter when you stand still
    sigma_acc=1.0,           # how quickly a person can change speed (m/s^2)
    gate_chi2=9.21,          # reject a reading if its Mahalanobis distance^2 > this (99% for 2-D)
    reset_gap_s=5.0,         # no reading for this long -> start a fresh track
    max_speed=2.0,           # cap on estimated speed (m/s) so the track can't drift away while coasting
    coast_tau_s=0.5,         # while no reading is accepted, speed decays with this time constant
    reinit_n=10,             # this many readings in a row rejected (1 s) -> restart the track on them
)
SWEEP = {                    # each line changes ONE setting, the rest stay as in KF
    "sigma_meas": [0.08, 0.15, 0.30],
    "sigma_acc": [0.5, 1.0, 2.0],
    "gate_chi2": [5.99, 9.21, 13.8],
    "reinit_n": [5, 10, 20],
}

COLORS = {"lidar": "#257de0", "radar_raw": "#f47230", "radar_median": "#00b894",
          "radar_kalman": "#f2a600", "radar_kal_room": "#ee7fac"}
MARKERS = {"lidar": "o", "radar_raw": "^", "radar_median": "s", "radar_kalman": "D", "radar_kal_room": "v"}
CONDITIONS = ["stand", "sit", "lie", "pray", "active", "walk", "walk_cam"]

# ---------------- load ----------------
SESSION = sys.argv[1]
labels = pd.read_csv(f"{SESSION}/labels.csv", dtype={"target": str, "posture": str})
marks = pd.read_csv(f"{SESSION}/marks.csv", dtype={"id": str}).set_index("id")
lidar = pd.read_csv(f"{SESSION}/lidar.csv")
cam = (pd.read_csv(f"{SESSION}/camera_gt.csv").sort_values("pc_time")
       if os.path.exists(f"{SESSION}/camera_gt.csv") else None)
zones = (pd.read_csv(f"{SESSION}/zones.csv", dtype={"zone": str})
         if os.path.exists(f"{SESSION}/zones.csv") else None)
room = (pd.read_csv(f"{SESSION}/room.csv")[["x_m", "y_m"]].to_numpy(float)
        if os.path.exists(f"{SESSION}/room.csv") else None)

t_min, t_max = labels.t_start.min() - 5, labels.t_end.max() + 5
db = sqlite3.connect(f"file:{RADAR_DB}?mode=ro", uri=True)
radar = pd.read_sql("SELECT * FROM radar WHERE pc_time BETWEEN ? AND ? ORDER BY pc_time",
                    db, params=(t_min, t_max))
db.close()
print(f"{len(labels)} trials | {len(lidar)} LiDAR frames | {len(radar)} radar frames | "
      f"camera: {'yes' if cam is not None else 'no'} | zones: {'yes' if zones is not None else 'no'} | "
      f"room.csv: {'yes' if room is not None else 'no'}")


def zone_poly(z):
    if "corners" in zones and isinstance(z.get("corners"), str) and z["corners"].strip():
        return np.array([[float(v) for v in p.split()] for p in z["corners"].split("|")])
    return np.array([[z.x_min, z.y_min], [z.x_max, z.y_min], [z.x_max, z.y_max], [z.x_min, z.y_max]])


if zones is not None:
    zones["poly"] = [zone_poly(z) for _, z in zones.iterrows()]


# ---------------- helpers (same maths as e1_analysis.py) ----------------
def window(df, row):
    return df[(df.t >= row.t_start + TRIM_S) & (df.t <= row.t_end - TRIM_S)]


def mark_xy(m):
    return marks.loc[m, ["x_m", "y_m"]].to_numpy(float)


def fit_affine(src, dst):
    P, *_ = np.linalg.lstsq(np.c_[src, np.ones(len(src))], dst, rcond=None)
    return P


def apply_affine(P, pts):
    return np.c_[pts, np.ones(len(pts))] @ P


def calibrate(df):
    stand = labels[(labels.kind == "static") & (labels.posture == "stand")]
    cal = []
    for _, r in stand.iterrows():
        w = window(df, r)
        pts = w.loc[w.detected, ["sx", "sy"]].to_numpy()
        if len(pts) >= 10:
            cal.append((r.trial, np.median(pts, axis=0), mark_xy(r.target)))
    if len(cal) < 4:
        return None, {}
    src, dst = np.array([c[1] for c in cal]), np.array([c[2] for c in cal])
    loo = {c[0]: fit_affine(src[np.arange(len(cal)) != i], dst[np.arange(len(cal)) != i])
           for i, c in enumerate(cal)}
    return fit_affine(src, dst), loo


def dist_to_segment(p, a, b):
    ab = b - a
    s = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(p - (a + s[:, None] * ab), axis=1)


def camera_at(t, trial):
    c = cam[cam.trial == trial]
    if len(c) < 2:
        return np.full((len(t), 2), np.nan)
    ct = c.pc_time.to_numpy()
    xy = np.c_[np.interp(t, ct, c.x_m), np.interp(t, ct, c.y_m)]
    j = np.clip(np.searchsorted(ct, t), 1, len(ct) - 1)
    xy[(ct[j] - ct[j - 1] > 0.6) | (t < ct[0]) | (t > ct[-1])] = np.nan
    return xy


def zone_of(pts):
    out = np.full(len(pts), "none", dtype=object)
    for _, z in zones.iloc[::-1].iterrows():
        out[Path(z.poly).contains_points(pts, radius=1e-9)] = z.zone
    return out


def smooth_majority(t, z, window_s):
    out = z.copy()
    for i in range(len(t)):
        lo = np.searchsorted(t, t[i] - window_s / 2)
        hi = np.searchsorted(t, t[i] + window_s / 2, side="right")
        v, c = np.unique(z[lo:hi], return_counts=True)
        out[i] = v[np.argmax(c)]
    return out


# ---------------- filters ----------------
def median_filter(df, n=MEDIAN_N):
    out = df.copy()
    d = out.detected.to_numpy()
    for c in ("sx", "sy"):
        out.loc[d, c] = out.loc[d, c].rolling(n, min_periods=1).median().to_numpy()
    return out


def kalman(df, sigma_meas, sigma_acc, gate_chi2, reset_gap_s, max_speed, coast_tau_s, reinit_n, reject=None):
    """Constant-velocity Kalman filter, run causally over the whole stream.

    State s = [x, y, vx, vy]. Each frame: PREDICT s = F s, P = F P F' + Q (Q from sigma_acc).
    If there is a reading z: innovation y = z - H s, S = H P H' + R (R = sigma_meas^2 I),
    Mahalanobis d^2 = y' S^-1 y. If d^2 <= gate_chi2 the reading is plausible, so UPDATE
    (K = P H' S^-1, s += K y, P = (I - K H) P); otherwise it is ignored as a jump. While readings
    are ignored or missing, P keeps growing and the speed decays (coast_tau_s), so the estimate
    stays put instead of drifting. If reinit_n readings in a row are rejected, they are no longer
    "a jump" but where you now are, so the track restarts on them. reject(z) -> True also ignores
    a reading (used for the room check). Output: the filtered position on frames that had a reading
    (frames with no reading stay 'missed', so detection rates are comparable)."""
    out = df.copy()
    t = out.t.to_numpy()
    zx, zy, det = out.sx.to_numpy(), out.sy.to_numpy(), out.detected.to_numpy()
    fx, fy = np.full(len(t), np.nan), np.full(len(t), np.nan)
    gated = np.zeros(len(t), bool)
    H = np.array([[1, 0, 0, 0], [0, 1, 0, 0]], float)
    R = np.eye(2) * sigma_meas ** 2
    s = P = None
    t_last = None
    t_upd = None
    n_rej = 0
    for i in range(len(t)):
        if s is not None:
            dt = t[i] - t_last
            if dt > reset_gap_s:
                s = None
            else:
                F = np.eye(4)
                F[0, 2] = F[1, 3] = dt
                G = np.array([[dt ** 2 / 2, 0], [0, dt ** 2 / 2], [dt, 0], [0, dt]])
                s = F @ s
                P = F @ P @ F.T + G @ G.T * sigma_acc ** 2
                if t_upd is not None and t[i] - t_upd > 0.15:        # coasting: let speed die away
                    s[2:] *= np.exp(-dt / coast_tau_s)
                sp = np.hypot(s[2], s[3])
                if sp > max_speed:
                    s[2:] *= max_speed / sp
        t_last = t[i]
        if not det[i]:
            continue
        z = np.array([zx[i], zy[i]])
        if s is None:                                  # start a track on this reading
            s = np.array([z[0], z[1], 0, 0], float)
            P = np.diag([sigma_meas ** 2] * 2 + [1.0, 1.0])
            t_upd, n_rej = t[i], 0
        else:
            y = z - H @ s
            S = H @ P @ H.T + R
            d2 = y @ np.linalg.solve(S, y)
            bad = d2 > gate_chi2 or (reject is not None and reject(z))
            if bad and n_rej + 1 >= reinit_n and not (reject is not None and reject(z)):
                s = np.array([z[0], z[1], 0, 0], float)          # you really are over there now
                P = np.diag([sigma_meas ** 2] * 2 + [1.0, 1.0])
                t_upd, n_rej = t[i], 0
            elif bad:
                gated[i] = True
                n_rej += 1
            else:
                K = P @ H.T @ np.linalg.inv(S)
                s = s + K @ y
                P = (np.eye(4) - K @ H) @ P
                t_upd, n_rej = t[i], 0
        fx[i], fy[i] = s[0], s[1]
    out["sx"], out["sy"] = fx, fy
    out["gated"] = gated
    return out


# ---------------- build methods ----------------
radar_raw = pd.DataFrame({"t": radar.pc_time.to_numpy(), "detected": radar.x1.notna().to_numpy(),
                          "sx": (radar.x1 / 1000).to_numpy(), "sy": (radar.y1 / 1000).to_numpy()})
methods = {
    "lidar": pd.DataFrame({"t": lidar.pc_time, "detected": lidar.detected == 1, "sx": lidar.X, "sy": lidar.Z}),
    "radar_raw": radar_raw,
    "radar_median": median_filter(radar_raw),
    "radar_kalman": kalman(radar_raw, **KF),
}

if room is not None:
    # The room check needs positions in room coordinates, so convert each reading with the
    # raw radar calibration first (all standing marks) and test it against the room outline.
    P_room, _ = calibrate(radar_raw)
    room_path = Path(room)
    methods["radar_kal_room"] = kalman(
        radar_raw, **KF, reject=lambda z: not room_path.contains_point(apply_affine(P_room, z[None, :])[0]))


# ---------------- scoring ----------------
def score(name, df):
    """-> (per-frame error rows, zone rows, mean room positions for prayer plot)"""
    P_all, P_loo = calibrate(df)
    errs, zrows = [], []
    if P_all is None:
        print(f"{name}: not enough standing marks detected")
        return errs, zrows
    for _, r in labels.iterrows():
        if r.kind == "empty":
            continue
        w = window(df, r)
        d = w[w.detected]
        cond = r.posture
        P = P_loo.get(r.trial, P_all)
        pts = apply_affine(P, d[["sx", "sy"]].to_numpy()) if len(d) else np.empty((0, 2))
        if len(d):
            if r.kind == "static":
                e = np.linalg.norm(pts - mark_xy(r.target), axis=1)
            else:
                a, b = r.target.split("-")
                e = dist_to_segment(pts, mark_xy(a), mark_xy(b))
                if cam is not None:
                    gt = camera_at(d.t.to_numpy(), r.trial)
                    ok = ~np.isnan(gt[:, 0])
                    errs += [(name, "walk_cam", v) for v in np.linalg.norm(pts[ok] - gt[ok], axis=1)]
            errs += [(name, cond, v) for v in e]
        # zones: every frame in the window; missed frames hold the last zone
        if zones is not None and len(w):
            tw = w.t.to_numpy()
            if r.kind == "static":
                true_z = np.full(len(w), zone_of(mark_xy(r.target)[None, :])[0], dtype=object)
            elif cam is not None:
                gt = camera_at(tw, r.trial)
                ok = ~np.isnan(gt[:, 0])
                true_z = np.full(len(w), "?", dtype=object)
                true_z[ok] = zone_of(gt[ok])
            else:
                continue
            raw = np.full(len(w), "missed", dtype=object)
            if len(d):
                raw[w.detected.to_numpy()] = zone_of(pts)
            held = pd.Series(np.where(raw == "missed", None, raw)).ffill().fillna("missed").to_numpy()
            short = smooth_majority(tw, held, SHORT_S)
            long_ = smooth_majority(tw, held, LONG_S)
            for k in range(len(w)):
                if true_z[k] != "?":
                    zrows.append((name, cond, true_z[k], held[k], short[k], long_[k]))
    return errs, zrows


def detection_rates(name, df):
    rows = []
    for _, r in labels.iterrows():
        w = window(df, r)
        cond = "empty" if r.kind == "empty" else r.posture
        rows.append((name, cond, w.detected.mean() if len(w) else np.nan))
    return rows


all_err, all_zone, all_det = [], [], []
for name, df in methods.items():
    e, z = score(name, df)
    all_err += e
    all_zone += z
    all_det += detection_rates(name, df)

E = pd.DataFrame(all_err, columns=["method", "condition", "err"])
summary = (E.groupby(["condition", "method"]).err
           .agg(frames="size", median_err_m="median",
                p95_err_m=lambda v: np.percentile(v, 95), rmse_m=lambda v: np.sqrt((v ** 2).mean())))
det = pd.DataFrame(all_det, columns=["method", "condition", "detection_rate"]).groupby(
    ["condition", "method"]).detection_rate.mean()
summary = summary.join(det, how="outer")
order = {c: i for i, c in enumerate(["empty"] + CONDITIONS)}
summary = summary.sort_index(level=0, key=lambda idx: idx.map(lambda c: order.get(c, 99)))
summary.to_csv(f"{SESSION}/filters_summary.csv", float_format="%.3f")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)
print("\nError by condition (m):\n", summary.round(3))

if all_zone:
    Z = pd.DataFrame(all_zone, columns=["method", "condition", "true", "held", "short", "long"])
    zacc = pd.DataFrame({
        "held": (Z.held == Z.true).groupby(Z.method).mean(),
        f"smoothed_{SHORT_S:.0f}s": (Z["short"] == Z.true).groupby(Z.method).mean(),
        f"smoothed_{LONG_S:.0f}s": (Z["long"] == Z.true).groupby(Z.method).mean(),
    }).reindex(methods.keys())
    zacc.to_csv(f"{SESSION}/filters_zones.csv", float_format="%.3f")
    print("\nZone accuracy (share of frames in the right zone):\n", zacc.round(3))

if "radar_kalman" in methods:
    g = methods["radar_kalman"]
    print(f"\nKalman ignored {g.gated.sum()} of {g.detected.sum()} radar readings "
          f"({100 * g.gated.sum() / max(g.detected.sum(), 1):.1f}%) as implausible jumps")


# ---------------- delay vs camera ----------------
def best_lag(df):
    P_all, _ = calibrate(df)
    if P_all is None or cam is None:
        return np.nan, np.nan, np.nan
    lags = np.round(np.arange(-0.5, 1.51, 0.05), 2)
    walks = labels[labels.kind == "walk"]
    curve = []
    for lag in lags:
        es = []
        for _, r in walks.iterrows():
            d = window(df, r)
            d = d[d.detected]
            if not len(d):
                continue
            pts = apply_affine(P_all, d[["sx", "sy"]].to_numpy())
            gt = camera_at(d.t.to_numpy() - lag, r.trial)
            ok = ~np.isnan(gt[:, 0])
            es.append(np.linalg.norm(pts[ok] - gt[ok], axis=1))
        curve.append(np.median(np.concatenate(es)) if es else np.nan)
    curve = np.array(curve)
    i = np.nanargmin(curve)
    return lags[i], curve[lags == 0][0], curve[i]


if cam is not None:
    lat = pd.DataFrame([(n, *best_lag(df)) for n, df in methods.items()],
                       columns=["method", "best_lag_s", "median_err_at_0s_m", "median_err_at_best_m"])
    lat.to_csv(f"{SESSION}/filters_latency.csv", index=False, float_format="%.3f")
    print("\nDelay vs camera (positive = reports late):\n", lat.round(3).to_string(index=False))

# ---------------- sweep: one Kalman setting at a time ----------------
sweep_rows = []
for param, values in SWEEP.items():
    for v in values:
        settings = {**KF, param: v}
        e, _ = score("sweep", kalman(radar_raw, **settings))
        es = pd.DataFrame(e, columns=["m", "condition", "err"])
        row = {"changed": param, "value": v}
        for c in ("stand", "pray", "walk"):
            x = es[es.condition == c].err
            row[f"{c}_median"] = x.median() if len(x) else np.nan
            row[f"{c}_p95"] = np.percentile(x, 95) if len(x) else np.nan
        sweep_rows.append(row)
sweep = pd.DataFrame(sweep_rows)
sweep.to_csv(f"{SESSION}/filters_sweep.csv", index=False, float_format="%.3f")
print("\nKalman settings, one changed at a time (m):\n", sweep.round(3).to_string(index=False))


# ---------------- figures ----------------
def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#333333"})
names = list(methods.keys())

# 1. error by condition, one box per method
conds = [c for c in CONDITIONS if c in set(E.condition)]
fig, ax = plt.subplots(figsize=(8, 4.2))
width = 0.8 / len(names)
for j, n in enumerate(names):
    data = [E[(E.method == n) & (E.condition == c)].err.to_numpy() for c in conds]
    keep = [k for k, d in enumerate(data) if len(d)]
    if not keep:
        continue
    pos = [k + (j - (len(names) - 1) / 2) * width for k in keep]
    bp = ax.boxplot([data[k] for k in keep], positions=pos, widths=width * 0.85, patch_artist=True,
                    showfliers=False, medianprops={"color": "#333333"})
    for b in bp["boxes"]:
        b.set(facecolor=COLORS[n], edgecolor="white", linewidth=1.5)
    ax.plot([], [], "s", color=COLORS[n], label=n)
ax.set_xticks(range(len(conds)), conds)
ax.set_ylabel("position error (m)")
ax.set_title("Radar filtering: error by condition (boxes = middle 50%)", loc="left")
ax.legend(frameon=False, ncol=3)
style(ax)
fig.tight_layout()
fig.savefig(f"{SESSION}/filters_errors.png", dpi=200)

# 2. zone accuracy per method: held / short / long smoothing
if all_zone:
    fig, ax = plt.subplots(figsize=(7, 3.8))
    cols = list(zacc.columns)
    w = 0.8 / len(names)
    for j, n in enumerate(names):
        xs = np.arange(len(cols)) + (j - (len(names) - 1) / 2) * w
        vals = zacc.loc[n, cols].to_numpy() * 100
        ax.bar(xs, vals, w * 0.9, color=COLORS[n], label=n)
        for x, v in zip(xs, vals):
            ax.annotate(f"{v:.0f}", (x, v), xytext=(0, 2), textcoords="offset points",
                        ha="center", fontsize=7, color="#333333")
    ax.set_xticks(range(len(cols)), cols)
    ax.set_ylim(0, 125)
    ax.set_yticks(range(0, 101, 20))
    ax.set_ylabel("frames in the right zone (%)")
    ax.set_title("Zone accuracy by method and smoothing window", loc="left")
    ax.legend(frameon=False, ncol=len(names), loc="upper center", fontsize=8)
    style(ax)
    fig.tight_layout()
    fig.savefig(f"{SESSION}/filters_zones.png", dpi=200)

# 3. prayer trial: distance from the radar over time, raw vs each filter
pray = labels[labels.posture == "pray"]
if len(pray):
    r = pray.iloc[0]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for n in [m for m in names if m.startswith("radar")]:
        d = methods[n]
        d = d[(d.t >= r.t_start) & (d.t <= r.t_end) & d.detected]
        ax.plot(d.t - r.t_start, np.hypot(d.sx, d.sy), color=COLORS[n], linewidth=1.5, label=n)
    ax.set_xlabel("time in prayer trial (s)")
    ax.set_ylabel("distance from radar (m)")
    ax.set_title("Prayer trial: what each filter does to the radar jumps", loc="left")
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(f"{SESSION}/filters_pray.png", dpi=200)

print(f"\nSaved filters_* tables and figures in {SESSION}")