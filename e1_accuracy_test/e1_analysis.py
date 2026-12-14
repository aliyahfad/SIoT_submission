r"""E1 analysis: radar vs LiDAR tracking accuracy against the floor marks.

    lidar-env\Scripts\python e1_analysis.py e1_data\session_YYYYMMDD_HHMM
(needs: pip install pandas matplotlib, inside lidar-env)

What it does
1. Cuts each sensor's frames into the labelled trial windows (same laptop clock).
2. Calibrates each sensor into room coordinates with the SAME method: a 2D affine fit
   from the sensor's own (x, forward) to the room (x, y), using the standing marks.
   Each standing mark is scored with a fit that left that mark out (leave-one-out),
   so a sensor is never graded on a point it was calibrated on.
3. Per trial and sensor: detection rate, position error (mean, median, 95th pct, RMSE),
   jitter while still, ghost targets (radar), and for walks the distance from the line
   and the longest gap in tracking.
4. If camera_gt.csv exists (from e1_label.py): walk error against the camera position
   at the same moment ("walk_cam"), and each sensor's delay: the time shift that best lines
   its walk track up with the camera (e1_latency.csv, e1_latency.png).
6. For each prayer trial: LiDAR body height vs radar range over time (e1_pray_timeseries.png),
   to see what the radar does when you are low down.
5. If zones.csv exists: which zone each frame is placed in vs the true zone, three ways:
   raw (a missed frame counts as wrong), held (a missed frame keeps the last zone),
   held + smoothed (5 s majority vote) - the last is what a descriptor would actually use.

Outputs in the session folder: e1_trials.csv, e1_summary.csv, e1_map.png,
e1_errors.png, e1_detection.png, and with zones: e1_zones.csv, e1_zone_confusion.png.
"""
import os
import sqlite3
import sys

import matplotlib.pyplot as plt
from matplotlib.path import Path
import numpy as np
import pandas as pd

RADAR_DB = r"C:\SIoT\SIoT_submission\siot_radar.db"
TRIM_S = 1.0                      # ignore the first/last second of every trial
COLORS = {"lidar": "#257de0", "radar": "#f47230"}
MARKERS = {"lidar": "o", "radar": "^"}
CONDITIONS = ["stand", "sit", "lie", "pray", "active", "walk", "walk_cam"]
SMOOTH_S = 5.0                    # majority-vote window for zone smoothing

SESSION = sys.argv[1]
labels = pd.read_csv(f"{SESSION}/labels.csv", dtype={"target": str, "posture": str})
marks = pd.read_csv(f"{SESSION}/marks.csv", dtype={"id": str}).set_index("id")
lidar = pd.read_csv(f"{SESSION}/lidar.csv")
zones = (pd.read_csv(f"{SESSION}/zones.csv", dtype={"zone": str})
         if os.path.exists(f"{SESSION}/zones.csv") else None)
cam = (pd.read_csv(f"{SESSION}/camera_gt.csv").sort_values("pc_time")
       if os.path.exists(f"{SESSION}/camera_gt.csv") else None)
if zones is not None:
    # Each zone is a polygon: either a "corners" column ("x y|x y|x y|...", any shape,
    # e.g. a diagonal prayer mat) or x_min/x_max/y_min/y_max (a grid-aligned rectangle).
    def _corners(z):
        if "corners" in zones and isinstance(z.get("corners"), str) and z["corners"].strip():
            return np.array([[float(v) for v in p.split()] for p in z["corners"].split("|")])
        return np.array([[z.x_min, z.y_min], [z.x_max, z.y_min], [z.x_max, z.y_max], [z.x_min, z.y_max]])
    zones["poly"] = [_corners(z) for _, z in zones.iterrows()]
print(f"zones: {'yes' if zones is not None else 'no zones.csv'} | "
      f"camera ground truth: {'yes, %d points' % len(cam) if cam is not None else 'no camera_gt.csv'}")

t_min, t_max = labels.t_start.min() - 5, labels.t_end.max() + 5
db = sqlite3.connect(f"file:{RADAR_DB}?mode=ro", uri=True)
radar = pd.read_sql("SELECT * FROM radar WHERE pc_time BETWEEN ? AND ?", db, params=(t_min, t_max))
db.close()
print(f"{len(labels)} trials | {len(lidar)} LiDAR frames | {len(radar)} radar frames")

# Each sensor as: t, detected, sx (sideways, m), sy (forward, m)
sensors = {
    "lidar": pd.DataFrame({"t": lidar.pc_time, "detected": lidar.detected == 1,
                           "sx": lidar.X, "sy": lidar.Z, "n_targets": lidar.detected}),
    "radar": pd.DataFrame({"t": radar.pc_time, "detected": radar.x1.notna(),
                           "sx": radar.x1 / 1000, "sy": radar.y1 / 1000,
                           "n_targets": radar[["x1", "x2", "x3"]].notna().sum(axis=1)}),
}




def window(df, row):
    return df[(df.t >= row.t_start + TRIM_S) & (df.t <= row.t_end - TRIM_S)]


def mark_xy(mark_id):
    return marks.loc[mark_id, ["x_m", "y_m"]].to_numpy(float)


def fit_affine(src, dst):
    A = np.c_[src, np.ones(len(src))]
    P, *_ = np.linalg.lstsq(A, dst, rcond=None)
    return P                                   # 3x2


def apply_affine(P, pts):
    return np.c_[pts, np.ones(len(pts))] @ P


def dist_to_segment(p, a, b):
    ab = b - a
    s = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(p - (a + s[:, None] * ab), axis=1)


def zone_of(pts):
    """Name of the first zone each point falls in, or 'none'."""
    out = np.full(len(pts), "none", dtype=object)
    for _, z in zones.iloc[::-1].iterrows():          # reversed so the first listed zone wins
        inside = Path(z.poly).contains_points(pts, radius=1e-9)
        out[inside] = z.zone
    return out


def camera_at(t, trial):
    """Camera ground-truth position at times t (linear interpolation, NaN in gaps > 0.6 s)."""
    c = cam[cam.trial == trial]
    if len(c) < 2:
        return np.full((len(t), 2), np.nan)
    ct = c.pc_time.to_numpy()
    xy = np.c_[np.interp(t, ct, c.x_m), np.interp(t, ct, c.y_m)]
    j = np.clip(np.searchsorted(ct, t), 1, len(ct) - 1)
    gap = (ct[j] - ct[j - 1] > 0.6) | (t < ct[0]) | (t > ct[-1])
    xy[gap] = np.nan
    return xy


def smooth_majority(t, z, half=SMOOTH_S / 2):
    out = z.copy()
    for i in range(len(t)):
        lo, hi = np.searchsorted(t, t[i] - half), np.searchsorted(t, t[i] + half, side="right")
        vals, counts = np.unique(z[lo:hi], return_counts=True)
        out[i] = vals[np.argmax(counts)]
    return out


def add_zone_rows(name, r, cond, w, pts):
    """Zone per frame in the window (detected or not) vs the true zone. pts = room points of detected frames."""
    if zones is None or not len(w):
        return
    tw = w.t.to_numpy()
    if r.kind == "static":
        true_z = np.full(len(w), zone_of(mark_xy(r.target)[None, :])[0], dtype=object)
    elif cam is not None:
        true_z = np.full(len(w), "?", dtype=object)
        gt = camera_at(tw, r.trial)
        ok = ~np.isnan(gt[:, 0])
        true_z[ok] = zone_of(gt[ok])
    else:
        return
    raw = np.full(len(w), "missed", dtype=object)
    if len(pts):
        raw[w.detected.to_numpy()] = zone_of(pts)
    held = pd.Series(np.where(raw == "missed", None, raw)).ffill().fillna("missed").to_numpy()
    smooth = smooth_majority(tw, held)
    for k in range(len(w)):
        if true_z[k] != "?":
            zone_rows.append((name, r.trial, cond, true_z[k], raw[k], held[k], smooth[k]))


def calibrate(df):
    """Fit on standing marks. Returns (fit on all, {trial: leave-one-out fit}, used trial ids)."""
    stand = labels[(labels.kind == "static") & (labels.posture == "stand")]
    cal = []
    for _, r in stand.iterrows():
        w = window(df, r)
        pts = w.loc[w.detected, ["sx", "sy"]].to_numpy()
        if len(pts) >= 10:
            cal.append((r.trial, np.median(pts, axis=0), mark_xy(r.target)))
    if len(cal) < 3:
        return None, {}, []
    src = np.array([c[1] for c in cal])
    dst = np.array([c[2] for c in cal])
    P_all = fit_affine(src, dst)
    P_loo = {}
    if len(cal) >= 4:
        for i, c in enumerate(cal):
            keep = np.arange(len(cal)) != i
            P_loo[c[0]] = fit_affine(src[keep], dst[keep])
            d = dst[keep] - dst[keep].mean(axis=0)
            if np.linalg.svd(d, compute_uv=False)[-1] < 0.15 * np.sqrt(keep.sum()):
                print(f"   WARNING: without {c[0]} the other standing marks are nearly in a line -"
                      f" its leave-one-out error will be unreliable. Use more, well-spread marks.")
    return P_all, P_loo, [c[0] for c in cal]


trial_rows, frame_errors, est_points, walk_points, zone_rows = [], [], [], [], []
for name, df in sensors.items():
    P_all, P_loo, cal_ids = calibrate(df)
    print(f"{name}: calibrated on {len(cal_ids)} standing marks"
          + ("" if P_all is not None else "  -> NOT ENOUGH, no positions for this sensor"))
    for _, r in labels.iterrows():
        w = window(df, r)
        d = w[w.detected]
        cond = "empty" if r.kind == "empty" else r.posture
        res = {"sensor": name, "trial": r.trial, "condition": cond, "target": r.target,
               "frames": len(w), "detection_rate": len(d) / max(len(w), 1)}
        if name.startswith("radar"):
            res["ghost_rate"] = float((w.n_targets > 1).mean()) if len(w) else np.nan
        if r.kind == "empty" or not len(d) or P_all is None:
            trial_rows.append(res)
            if r.kind != "empty":
                add_zone_rows(name, r, cond, w, np.empty((0, 2)))   # all frames count as missed
            continue

        in_loo = r.trial in P_loo
        P = P_loo[r.trial] if in_loo else P_all
        res["calibration"] = ("leave-one-out" if in_loo
                              else "in-fit" if r.trial in cal_ids else "all standing marks")
        pts = apply_affine(P, d[["sx", "sy"]].to_numpy())

        if r.kind == "static":
            true = mark_xy(r.target)
            err = np.linalg.norm(pts - true, axis=1)
            res["jitter_m"] = float(np.linalg.norm(pts - pts.mean(axis=0), axis=1).mean())
            res["bias_m"] = float(np.linalg.norm(pts.mean(axis=0) - true))
            est_points.append((name, r.target, *pts.mean(axis=0)))
        else:                                   # walk
            a, b = r.target.split("-")
            err = dist_to_segment(pts, mark_xy(a), mark_xy(b))
            times = np.r_[r.t_start + TRIM_S, d.t.to_numpy(), r.t_end - TRIM_S]
            res["longest_gap_s"] = float(np.diff(times).max())
            walk_points.append((name, pts))
            if cam is not None:
                gt = camera_at(d.t.to_numpy(), r.trial)
                ok = ~np.isnan(gt[:, 0])
                if ok.any():
                    cerr = np.linalg.norm(pts[ok] - gt[ok], axis=1)
                    res.update(cam_median_err_m=np.median(cerr), cam_p95_err_m=np.percentile(cerr, 95))
                    frame_errors += [(name, "walk_cam", e) for e in cerr]

        res.update(mean_err_m=err.mean(), median_err_m=np.median(err),
                   p95_err_m=np.percentile(err, 95), rmse_m=np.sqrt((err ** 2).mean()))
        frame_errors += [(name, cond, e) for e in err]
        trial_rows.append(res)

        add_zone_rows(name, r, cond, w, pts)

trials = pd.DataFrame(trial_rows)
trials.to_csv(f"{SESSION}/e1_trials.csv", index=False, float_format="%.3f")

# ---------- summary: pooled over frames, per sensor x condition ----------
fe = pd.DataFrame(frame_errors, columns=["sensor", "condition", "err"])
summary = (fe.groupby(["condition", "sensor"]).err
           .agg(frames="size", median_err_m="median",
                p95_err_m=lambda e: np.percentile(e, 95),
                rmse_m=lambda e: np.sqrt((e ** 2).mean())))
summary = summary.join(trials.groupby(["condition", "sensor"]).detection_rate.mean(), how="outer")
if "ghost_rate" in trials:
    summary = summary.join(trials.groupby(["condition", "sensor"]).ghost_rate.mean())
summary.to_csv(f"{SESSION}/e1_summary.csv", float_format="%.3f")
pd.set_option("display.width", 160)
pd.set_option("display.max_columns", 20)
print("\n", summary.round(3))


# ---------- figures ----------
def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#333333"})

# 1. Room map: true marks, each sensor's mean estimate, walk traces
fig, ax = plt.subplots(figsize=(7, 6))
if zones is not None:
    for _, z in zones.iterrows():
        ax.add_patch(plt.Polygon(z.poly, closed=True, facecolor="#f0f0f0", edgecolor="#9c9c9c",
                                 linewidth=1, zorder=0))
        top = z.poly[np.argmax(z.poly[:, 1])]                  # label just above the zone's top corner
        ax.text(top[0], top[1] + 0.03, z.zone, ha="center", va="bottom", fontsize=8, color="#6b6b6b")
for name, pts in walk_points:
    ax.plot(pts[:, 0], pts[:, 1], color=COLORS[name], linewidth=1, alpha=0.35)
for a_b in labels.loc[labels.kind == "walk", "target"].unique():
    a, b = (mark_xy(m) for m in a_b.split("-"))
    ax.plot([a[0], b[0]], [a[1], b[1]], color="#333333", linewidth=2, linestyle="--")
for mid, row in marks.iterrows():
    ax.plot(row.x_m, row.y_m, "x", color="#333333", markersize=10, markeredgewidth=2)
    ax.annotate(mid, (row.x_m, row.y_m), xytext=(6, 6), textcoords="offset points", color="#333333")
for name in sensors:
    first = True
    for n, mid, ex, ey in est_points:
        if n != name:
            continue
        tx, ty = mark_xy(mid)
        ax.plot([tx, ex], [ty, ey], color=COLORS[name], linewidth=1)
        ax.plot(ex, ey, MARKERS[name], color=COLORS[name], markersize=8,
                markeredgecolor="white", markeredgewidth=1.5, label=name if first else None)
        first = False
ax.set_aspect("equal")
ax.set_xlabel("room x (m)")
ax.set_ylabel("room y (m)")
ax.set_title("E1: mean estimated position per mark (x = true mark)", loc="left")
ax.legend(frameon=False)
style(ax)
fig.tight_layout()
fig.savefig(f"{SESSION}/e1_map.png", dpi=200)

# 2. Error distribution by condition and sensor
fig, ax = plt.subplots(figsize=(7, 4))
conds = [c for c in CONDITIONS if c in set(fe.condition)]
width = 0.8 / len(sensors)
for j, name in enumerate(sensors):
    data = [fe[(fe.sensor == name) & (fe.condition == c)].err.to_numpy() for c in conds]
    pos = [i + (j - (len(sensors) - 1) / 2) * width for i in range(len(conds))]
    keep = [k for k, d in enumerate(data) if len(d)]
    if not keep:
        continue
    bp = ax.boxplot([data[k] for k in keep], positions=[pos[k] for k in keep], widths=width * 0.85,
                    patch_artist=True, showfliers=False, medianprops={"color": "#333333"})
    for box in bp["boxes"]:
        box.set(facecolor=COLORS[name], edgecolor="white", linewidth=2)
    ax.plot([], [], "s", color=COLORS[name], label=name)
ax.set_xticks(range(len(conds)), conds)
ax.set_ylabel("position error (m)")
ax.set_title("E1: error by condition (boxes = middle 50%, whiskers excl. outliers)", loc="left")
ax.legend(frameon=False)
style(ax)
fig.tight_layout()
fig.savefig(f"{SESSION}/e1_errors.png", dpi=200)

# 3. Detection rate by condition and sensor
fig, ax = plt.subplots(figsize=(7, 4))
det = trials.groupby(["condition", "sensor"]).detection_rate.mean().unstack()
order = [c for c in ["empty"] + CONDITIONS if c in det.index]
for j, name in enumerate(sensors):
    if name not in det:
        continue
    vals = det.loc[order, name].to_numpy()
    xs = np.arange(len(order)) + (j - (len(sensors) - 1) / 2) * width
    ax.bar(xs, vals * 100, width * 0.9, color=COLORS[name], label=name)
    for x, v in zip(xs, vals):
        ax.annotate(f"{v * 100:.0f}%", (x, v * 100), xytext=(0, 3), textcoords="offset points",
                    ha="center", fontsize=8, color="#333333")
ax.set_xticks(range(len(order)), order)
ax.set_ylabel("frames with a target (%)")
ax.set_ylim(0, 110)
ax.set_title("E1: detection rate (for 'empty', any detection is a false positive)", loc="left")
ax.legend(frameon=False)
style(ax)
fig.tight_layout()
fig.savefig(f"{SESSION}/e1_detection.png", dpi=200)

# ---------- zones ----------
if zone_rows:
    zr = pd.DataFrame(zone_rows, columns=["sensor", "trial", "condition", "true", "raw", "held", "smoothed"])
    acc = (zr.assign(raw_ok=zr.raw == zr.true, held_ok=zr.held == zr.true, smooth_ok=zr.smoothed == zr.true)
           .groupby(["sensor", "true"])[["raw_ok", "held_ok", "smooth_ok"]].mean())
    overall = (zr.assign(raw_ok=zr.raw == zr.true, held_ok=zr.held == zr.true, smooth_ok=zr.smoothed == zr.true)
               .groupby("sensor")[["raw_ok", "held_ok", "smooth_ok"]].mean())
    overall.index = pd.MultiIndex.from_tuples([(s, "ALL") for s in overall.index], names=acc.index.names)
    zone_acc = pd.concat([acc, overall]).sort_index()
    zone_acc.columns = ["raw_accuracy", "held_accuracy", "smoothed_accuracy"]
    zone_acc.to_csv(f"{SESSION}/e1_zones.csv", float_format="%.3f")
    print("\nZone accuracy (share of frames placed in the right zone):\n", zone_acc.round(3))

    # confusion matrices (smoothed), one per sensor, rows = true zone, % of row
    names = list(zones.zone)
    true_order = [z for z in names + ["none"] if z in set(zr.true)]
    pred_order = names + ["none", "missed"]
    fig, axes = plt.subplots(1, len(sensors), figsize=(6.5 * len(sensors), 0.55 * len(true_order) + 2.2))
    for ax, name in zip(np.atleast_1d(axes), sensors):
        s = zr[zr.sensor == name]
        m = pd.crosstab(s.true, s.smoothed).reindex(index=true_order, columns=pred_order, fill_value=0)
        pct = m.div(m.sum(axis=1).replace(0, 1), axis=0) * 100
        ax.imshow(pct.to_numpy(), cmap="Blues", vmin=0, vmax=100, aspect="auto")
        for (i, j), v in np.ndenumerate(pct.to_numpy()):
            if v >= 0.5:
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8,
                        color="white" if v > 60 else "#333333")
        ax.set_xticks(range(len(pred_order)), pred_order, rotation=45, ha="right")
        ax.set_yticks(range(len(true_order)), true_order)
        ax.set_xlabel("zone the sensor said")
        ax.set_ylabel("true zone")
        ax.set_title(f"{name}: % of frames (held + {SMOOTH_S:.0f} s smoothing)", loc="left")
    fig.tight_layout()
    fig.savefig(f"{SESSION}/e1_zone_confusion.png", dpi=200)

# ---------- prayer: LiDAR body height vs radar range over time ----------
pray_trials = labels[labels.posture == "pray"]
if len(pray_trials):
    r = pray_trials.iloc[0]
    L = lidar[(lidar.pc_time >= r.t_start) & (lidar.pc_time <= r.t_end) & (lidar.detected == 1)]
    Rw = radar[(radar.pc_time >= r.t_start) & (radar.pc_time <= r.t_end) & radar.x1.notna()]
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(7, 4.6), sharex=True)
    a1.plot(L.pc_time - r.t_start, -L.Y, color=COLORS["lidar"], linewidth=1.5)       # Y points down
    a1.set_ylabel("LiDAR body height\n(m, relative)")
    a1.set_title(f"E1 {r.trial}: radar range jumps when the body is low", loc="left")
    a2.plot(Rw.pc_time - r.t_start, np.hypot(Rw.x1, Rw.y1) / 1000, color=COLORS["radar"], linewidth=1.5)
    a2.set_ylabel("radar range (m)")
    a2.set_xlabel("time in trial (s)")
    for ax in (a1, a2):
        style(ax)
    fig.tight_layout()
    fig.savefig(f"{SESSION}/e1_pray_timeseries.png", dpi=200)

# ---------- delay: shift each sensor's walk track in time to best match the camera ----------
if cam is not None and len(cam):
    lags = np.round(np.arange(-0.5, 1.51, 0.05), 2)
    lat_rows = []
    fig, ax = plt.subplots(figsize=(7, 4))
    for name, df in sensors.items():
        P_all = calibrate(df)[0]
        if P_all is None:
            continue
        walks = labels[labels.kind == "walk"]
        curve = []
        for lag in lags:
            errs = []
            for _, r in walks.iterrows():
                d = window(df, r)
                d = d[d.detected]
                if not len(d):
                    continue
                pts = apply_affine(P_all, d[["sx", "sy"]].to_numpy())
                gt = camera_at(d.t.to_numpy() - lag, r.trial)   # sensor at t saw you where you were at t - lag
                ok = ~np.isnan(gt[:, 0])
                errs.append(np.linalg.norm(pts[ok] - gt[ok], axis=1))
            e = np.concatenate(errs) if errs else np.array([np.nan])
            curve.append(np.median(e))
        curve = np.array(curve)
        best = lags[np.nanargmin(curve)]
        lat_rows.append({"sensor": name, "best_lag_s": best,
                         "median_err_at_0s_m": curve[lags == 0][0], "median_err_at_best_m": np.nanmin(curve)})
        ax.plot(lags, curve, color=COLORS[name], linewidth=2, label=f"{name} (best {best:+.2f} s)")
        ax.plot(best, np.nanmin(curve), MARKERS[name], color=COLORS[name], markersize=8,
                markeredgecolor="white", markeredgewidth=1.5)
    lat = pd.DataFrame(lat_rows)
    lat.to_csv(f"{SESSION}/e1_latency.csv", index=False, float_format="%.3f")
    print("\nDelay vs camera (positive = sensor reports late):\n", lat.round(3).to_string(index=False))
    ax.axvline(0, color="#9c9c9c", linewidth=1)
    ax.set_xlabel("time shift applied to sensor (s)")
    ax.set_ylabel("median walk error vs camera (m)")
    ax.set_title("E1: sensor delay - shift that best matches the camera", loc="left")
    ax.legend(frameon=False)
    style(ax)
    fig.tight_layout()
    fig.savefig(f"{SESSION}/e1_latency.png", dpi=200)

print(f"\nSaved results tables and figures in {SESSION}")