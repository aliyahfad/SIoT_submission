r"""E2 figure: what each sensor actually records about you, pose by pose, at one spot.

Records a few seconds of each pose with the LiDAR (depth only - the RGB camera is never
turned on) while radar_logger.py keeps logging, then draws one figure:
    top row     LiDAR: your depth silhouette for each pose (one frame from the middle)
    bottom row  radar: every radar point logged during that pose, on your floor plan

Run with the LiDAR environment, from the e2_privacy_test folder, radar_logger.py running:
    python e2_snapshot.py
Redraw the figure later without recording again:
    python e2_snapshot.py --plot results\snapshot_YYYYMMDD_HHMM

Saves to results/snapshot_YYYYMMDD_HHMM/:
    poses.csv           pose, start/end time
    silhouettes.npz     the depth silhouette per pose (masked depth only, no image)
    e2_what_sensors_see.png
The radar points are put on the floor plan with the calibration from your E1 session,
so the radar must not have moved since then.
"""
import os
import sqlite3
import sys
import time
import warnings
from datetime import datetime

import cv2
import matplotlib
import numpy as np
import pandas as pd

# ---------- settings ----------
RADAR_DB = r"C:\SIoT\SIoT_submission\siot_radar.db"
E1_SESSION = r"..\e1_accuracy_test\e1_data\session_20261213_0051"   # for marks, zones and radar calibration
SPOT = "D"                      # the mark you do every pose on (drawn as a cross)
POSES = [("stand", "Standing", "Stand still on the spot, facing the radar."),
         ("sit", "Sitting", "Sit on a chair placed on the spot."),
         ("lie", "Lying", "Lie on the floor with your torso over the spot."),
         ("prostrate", "Prostration", "Hold prostration on the spot.")]
POSE_SECONDS = 8                # recorded per pose
TRIM_S = 1.5                    # radar points from the first/last 1.5 s are left out (settling)
COUNTDOWN = 8                   # seconds to get into position after pressing Enter
EMPTY_COUNTDOWN = 15            # time to leave both sensors' view
OUT_ROOT = "results"
FG_THRESHOLD_M = 0.15           # same person detection as E1
MIN_BLOB_PIX = 1500
KERNEL = np.ones((5, 5), np.uint8)
LIDAR_COLOR, RADAR_COLOR = "#257de0", "#f47230"   # same colours as the E1 figures
ZOOM_M = 1.3                    # radar panels show this far around the spot (None = whole floor plan)


def beep(freq=1000, ms=200):
    try:
        import winsound
        winsound.Beep(freq, ms)
    except Exception:
        print("\a", end="", flush=True)


def check_radar():
    try:
        db = sqlite3.connect(f"file:{RADAR_DB}?mode=ro", uri=True)
        (last,) = db.execute("SELECT MAX(pc_time) FROM radar").fetchone()
        db.close()
    except Exception as e:
        print(f"!! Can't read the radar database: {e}")
        return False
    if last is None or time.time() - last > 15:
        print("!! The radar logger doesn't seem to be writing. Start radar_logger.py first.")
        return False
    print(f"Radar logger OK (last saved frame {time.time() - last:.0f} s ago)")
    return True


# ---------- recording ----------
def record(out):
    import pyrealsense2 as rs
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)   # depth only
    profile = pipe.start(cfg)
    scale = profile.get_device().first_depth_sensor().get_depth_scale()

    def depth_frame():
        f = pipe.wait_for_frames()
        return np.asanyarray(f.get_depth_frame().get_data()).astype(np.float32) * scale

    def detect(depth, bg):
        fg = (depth > 0) & (bg > 0) & ((bg - depth) > FG_THRESHOLD_M)
        fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, KERNEL)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
        if n <= 1:
            return None
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        return labels == i if stats[i, cv2.CC_STAT_AREA] >= MIN_BLOB_PIX else None

    def show(depth, mask, text):
        img = cv2.applyColorMap(cv2.convertScaleAbs(depth, alpha=255 / 4.0), cv2.COLORMAP_JET)
        img[depth == 0] = 0
        if mask is not None:
            img[mask] = (255, 255, 255)
        cv2.putText(img, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("E2 snapshot - LiDAR (white = you)", img)
        cv2.waitKey(1)

    try:
        input(f"\nBackground: press Enter, then leave both sensors' view within {EMPTY_COUNTDOWN} s.")
        t_end = time.time() + EMPTY_COUNTDOWN
        while time.time() < t_end:
            show(depth_frame(), None, f"leave the room: {t_end - time.time():.0f}")
        frames = []
        t_end = time.time() + 3
        while time.time() < t_end:
            d = depth_frame()
            d[d == 0] = np.nan
            frames.append(d)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            bg = np.nan_to_num(np.nanmedian(np.stack(frames), axis=0), nan=0.0)
        beep(600, 400)
        print("Background saved. Come back.")

        rows, silhouettes = [], {}
        for key, name, instruction in POSES:
            while True:
                input(f"\n[{name}] {instruction}\n  Press Enter, then get into position within {COUNTDOWN} s.")
                t_go = time.time() + COUNTDOWN
                while time.time() < t_go:
                    d = depth_frame()
                    show(d, detect(d, bg), f"{name}: get ready {t_go - time.time():.0f}")
                beep()
                t0 = time.time()
                masks = []
                while time.time() < t0 + POSE_SECONDS:
                    d = depth_frame()
                    m = detect(d, bg)
                    masks.append((time.time(), d, m))
                    show(d, m, f"{name}: hold still {t0 + POSE_SECONDS - time.time():.0f}")
                t1 = time.time()
                beep(1200, 150); beep(1200, 150)
                found = [x for x in masks if x[2] is not None]
                print(f"  LiDAR found you in {len(found)}/{len(masks)} frames")
                if not found:
                    print("  !! No silhouette at all - check you're in the LiDAR's view.")
                ans = input("  Keep this pose? [y = keep / r = redo] ").strip().lower()
                if ans != "r" and found:
                    break
            # silhouette: the detected frame closest to the middle of the pose
            mid = (t0 + t1) / 2
            _, d, m = min(found, key=lambda x: abs(x[0] - mid))
            silhouettes[key] = np.where(m, d, 0).astype(np.float32)
            rows.append({"pose": key, "name": name, "t_start": t0, "t_end": t1,
                         "lidar_detect_rate": len(found) / len(masks)})
    finally:
        pipe.stop()
        cv2.destroyAllWindows()

    pd.DataFrame(rows).to_csv(f"{out}/poses.csv", index=False)
    np.savez_compressed(f"{out}/silhouettes.npz", **silhouettes)
    print("\nWaiting 7 s for the radar logger to save the last frames...")
    time.sleep(7)


# ---------- figure ----------
def radar_calibration():
    """Affine map radar (x, y) -> floor plan, fitted on the E1 standing marks (as in e1_analysis)."""
    labels = pd.read_csv(f"{E1_SESSION}/labels.csv", dtype={"target": str, "posture": str})
    marks = pd.read_csv(f"{E1_SESSION}/marks.csv", dtype={"id": str}).set_index("id")
    stand = labels[(labels.kind == "static") & (labels.posture == "stand")]
    db = sqlite3.connect(f"file:{RADAR_DB}?mode=ro", uri=True)
    src, dst = [], []
    for _, r in stand.iterrows():
        w = pd.read_sql("SELECT x1, y1 FROM radar WHERE pc_time BETWEEN ? AND ? AND x1 IS NOT NULL",
                        db, params=(r.t_start + 1, r.t_end - 1))
        if len(w) >= 10:
            src.append(np.median(w[["x1", "y1"]].to_numpy() / 1000, axis=0))
            dst.append(marks.loc[r.target, ["x_m", "y_m"]].to_numpy(float))
    db.close()
    if len(src) < 3:
        sys.exit("!! Not enough E1 standing trials to calibrate the radar - check E1_SESSION.")
    P, *_ = np.linalg.lstsq(np.c_[np.array(src), np.ones(len(src))], np.array(dst), rcond=None)
    return P, marks


def plot(out):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Polygon

    poses = pd.read_csv(f"{out}/poses.csv")
    sil = np.load(f"{out}/silhouettes.npz")
    P, marks = radar_calibration()
    zones = pd.read_csv(f"{E1_SESSION}/zones.csv") if os.path.exists(f"{E1_SESSION}/zones.csv") else None
    spot = marks.loc[SPOT, ["x_m", "y_m"]].to_numpy(float)

    # one crop box covering every silhouette, so all poses are drawn at the same scale
    ys, xs = np.nonzero(np.any(np.stack([sil[k] > 0 for k in poses.pose]), axis=0))
    pad = 25
    y0, y1 = max(ys.min() - pad, 0), min(ys.max() + pad, sil[poses.pose[0]].shape[0])
    x0, x1 = max(xs.min() - pad, 0), min(xs.max() + pad, sil[poses.pose[0]].shape[1])
    near = min(sil[k][sil[k] > 0].min() for k in poses.pose)
    far = max(sil[k].max() for k in poses.pose)

    # floor-plan extent: the marks and zones, plus a margin
    pts = [marks[["x_m", "y_m"]].to_numpy(float)]
    if zones is not None:
        pts += [np.array([[float(v) for v in p.split()] for p in c.split("|")]) for c in zones.corners]
    allp = np.vstack(pts)
    (fx0, fy0), (fx1, fy1) = allp.min(axis=0) - 0.4, allp.max(axis=0) + 0.4

    db = sqlite3.connect(f"file:{RADAR_DB}?mode=ro", uri=True)
    n = len(poses)
    fig, axes = plt.subplots(2, n, figsize=(3.1 * n, 6.8), gridspec_kw={"height_ratios": [1, 1]})
    cmap = matplotlib.colormaps["Blues_r"]
    for j, r in poses.iterrows():
        # --- LiDAR silhouette
        ax = axes[0, j]
        s = sil[r.pose][y0:y1, x0:x1]
        img = np.ones((*s.shape, 3))
        on = s > 0
        img[on] = cmap(0.15 + 0.6 * (s[on] - near) / max(far - near, 1e-6))[:, :3]
        ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color("#cccccc")
        ax.set_title(r["name"], fontsize=12, fontweight="bold")

        # --- radar points on the floor plan
        ax = axes[1, j]
        w = pd.read_sql("SELECT * FROM radar WHERE pc_time BETWEEN ? AND ?", db,
                        params=(r.t_start + TRIM_S, r.t_end - TRIM_S))
        if zones is not None:
            for c in zones.corners:
                poly = np.array([[float(v) for v in p.split()] for p in c.split("|")])
                ax.add_patch(Polygon(poly, closed=True, fc="#f2f2f2", ec="#d0d0d0", lw=0.8))
        ax.plot(*spot, marker="+", color="#555555", ms=11, mew=1.3, zorder=3)
        for k, (filled, label) in enumerate([(True, "target 1"), (False, "targets 2-3")], start=1):
            cols = [("x1", "y1")] if k == 1 else [("x2", "y2"), ("x3", "y3")]
            for cx, cy in cols:
                q = w[[cx, cy]].dropna().to_numpy() / 1000
                if len(q):
                    q = np.c_[q, np.ones(len(q))] @ P
                    ax.scatter(q[:, 0], q[:, 1], s=26, zorder=4, linewidths=1.2,
                               facecolors=RADAR_COLOR if filled else "none", edgecolors=RADAR_COLOR,
                               alpha=0.55 if filled else 0.8)
        det = w.x1.notna().mean() if len(w) else 0
        ax.text(0.03, 0.97, f"{len(w)} frames, person detected in {det:.0%}", transform=ax.transAxes,
                fontsize=8.5, va="top", color="#444444")
        if ZOOM_M:
            ax.set_xlim(spot[0] - ZOOM_M, spot[0] + ZOOM_M); ax.set_ylim(spot[1] - ZOOM_M, spot[1] + ZOOM_M)
        else:
            ax.set_xlim(fx0, fx1); ax.set_ylim(fy0, fy1)
        if len(w) and det == 0:
            ax.text(0.5, 0.25, "", transform=ax.transAxes, ha="center",
                    fontsize=11, fontweight="bold", color=RADAR_COLOR)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=8)
        ax.spines[["top", "right"]].set_visible(False)
        if j == 0:
            ax.set_ylabel("y (m)")
        ax.set_xlabel("x (m)")
        if r.pose == "stand" and len(w.x1.dropna()):
            off = np.linalg.norm(np.median(np.c_[w[["x1", "y1"]].dropna().to_numpy() / 1000,
                                                 np.ones(w.x1.notna().sum())] @ P, axis=0) - spot)
            if off > 0.5:
                print(f"!! Standing radar position is {off:.2f} m from {SPOT}: has the radar moved since E1?")
    db.close()

    axes[0, 0].set_ylabel("LiDAR\n640×480 depth values per frame", fontsize=10, color=LIDAR_COLOR)
    axes[1, 0].annotate("Radar\nx, y, speed per target", xy=(-0.42, 0.5), xycoords="axes fraction",
                        rotation=90, ha="center", va="center", fontsize=10, color=RADAR_COLOR)
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], ls="", marker="o", color=RADAR_COLOR, alpha=0.6, label="radar: target 1"),
               Line2D([], [], ls="", marker="o", mfc="none", color=RADAR_COLOR, label="radar: targets 2–3"),
               Line2D([], [], ls="", marker="+", ms=11, mew=1.5, color="#555555", label=f"the spot ({SPOT})")]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=9)
    fig.suptitle("What each sensor records, same person, same spot", fontsize=13)
    fig.tight_layout(rect=(0.02, 0.05, 1, 0.97))
    fig.savefig(f"{out}/e2_what_sensors_see.png", dpi=200)
    print(f"Saved {out}/e2_what_sensors_see.png")
    print(poses[["name", "lidar_detect_rate"]].to_string(index=False))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--plot":
        plot(sys.argv[2])
        sys.exit()
    if not check_radar():
        sys.exit(1)
    if not os.path.exists(f"{E1_SESSION}/labels.csv"):
        sys.exit(f"!! Can't find the E1 session at {E1_SESSION} - fix E1_SESSION at the top.")
    out = os.path.join(OUT_ROOT, "snapshot_" + datetime.now().strftime("%Y%m%d_%H%M"))
    os.makedirs(out, exist_ok=True)
    record(out)
    plot(out)