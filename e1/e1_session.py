r"""E1 session recorder: LiDAR person position, RGB frames for camera ground truth, trial labels.

The radar needs nothing here: radar_logger.py must already be running. It stamps
frames with the same laptop clock, so the analysis can cut out the same time windows.

Run with the LiDAR environment, from the folder that holds marks.csv:
    lidar-env\Scripts\python e1_session.py

Saves to e1_data/session_YYYYMMDD_HHMM/:
    labels.csv          one row per kept trial: what you did, where, start/end time
    lidar.csv           one row per depth frame: detected?, person position in camera coords (m)
    rgb_reference.jpg   empty room with the floor marks visible (for the homography)
    rgb/<trial>/*.jpg   RGB frames during the trials in RGB_KINDS (file name = laptop time)
    marks.csv, background.npy, intrinsics.json
RGB frames are for labelling only: delete the rgb folder once e1_label.py is done.
"""
import csv
import json
import os
import shutil
import sqlite3
import time
import warnings
from datetime import datetime

import cv2
import numpy as np
import pyrealsense2 as rs

# ---------- settings ----------
RADAR_DB = r"C:\SIoT\SIoT_submission\siot_radar.db"
MARKS_CSV = "marks_full.csv"
SECONDS = {"stand": 30, "sit": 60, "lie": 60, "pray": 120, "active": 60}  # per static trial
INSTRUCTIONS = {
    "stand": "Stand still on mark {id}, arms by your sides, facing the radar.",
    "sit": "Sit at {id} and work as you normally would (typing etc.).",
    "lie": "Lie with your torso over mark {id}, relaxed, as if resting.",
    "pray": "Pray at {id} as you normally would (all positions).",
    "active": "Stay at {id} doing what you'd normally do there (mirror: getting ready; kitchen: making something).",
}
WALKS = [("A2", "C")]        # walk back and forth along the line between these marks
WALK_REPEATS = 3
WALK_SECONDS = 20
EMPTY_SECONDS = 30
COUNTDOWN = 8               # seconds to get into position after pressing Enter
EMPTY_COUNTDOWN = 15        # longer: time to leave both sensors' view
RGB_KINDS = {"walk"}        # trials that save RGB frames; add "static" to also film the static trials
RGB_EVERY = 6               # save every 6th frame -> 5 per second
FG_THRESHOLD_M = 0.15       # a pixel is "person" if it is this much closer than the empty room
MIN_BLOB_PIX = 1500         # ignore smaller blobs (noise, a moved cup)
KERNEL = np.ones((5, 5), np.uint8)


def beep(freq=1000, ms=200):
    try:
        import winsound
        winsound.Beep(freq, ms)
    except Exception:
        print("\a", end="", flush=True)


def check_radar():
    """Make sure radar_logger.py is writing (it commits about every 5 s)."""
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


# ---------- camera ----------
pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
cfg.enable_stream(rs.stream.color, 960, 540, rs.format.bgr8, 30)


def start_camera():
    profile = pipe.start(cfg)
    scale = profile.get_device().first_depth_sensor().get_depth_scale()
    intr = profile.get_stream(rs.stream.depth).as_video_stream_profile().get_intrinsics()
    return scale, intr


def get_frames():
    """-> (depth in metres, colour image or None)"""
    frames = pipe.wait_for_frames()
    depth = np.asanyarray(frames.get_depth_frame().get_data()).astype(np.float32) * SCALE
    c = frames.get_color_frame()
    return depth, (np.asanyarray(c.get_data()).copy() if c else None)


def capture_background(seconds=2.0):
    """Median depth of the empty room; 0 where the camera never got a reading."""
    frames = []
    t_end = time.time() + seconds
    while time.time() < t_end:
        d, _ = get_frames()
        d[d == 0] = np.nan
        frames.append(d)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        bg = np.nanmedian(np.stack(frames), axis=0)
    return np.nan_to_num(bg, nan=0.0)


def detect_person(depth, bg):
    """Largest blob that is closer than the empty room -> (X, Y, Z, u, v, area, mask) or None.
    X right, Y down, Z forward from the camera, in metres."""
    if bg is None:
        return None
    fg = (depth > 0) & (bg > 0) & ((bg - depth) > FG_THRESHOLD_M)
    fg = cv2.morphologyEx(fg.astype(np.uint8), cv2.MORPH_OPEN, KERNEL)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(fg)
    if n <= 1:
        return None
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = int(stats[i, cv2.CC_STAT_AREA])
    if area < MIN_BLOB_PIX:
        return None
    blob = labels == i
    u, v = cents[i]
    z = float(np.median(depth[blob]))
    X, Y, Z = rs.rs2_deproject_pixel_to_point(INTR, [float(u), float(v)], z)
    return X, Y, Z, u, v, area, blob


def show(depth, det, text):
    img = cv2.applyColorMap(cv2.convertScaleAbs(depth, alpha=255 / 4.0), cv2.COLORMAP_JET)
    img[depth == 0] = 0
    if det:
        img[det[6]] = (255, 255, 255)
        cv2.circle(img, (int(det[3]), int(det[4])), 6, (0, 0, 255), -1)
    cv2.putText(img, text, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.imshow("E1 - LiDAR view (white = detected person)", img)
    cv2.waitKey(1)


# ---------- one trial ----------
def run_trial(trial_id, kind, target, posture, seconds, instruction, bg, countdown=COUNTDOWN):
    """Countdown, record, then ask whether to keep it. Returns the (possibly new) background."""
    while True:
        print(f"\n[{trial_id}] {instruction}")
        input("   Press Enter, then get into position during the countdown... ")
        t_go = time.time() + countdown
        while time.time() < t_go:
            d, _ = get_frames()
            show(d, detect_person(d, bg), f"get ready: {t_go - time.time():.0f}")

        if kind == "empty":                       # you're out of view now
            bg = capture_background()
            np.save(os.path.join(OUT, "background.npy"), bg)
            _, color = get_frames()
            if color is not None:
                cv2.imwrite(os.path.join(OUT, "rgb_reference.jpg"), color)

        rgb_dir = None
        if kind in RGB_KINDS:
            rgb_dir = os.path.join(OUT, "rgb", trial_id)
            shutil.rmtree(rgb_dir, ignore_errors=True)   # a redo replaces the old frames
            os.makedirs(rgb_dir)

        beep(1200)
        t0 = time.time()
        t_end = t0 + seconds
        n = hits = 0
        while time.time() < t_end:
            d, color = get_frames()
            t = time.time()
            det = detect_person(d, bg)
            if rgb_dir and color is not None and n % RGB_EVERY == 0:
                cv2.imwrite(os.path.join(rgb_dir, f"{t:.3f}.jpg"), color)
            n += 1
            if det:
                hits += 1
                X, Y, Z, u, v, area, _ = det
                LIDAR_W.writerow([f"{t:.3f}", trial_id, 1, f"{X:.4f}", f"{Y:.4f}", f"{Z:.4f}",
                                  f"{u:.1f}", f"{v:.1f}", area])
            else:
                LIDAR_W.writerow([f"{t:.3f}", trial_id, 0, "", "", "", "", "", ""])
            show(d, det, f"{trial_id}  REC  {t_end - t:.0f}s")
        t1 = time.time()
        beep(800)
        beep(800)
        LIDAR_F.flush()
        print(f"   Done. LiDAR saw a person in {100 * hits / max(n, 1):.0f}% of {n} frames.")

        if input("   Keep this trial? (Y/n) ").strip().lower() != "n":
            LABELS_W.writerow([trial_id, kind, target, posture, f"{t0:.3f}", f"{t1:.3f}"])
            LABELS_F.flush()
            return bg
        print("   Discarded, let's redo it.")   # its LiDAR rows stay but are never used (no label)


# ---------- main ----------
if __name__ == "__main__":
    with open(MARKS_CSV, newline="") as f:
        marks = list(csv.DictReader(f))
    unknown = {m["posture"] for m in marks} - set(SECONDS)
    if unknown:
        raise SystemExit(f"Unknown posture(s) in marks.csv: {unknown}. Use one of {list(SECONDS)}.")

    if not check_radar():
        raise SystemExit

    OUT = os.path.join("e1_data", datetime.now().strftime("session_%Y%m%d_%H%M"))
    os.makedirs(OUT)
    shutil.copy(MARKS_CSV, os.path.join(OUT, "marks.csv"))
    if os.path.exists("zones.csv"):
        shutil.copy("zones.csv", os.path.join(OUT, "zones.csv"))

    SCALE, INTR = start_camera()
    with open(os.path.join(OUT, "intrinsics.json"), "w") as f:
        json.dump({"width": INTR.width, "height": INTR.height, "fx": INTR.fx, "fy": INTR.fy,
                   "ppx": INTR.ppx, "ppy": INTR.ppy, "depth_scale": SCALE}, f, indent=2)

    LIDAR_F = open(os.path.join(OUT, "lidar.csv"), "w", newline="")
    LIDAR_W = csv.writer(LIDAR_F)
    LIDAR_W.writerow(["pc_time", "trial", "detected", "X", "Y", "Z", "u", "v", "area"])
    LABELS_F = open(os.path.join(OUT, "labels.csv"), "w", newline="")
    LABELS_W = csv.writer(LABELS_F)
    LABELS_W.writerow(["trial", "kind", "target", "posture", "t_start", "t_end"])

    try:
        for _ in range(30):            # let auto-exposure settle
            get_frames()

        bg = run_trial("T00_empty", "empty", "", "", EMPTY_SECONDS,
                       "EMPTY ROOM: leave the view of BOTH sensors (bathroom/hallway) until the double beep.",
                       None, countdown=EMPTY_COUNTDOWN)

        for k, m in enumerate(marks, start=1):
            p = m["posture"]
            bg = run_trial(f"T{k:02d}_{p}_{m['id']}", "static", m["id"], p, SECONDS[p],
                           INSTRUCTIONS[p].format(id=m["id"]), bg)

        for a, b in WALKS:
            for r in range(1, WALK_REPEATS + 1):
                bg = run_trial(f"W_{a}-{b}_{r}", "walk", f"{a}-{b}", "walk", WALK_SECONDS,
                               f"WALK back and forth between {a} and {b} along the line, normal pace.", bg)

        print(f"\nAll done. Data saved in {OUT}")
        print("Next: e1_label.py to click the camera ground truth.")
    finally:
        pipe.stop()
        LIDAR_F.close()
        LABELS_F.close()
        cv2.destroyAllWindows()