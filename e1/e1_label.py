r"""E1 camera ground truth: click where you are in the RGB frames.

    lidar-env\Scripts\python e1_label.py e1_data\session_YYYYMMDD_HHMM

Step 1  Homography (once): rgb_reference.jpg opens. Click the centre of each FLOOR point it
        asks for (s = skip if not visible). Needs at least 4, NOT in a straight line; 10+ is better.
        Points come from grid.csv (every tape cross on your floor, columns x_m,y_m) if it exists in
        the session folder or the current folder, otherwise from the standing marks in marks.csv. This maps image pixels to room
        metres on the floor. It prints how far each clicked mark lands from its measured
        position: that is the accuracy of your camera ground truth.
Step 2  For every saved frame, click the floor point midway between your feet.
        click = save and next   s = skip frame (feet hidden)   b = back one   q = save and quit
        Progress is saved, so you can quit and carry on later.

Output: homography.json, camera_gt.csv (pc_time, trial, u, v, x_m, y_m)
At the end it offers to delete the RGB frames (they're only needed for labelling).
"""
import csv
import glob
import json
import os
import shutil
import sys

import cv2
import numpy as np

SESSION = sys.argv[1]
LABEL_EVERY = 2          # label every 2nd saved frame (2.5 per second) - enough, and half the clicks
WIN = "E1 labelling"

with open(os.path.join(SESSION, "marks.csv"), newline="") as f:
    marks = list(csv.DictReader(f))
_grid = next((p for p in (os.path.join(SESSION, "grid.csv"), "grid.csv") if os.path.exists(p)), None)
if _grid:                                                         # every tape cross on the floor
    with open(_grid, newline="") as f:
        floor_marks = [{"id": r.get("id") or f"({float(r['x_m']):.2f}, {float(r['y_m']):.2f})",
                        "x_m": r["x_m"], "y_m": r["y_m"]} for r in csv.DictReader(f)]
    print(f"Homography points from {_grid}: {len(floor_marks)} grid points")
else:
    floor_marks = [m for m in marks if m["posture"] == "stand"]   # only marks on the floor plane

click = None


def on_mouse(event, x, y, flags, param):
    global click
    if event == cv2.EVENT_LBUTTONDOWN:
        click = (x, y)


def wait_for_click_or_key(img, text):
    """-> ('click', (u, v)) or ('key', char)"""
    global click
    click = None
    shown = img.copy()
    cv2.rectangle(shown, (0, 0), (shown.shape[1], 34), (0, 0, 0), -1)
    cv2.putText(shown, text, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.imshow(WIN, shown)
    while True:
        k = cv2.waitKey(20) & 0xFF
        if click is not None:
            return "click", click
        if k != 255:
            return "key", chr(k)


cv2.namedWindow(WIN)
cv2.setMouseCallback(WIN, on_mouse)

# ---------- step 1: homography ----------
H_PATH = os.path.join(SESSION, "homography.json")
if os.path.exists(H_PATH):
    H = np.array(json.load(open(H_PATH))["H"])
    print("Using existing homography.json (delete it to redo step 1).")
else:
    ref = cv2.imread(os.path.join(SESSION, "rgb_reference.jpg"))
    img_pts, room_pts, ids = [], [], []
    for m in floor_marks:
        kind, val = wait_for_click_or_key(
            ref, f"Click floor point {m['id']}  x={float(m['x_m']):.2f} y={float(m['y_m']):.2f}   (s = not visible)")
        if kind == "click":
            img_pts.append(val)
            room_pts.append((float(m["x_m"]), float(m["y_m"])))
            ids.append(m["id"])
            cv2.drawMarker(ref, val, (0, 0, 255), cv2.MARKER_CROSS, 18, 2)
            cv2.putText(ref, m["id"], (val[0] + 8, val[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
    if len(img_pts) < 4:
        raise SystemExit("Need at least 4 visible floor marks for the homography.")
    rp = np.array(room_pts) - np.mean(room_pts, axis=0)
    if np.linalg.svd(rp, compute_uv=False)[-1] < 0.1 * np.sqrt(len(rp)):
        raise SystemExit("Those points are (nearly) in one straight line - the homography can't be "
                         "worked out. Use points spread in both x and y (add a grid.csv).")
    if len(room_pts) == 4:
        from itertools import combinations
        for tri in combinations(range(4), 3):
            (x1, y1), (x2, y2), (x3, y3) = (room_pts[k] for k in tri)
            if abs((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1)) < 0.05:
                raise SystemExit(f"Marks {[ids[k] for k in tri]} are in a straight line - with only 4 points "
                                 "the homography can't be worked out. Add a grid.csv with more floor points.")
    H, _ = cv2.findHomography(np.float32(img_pts), np.float32(room_pts))

    # accuracy check: leave each mark out, fit on the rest, see where it lands
    print("\nCamera ground-truth check (each mark predicted from the others):")
    errs = []
    for i in range(len(ids)):
        if len(ids) < 5:
            break
        keep = [j for j in range(len(ids)) if j != i]
        Hi, _ = cv2.findHomography(np.float32(img_pts)[keep], np.float32(room_pts)[keep])
        p = cv2.perspectiveTransform(np.float32([[img_pts[i]]]), Hi)[0, 0]
        e = float(np.linalg.norm(p - np.array(room_pts[i])))
        errs.append(e)
        print(f"   {ids[i]}: {e * 100:.1f} cm")
    if errs:
        print(f"   mean {np.mean(errs) * 100:.1f} cm  -> report this as the ground-truth uncertainty")
    else:
        print("   (needs 5+ marks for this check)")
    json.dump({"H": H.tolist(), "marks": ids, "loo_errors_m": errs}, open(H_PATH, "w"), indent=2)

# ---------- step 2: click your position ----------
GT_PATH = os.path.join(SESSION, "camera_gt.csv")
done = {}
if os.path.exists(GT_PATH):
    with open(GT_PATH, newline="") as f:
        for r in csv.DictReader(f):
            x, y = cv2.perspectiveTransform(np.float32([[[float(r["u"]), float(r["v"])]]]), H)[0, 0]
            r["x_m"], r["y_m"] = f"{x:.3f}", f"{y:.3f}"       # re-mapped with the current homography
            done[(r["trial"], r["pc_time"])] = r

frames = []
for trial_dir in sorted(glob.glob(os.path.join(SESSION, "rgb", "*"))):
    trial = os.path.basename(trial_dir)
    files = sorted(glob.glob(os.path.join(trial_dir, "*.jpg")))[::LABEL_EVERY]
    frames += [(trial, os.path.basename(p)[:-4], p) for p in files]
print(f"\n{len(frames)} frames to label, {len(done)} already done.")


def save():
    with open(GT_PATH, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pc_time", "trial", "u", "v", "x_m", "y_m"])
        w.writeheader()
        for r in sorted(done.values(), key=lambda r: float(r["pc_time"])):
            w.writerow(r)


i = 0
while i < len(frames):
    trial, t, path = frames[i]
    if (trial, t) in done:          # labelled in an earlier run
        i += 1
        continue
    img = cv2.imread(path)
    kind, val = wait_for_click_or_key(img, f"{trial}  {i + 1}/{len(frames)}   click between feet | s skip | b back | q quit")
    if kind == "click":
        x, y = cv2.perspectiveTransform(np.float32([[val]]), H)[0, 0]
        done[(trial, t)] = {"pc_time": t, "trial": trial, "u": val[0], "v": val[1],
                            "x_m": f"{x:.3f}", "y_m": f"{y:.3f}"}
        i += 1
    elif val == "s":
        i += 1
    elif val == "b" and i > 0:
        i -= 1
        done.pop((frames[i][0], frames[i][1]), None)
    elif val == "q":
        break
    if i % 10 == 0:
        save()
save()
cv2.destroyAllWindows()
print(f"Saved {len(done)} labelled frames to camera_gt.csv")

if i >= len(frames) and input("\nAll frames labelled. Delete the RGB frames now? (y/N) ").strip().lower() == "y":
    shutil.rmtree(os.path.join(SESSION, "rgb"), ignore_errors=True)
    os.remove(os.path.join(SESSION, "rgb_reference.jpg"))
    print("RGB frames deleted. camera_gt.csv and homography.json are kept.")