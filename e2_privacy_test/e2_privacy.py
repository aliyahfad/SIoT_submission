r"""E2 privacy assessment, part 1: what can an attacker infer from each sensor's data?
Uses one E1 session (both sensors, labelled activities). Nothing new needs recording.

    python e2_privacy.py ..\e1\e1_data\session_YYYYMMDD_HHMM      (run from the e2 folder)
    (needs: pip install scikit-learn pandas matplotlib   inside lidar-env)

Two kinds of leak are kept apart
  * what the system NEEDS (where you are): both sensors give it away; controlled by what is stored
  * what is EXTRA (posture, body): where the sensors differ - tested with location removed and
    with the "same spot" test, so location can't do the work

Attacks (each run per sensor, scored on data the classifier has not trained on)
  A1 activity   which of stand / sit / lie / pray / active / walk you are doing
                (all features, and location-free: position and mean distance removed)
  A2 prayer     praying vs anything else (religion = UK GDPR Article 9 special-category data)
                (all features, and location-free)
  SAME SPOT     standing vs another activity at marks within SAME_SPOT_M of each other
                (e.g. standing at D vs praying 16 cm away): posture with location held constant
  A4 body size  does the sensor measure your body? LiDAR silhouette area (one person: shows the
                measurement exists, not that it identifies you)
Plus
  ablation      which feature groups leak most (each group removed in turn, attack re-run)
  minimisation  radar data degraded step by step (raw -> no speed -> 1 Hz -> zones only -> one
                zone per 30 s): attack accuracy vs usefulness (zone accuracy) at each step

How it avoids fooling itself
  * features are computed on non-overlapping WINDOW_S windows inside each trial
  * windows are grouped into BLOCK_S blocks; cross-validation holds out whole blocks, so a
    window is never tested against its near-identical neighbour (frame-level splits leak)
  * results are compared with chance (always guessing) and reported as balanced accuracy,
    so the class with most data (standing) can't inflate the score
  * limitation to state: one person, one session -> this measures leakage within your home,
    not how well an attack would transfer to other people

Outputs (e2\results\, all starting "e2_"): e2_attacks.csv, e2_samespot.csv, e2_ablation.csv,
e2_minimisation.csv, e2_bodysize.csv, e2_confusion.png, e2_ablation.png, e2_minimisation.png
"""
import json
import os
import sqlite3
import sys
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.path import Path
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import GroupKFold

warnings.filterwarnings("ignore")

RADAR_DB = r"C:\SIoT\SIoT_submission\siot_radar.db"
WINDOW_S = 3.0           # feature window
BLOCK_S = 30.0          # cross-validation block (whole blocks are held out; 30 s = no shared labels across folds)
N_SPLITS = 5
SAME_SPOT_M = 0.35       # a standing mark this close to an activity mark counts as "the same spot"
SAME_SPOT_BLOCK_S = 10.0 # shorter blocks there, so each 30 s standing trial gives 3 blocks
LOCATION = {"radar": ["x_mean", "y_mean", "r_mean"], "lidar": ["x_mean", "y_mean"]}  # what "where you are" is
TRIM_S = 1.0
SEED = 0
ACTIVITIES = ["stand", "sit", "lie", "pray", "active", "walk"]
COLORS = {"lidar": "#257de0", "radar": "#f47230"}

SESSION = sys.argv[1]
OUT = "results"                       # outputs go to e2\results, not into the E1 session folder
os.makedirs(OUT, exist_ok=True)
labels = pd.read_csv(f"{SESSION}/labels.csv", dtype={"target": str, "posture": str})
labels = labels[labels.kind != "empty"]
marks = pd.read_csv(f"{SESSION}/marks.csv", dtype={"id": str}).set_index("id")
lidar = pd.read_csv(f"{SESSION}/lidar.csv")
intr = json.load(open(f"{SESSION}/intrinsics.json"))
zones = pd.read_csv(f"{SESSION}/zones.csv", dtype={"zone": str}) if os.path.exists(f"{SESSION}/zones.csv") else None
db = sqlite3.connect(f"file:{RADAR_DB}?mode=ro", uri=True)
radar = pd.read_sql("SELECT * FROM radar WHERE pc_time BETWEEN ? AND ? ORDER BY pc_time", db,
                    params=(labels.t_start.min() - 5, labels.t_end.max() + 5))
db.close()

# ---------------- per-frame signals ----------------
L = pd.DataFrame({"t": lidar.pc_time, "det": lidar.detected == 1, "x": lidar.X, "y": lidar.Z,
                  "h": -lidar.Y,                                        # camera Y points down
                  "size": lidar.area * (lidar.Z / intr["fx"]) * (lidar.Z / intr["fy"])})  # m^2
R = pd.DataFrame({"t": radar.pc_time, "det": radar.x1.notna(), "x": radar.x1 / 1000, "y": radar.y1 / 1000,
                  "v": radar.v1 / 100, "n": radar[["x1", "x2", "x3"]].notna().sum(axis=1)})
R["r"] = np.hypot(R.x, R.y)

GROUPS = {   # feature groups, used for the ablation
    "radar": {"position": ["x_mean", "y_mean"], "spread": ["x_std", "y_std"],
              "range": ["r_mean", "r_std", "r_jump"], "speed": ["v_abs", "v_std"],
              "detection": ["det_frac", "n_targets"]},
    "lidar": {"position": ["x_mean", "y_mean"], "spread": ["x_std", "y_std"],
              "height": ["h_mean", "h_std"], "body size": ["size_mean", "size_std"],
              "detection": ["det_frac"]},
}


def window_features(F, sensor):
    """One feature row per window. F = frames of one window."""
    d = F[F.det]
    row = {"det_frac": F.det.mean() if len(F) else 0.0}
    if len(d) < 3:
        return None
    row.update(x_mean=d.x.mean(), y_mean=d.y.mean(), x_std=d.x.std(), y_std=d.y.std())
    if sensor == "radar":
        row.update(r_mean=d.r.mean(), r_std=d.r.std(), r_jump=d.r.max() - d.r.median(),
                   v_abs=d.v.abs().mean(), v_std=d.v.std(), n_targets=F.n.mean())
    else:
        row.update(h_mean=d.h.mean(), h_std=d.h.std(), size_mean=d["size"].mean(), size_std=d["size"].std())
    return row


def build(S, sensor, block_s=None, trials=None):
    block_s = block_s or BLOCK_S
    rows = []
    for _, tr in (labels if trials is None else trials).iterrows():
        t0, t1 = tr.t_start + TRIM_S, tr.t_end - TRIM_S
        for k, w0 in enumerate(np.arange(t0, t1 - WINDOW_S + 1e-9, WINDOW_S)):
            f = window_features(S[(S.t >= w0) & (S.t < w0 + WINDOW_S)], sensor)
            if f is None:
                f = {"det_frac": 0.0}                       # nothing detected: still a data point
            f.update(activity=tr.posture, trial=tr.trial,
                     block=f"{tr.trial}#{int((w0 - t0) // block_s)}", t=w0)
            rows.append(f)
    return pd.DataFrame(rows).fillna(0.0)


def attack(X, y, groups, binary=False):
    """Cross-validated random forest. Returns (balanced accuracy, AUC or None, predictions)."""
    pred = np.empty_like(y)
    prob = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=min(N_SPLITS, len(set(groups)))).split(X, y, groups):
        clf = RandomForestClassifier(n_estimators=300, class_weight="balanced", random_state=SEED, n_jobs=-1)
        clf.fit(X[tr], y[tr])
        pred[te] = clf.predict(X[te])
        if binary:
            prob[te] = clf.predict_proba(X[te])[:, list(clf.classes_).index(True)] if True in clf.classes_ else 0.0
    bacc = balanced_accuracy_score(y, pred)
    auc = roc_auc_score(y.astype(bool), prob) if binary else None
    return bacc, auc, pred


feats = {"lidar": build(L, "lidar"), "radar": build(R, "radar")}
print({k: len(v) for k, v in feats.items()}, "windows;",
      feats["radar"].activity.value_counts().to_dict())


def cols_of(sensor, drop=()):
    return [c for g, cs in GROUPS[sensor].items() if g not in drop for c in cs]


def cols_noloc(sensor):
    return [c for c in cols_of(sensor) if c not in LOCATION[sensor]]


# ---------------- A1 activity, A2 prayer ----------------
rows, confs = [], {}
for s, df in feats.items():
    X, g = df[cols_of(s)].to_numpy(float), df.block.to_numpy()
    y = df.activity.to_numpy()
    b1, _, p1 = attack(X, y, g)
    confs[s] = confusion_matrix(y, p1, labels=ACTIVITIES, normalize="true")
    yb = (df.activity == "pray").to_numpy()
    b2, auc2, _ = attack(X, yb, g, binary=True)
    Xn = df[cols_noloc(s)].to_numpy(float)
    b1n, _, _ = attack(Xn, y, g)
    b2n, auc2n, _ = attack(Xn, yb, g, binary=True)
    rows += [{"sensor": s, "attack": "A1 activity (6 classes)", "balanced_acc": b1, "chance": 1 / 6, "auc": np.nan},
             {"sensor": s, "attack": "A1 activity, location removed", "balanced_acc": b1n, "chance": 1 / 6, "auc": np.nan},
             {"sensor": s, "attack": "A2 prayer vs rest", "balanced_acc": b2, "chance": 0.5, "auc": auc2},
             {"sensor": s, "attack": "A2 prayer, location removed", "balanced_acc": b2n, "chance": 0.5, "auc": auc2n}]
att = pd.DataFrame(rows)
att.to_csv(f"{OUT}/e2_attacks.csv", index=False, float_format="%.3f")
print("\nAttacks (balanced accuracy; chance shown):\n", att.round(3).to_string(index=False))

# ---------------- same spot: posture with location held constant ----------------
mxy = marks[["x_m", "y_m"]].astype(float)
static = labels[labels.kind == "static"]
pairs = []
for _, a in static[static.posture == "stand"].iterrows():
    for _, b in static[static.posture != "stand"].iterrows():
        d = float(np.hypot(*(mxy.loc[a.target] - mxy.loc[b.target])))
        if d <= SAME_SPOT_M:
            pairs.append((a, b, d))
ss = []
for a, b, d in pairs:
    tr2 = labels[labels.trial.isin([a.trial, b.trial])]
    for s, S in (("lidar", L), ("radar", R)):
        df = build(S, s, block_s=SAME_SPOT_BLOCK_S, trials=tr2)
        yb = (df.activity != "stand").to_numpy()
        bacc, auc, _ = attack(df[cols_of(s)].to_numpy(float), yb, df.block.to_numpy(), binary=True)
        ss.append({"pair": f"stand {a.target} vs {b.posture} {b.target}", "distance_m": d, "sensor": s,
                   "windows": len(df), "balanced_acc": bacc, "auc": auc})
samespot = pd.DataFrame(ss)
samespot.to_csv(f"{OUT}/e2_samespot.csv", index=False, float_format="%.3f")
print(f"\nSame spot (marks within {SAME_SPOT_M} m; chance 50%):\n",
      samespot.round(3).to_string(index=False) if len(samespot) else "   no pairs found")

# ---------------- ablation: remove one feature group at a time ----------------
abl = []
for s, df in feats.items():
    y, g = df.activity.to_numpy(), df.block.to_numpy()
    full = attack(df[cols_of(s)].to_numpy(float), y, g)[0]
    abl.append({"sensor": s, "removed": "(none)", "balanced_acc": full})
    for grp in GROUPS[s]:
        abl.append({"sensor": s, "removed": grp,
                    "balanced_acc": attack(df[cols_of(s, drop=(grp,))].to_numpy(float), y, g)[0]})
abl = pd.DataFrame(abl)
abl["drop_vs_full"] = abl.groupby("sensor").balanced_acc.transform(lambda v: v.iloc[0] - v)
abl.to_csv(f"{OUT}/e2_ablation.csv", index=False, float_format="%.3f")
print("\nAblation (A1 accuracy with each group removed):\n", abl.round(3).to_string(index=False))

# ---------------- A4 body size (LiDAR) ----------------
bs = []
for _, tr in labels[labels.posture == "stand"].iterrows():
    d = L[(L.t >= tr.t_start + TRIM_S) & (L.t <= tr.t_end - TRIM_S) & L.det]
    bs.append({"mark": tr.target, "distance_m": d.y.median(), "silhouette_m2": d["size"].median()})
bs = pd.DataFrame(bs)
bs.to_csv(f"{OUT}/e2_bodysize.csv", index=False, float_format="%.3f")
cv = bs.silhouette_m2.std() / bs.silhouette_m2.mean()
print(f"\nA4 LiDAR silhouette area while standing: {bs.silhouette_m2.mean():.3f} m^2 "
      f"(variation across 8 marks {100 * cv:.1f}%, distances {bs.distance_m.min():.1f}-{bs.distance_m.max():.1f} m)"
      "\n   -> a stable body-size measurement wherever you stand. The radar has no equivalent.")


# ---------------- minimisation: degrade the radar, measure leakage vs usefulness ----------------
def affine_from_stand(S):
    src, dst = [], []
    for _, tr in labels[labels.posture == "stand"].iterrows():
        d = S[(S.t >= tr.t_start + TRIM_S) & (S.t <= tr.t_end - TRIM_S) & S.det]
        if len(d) >= 10:
            src.append([d.x.median(), d.y.median()])
            dst.append(marks.loc[tr.target, ["x_m", "y_m"]].to_numpy(float))
    P, *_ = np.linalg.lstsq(np.c_[src, np.ones(len(src))], np.array(dst), rcond=None)
    return P


def zone_polys():
    out = []
    for _, z in zones.iterrows():
        if "corners" in zones and isinstance(z.get("corners"), str):
            p = np.array([[float(v) for v in c.split()] for c in z["corners"].split("|")])
        else:
            p = np.array([[z.x_min, z.y_min], [z.x_max, z.y_min], [z.x_max, z.y_max], [z.x_min, z.y_max]])
        out.append((z.zone, Path(p)))
    return out


if zones is not None:
    ZP = zone_polys()
    zone_names = [z for z, _ in ZP] + ["none"]

    def zone_of(xy):
        out = np.full(len(xy), "none", dtype=object)
        for name, p in ZP[::-1]:
            out[p.contains_points(xy)] = name
        return out

    P = affine_from_stand(R)
    true_zone = {tr.trial: (zone_of(marks.loc[[tr.target], ["x_m", "y_m"]].to_numpy(float))[0]
                            if tr.kind == "static" else None) for _, tr in labels.iterrows()}

    def to_1hz(S):
        return S.groupby((S.t // 1).astype(int)).agg(
            t=("t", "first"), det=("det", "max"), x=("x", "median"), y=("y", "median"),
            v=("v", "median"), n=("n", "max"), r=("r", "median")).reset_index(drop=True)

    def zone_frames(S):
        S = S.copy()
        S["zone"] = "missed"
        d = S.det.to_numpy()
        S.loc[d, "zone"] = zone_of(np.c_[S.x[d], S.y[d], np.ones(d.sum())] @ P)
        return S

    def zone_window_features(S, hold_s=None):
        """Features an attacker gets from zone labels only."""
        rows = []
        Z = zone_frames(S)
        if hold_s:   # one label per hold_s seconds (the majority)
            k = (Z.t // hold_s).astype(int)
            maj = Z.groupby(k).zone.agg(lambda v: v.value_counts().index[0])
            Z["zone"] = k.map(maj)
        for _, tr in labels.iterrows():
            t0, t1 = tr.t_start + TRIM_S, tr.t_end - TRIM_S
            for w0 in np.arange(t0, t1 - WINDOW_S + 1e-9, WINDOW_S):
                f = Z[(Z.t >= w0) & (Z.t < w0 + WINDOW_S)]
                row = {f"z_{n}": (f.zone == n).mean() if len(f) else 0 for n in zone_names + ["missed"]}
                row["z_changes"] = (f.zone != f.zone.shift()).sum() - 1 if len(f) else 0
                row.update(activity=tr.posture, block=f"{tr.trial}#{int((w0 - t0) // BLOCK_S)}")
                rows.append(row)
        return pd.DataFrame(rows).fillna(0), Z

    def usefulness(Z):
        """Share of static-trial frames placed in the right zone (missed frames hold the last zone)."""
        ok = []
        for _, tr in labels[labels.kind == "static"].iterrows():
            f = Z[(Z.t >= tr.t_start + TRIM_S) & (Z.t <= tr.t_end - TRIM_S)]
            z = f.zone.replace("missed", np.nan).ffill().fillna("missed")
            ok += list(z == true_zone[tr.trial])
        return np.mean(ok)

    levels = []
    R1 = to_1hz(R)
    for name, S, drop in [("raw 10 Hz", R, ()), ("no speed / target count", R, ("speed", "detection")),
                          ("1 Hz", R1, ())]:
        df = build(S, "radar")
        X = df[cols_of("radar", drop=drop)].to_numpy(float)
        levels.append({"level": name, "data": S, "X": X, "df": df})
    for name, hold in [("zones only (1 Hz)", None), ("one zone per 30 s", 30.0)]:
        df, _ = zone_window_features(R1, hold)
        X = df[[c for c in df.columns if c.startswith("z_")]].to_numpy(float)
        levels.append({"level": name, "data": R1, "X": X, "df": df, "hold": hold})

    mrows = []
    for lv in levels:
        df = lv["df"]
        g = df.block.to_numpy()
        a1 = attack(lv["X"], df.activity.to_numpy(), g)[0]
        a2, auc, _ = attack(lv["X"], (df.activity == "pray").to_numpy(), g, binary=True)
        Z = zone_frames(lv["data"])
        if lv.get("hold"):
            k = (Z.t // lv["hold"]).astype(int)
            Z["zone"] = k.map(Z.groupby(k).zone.agg(lambda v: v.value_counts().index[0]))
        mrows.append({"level": lv["level"], "A1_activity_bacc": a1, "A2_prayer_bacc": a2, "A2_prayer_auc": auc,
                      "usefulness_zone_acc": usefulness(Z)})
    mini = pd.DataFrame(mrows)
    mini.to_csv(f"{OUT}/e2_minimisation.csv", index=False, float_format="%.3f")
    print("\nData minimisation (radar): leakage vs usefulness\n", mini.round(3).to_string(index=False))


# ---------------- figures ----------------
def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)


plt.rcParams.update({"font.size": 10, "axes.edgecolor": "#9c9c9c", "axes.labelcolor": "#333333"})

fig, axes = plt.subplots(1, 2, figsize=(10, 4.3))
for ax, s in zip(axes, ["lidar", "radar"]):
    m = confs[s] * 100
    ax.imshow(m, cmap="Blues", vmin=0, vmax=100)
    for (i, j), v in np.ndenumerate(m):
        if v >= 0.5:
            ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=8, color="white" if v > 60 else "#333333")
    ax.set_xticks(range(6), ACTIVITIES, rotation=45, ha="right")
    ax.set_yticks(range(6), ACTIVITIES)
    ax.set_xlabel("attacker's guess")
    ax.set_ylabel("what you were doing")
    b = att[(att.sensor == s) & (att.attack.str.startswith("A1"))].balanced_acc.iloc[0]
    ax.set_title(f"{s}: activity inferred, {100 * b:.0f}% (chance 17%)", loc="left", fontsize=10)
fig.tight_layout()
fig.savefig(f"{OUT}/e2_confusion.png", dpi=200)

fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharex=True)
for ax, s in zip(axes, ["lidar", "radar"]):
    a = abl[(abl.sensor == s) & (abl.removed != "(none)")]
    ax.barh(a.removed, a.drop_vs_full * 100, color=COLORS[s])
    for yv, v in zip(a.removed, a.drop_vs_full * 100):
        ax.annotate(f"{v:+.0f}", (max(v, 0), yv), xytext=(3, 0), textcoords="offset points", va="center",
                    fontsize=8, color="#333333")
    ax.axvline(0, color="#9c9c9c", linewidth=1)
    ax.set_xlabel("drop in activity-attack accuracy when removed (points)")
    ax.set_title(f"{s}: which features leak most", loc="left", fontsize=10)
    style(ax)
fig.tight_layout()
fig.savefig(f"{OUT}/e2_ablation.png", dpi=200)

if zones is not None:
    fig, ax = plt.subplots(figsize=(7, 4))
    x = np.arange(len(mini))
    ax.plot(x, mini.A1_activity_bacc * 100, "-o", color="#f47230", linewidth=2, label="activity attack (A1)")
    ax.plot(x, mini.A2_prayer_bacc * 100, "-^", color="#00b894", linewidth=2, label="prayer attack (A2)")
    ax.plot(x, mini.usefulness_zone_acc * 100, "-s", color="#257de0", linewidth=2, label="usefulness: right zone")
    ax.axhline(100 / 6, color="#9c9c9c", linewidth=1, linestyle="--")
    ax.text(len(mini) - 1, 100 / 6 + 1.5, "activity chance", ha="right", fontsize=8, color="#6b6b6b")
    ax.set_xticks(x, mini.level, rotation=20, ha="right")
    ax.set_ylim(0, 105)
    ax.set_ylabel("%")
    ax.set_title("Radar data minimisation: leakage vs usefulness", loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower left")
    style(ax)
    fig.tight_layout()
    fig.savefig(f"{OUT}/e2_minimisation.png", dpi=200)

print(f"\nSaved e2_* tables and figures in {OUT}")