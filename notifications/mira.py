r"""MIRA: notifications driven by the radar, the external data and the clock.

Every 30 s it reads the newest radar frames, works out where you are (zone) minute by minute,
and checks a set of rules. When one fires, the message is worded by the local LLM (Ollama),
with a fixed fallback if the LLM is slow or off, and sent to your phone/watch with ntfy.
Rules: morning brief, welcome back, desk break, late night, lie-in, getting ready (trains + rain),
train alert, missed train, prayer reminder (discreet), snack radar, daylight check, highlight of
the day. Company mode (2+ people) and do-not-disturb in the prayer zone hold messages back; held
messages are sent when the hold ends.
Every notification gets "Useful" / "Not useful" buttons; desk breaks also get "Snooze 30m".
Taps come back through a second ntfy topic and are logged, so the notifications can be evaluated.

Run from the notifications folder, with radar_logger.py and logger.py running:
    python mira.py                     live
    python mira.py --dry               live, but print instead of sending
    python mira.py --replay 2026-12-09 run a past day minute by minute (prints, sends nothing)
    python mira.py --replay 2026-12-09 --llm   same, with the LLM wording
    python mira.py --test              send one test notification with buttons
Everything sent is logged in siot_notify.db (tables notifications, feedback).

Topics come from .env (NTFY_TOPIC, NTFY_CMD_TOPIC); the topic name is the only thing
protecting the messages on the public ntfy.sh server, so keep it long and random.
"""
import json
import os
import sqlite3
import sys
import time
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import requests
from matplotlib.path import Path

# ---------- settings ----------
ROOT = r"C:\SIoT\SIoT_submission"
RADAR_DB = os.path.join(ROOT, "siot_radar.db")
EXT_DB = os.path.join(ROOT, "siot_external.db")
NOTIFY_DB = os.path.join(ROOT, "siot_notify.db")
ENV_FILE = os.path.join(ROOT, ".env")
E1_SESSION = r"..\e1_accuracy_test\e1_data\session_20261213_0051"   # radar calibration
ZONES = os.path.join(ROOT, "zones_home.csv")   # zones for daily use, redrawn from the measured floor plan
ROTATED_AT = pd.Timestamp("2026-12-13 00:35")   # before this the radar only had distance
RANGE_BANDS = [(1.05, "desk"), (1.80, "prayer"), (2.40, "kitchen"), (np.inf, "bed")]   # old orientation

LOOP_S = 30
SEEN_FRAC = 0.2            # a minute counts as "seen" if >= 20% of its frames have a target
STEP_MIN_M, STEP_MAX_M = 0.05, 1.5   # per-second moves counted as walking (smaller = jitter, larger = jump)
COMPANY_ON = 8             # 2+ people in >= half the frames for 8 of the last 10 minutes = company
COMPANY_OFF = 1            # ... and back to normal when it's 1 or fewer of the last 10
SNACK_VISITS = 3           # this many separate kitchen visits within an hour
DAYLIGHT_BEFORE_MIN = 60   # daylight check this long before sunset
SILENT_MIN = 10            # no radar frames at all for this long = logger problem
MIN_RUN = 3                # ignore detections that last less than this many minutes (noise)
AWAY_MIN = 90              # not seen this long, then seen again = woke up / came home
DESK_LIMIT_MIN = 60        # desk break after this long at the desk
DESK_REPEAT_MIN = 45       # and again after this much more
LATE_NIGHT = (1, 5)        # at the desk between 01:00 and 05:00 = late-night nudge
MORNING = (5, 16)          # first seen after a long gap in these hours = morning brief
LIE_IN_AT = "11:30"        # not seen since the night and last seen near the bed = lie-in nudge
SUMMARY_AT = "23:00"       # highlight of the day, sent the first time you're seen after this
PRAYERS = ["dhuhr", "asr", "maghrib", "isha"]
ISHA_END = "23:30"         # end of the isha window for the reminder
PRAYER_REMIND_MIN = 20     # remind this many minutes before a window ends
PRAYER_SEEN_MIN = 3        # minutes in the prayer zone that count as "already prayed"
DISCREET = True            # never name the prayer in the message (ntfy.sh is a public server)
WALK_MIN = 10              # minutes to walk to the station
LLM_MODEL = "llama3.2:3b"
LLM_TIMEOUT_S = 30

PERSONA = """You are MIRA, the voice of a smart room. Your humour is bone-dry British deadpan: understated,
slightly weary, never cruel, never cheerful. You state facts as if mildly unimpressed by them.
Rules:
- ONE notification, at most 25 words, usually two short sentences: the useful fact, then the dry aside.
- Use only the facts given. Never invent numbers, times, places or events. Use one or two facts, not all.
- No exclamation marks, no emojis, no questions to the user, no "Hey", no greetings like "Good morning".
- Never explain the joke. Never mention sensors, radar, data or being an AI unless the event says so.
Examples of the voice:
- Desk for 75 minutes: "75 minutes at the desk. The chair has started to take your shape."
- Raining soon: "Rain from 15:00. The umbrella is by the door, where it has always been."
- Train delayed: "The 10:42 is delayed. Thameslink remains committed to the bit."
- Up late: "It's 02:10. Tomorrow-you has asked me to pass on their disappointment."
"""
WEATHER = {0: "clear", 1: "mostly clear", 2: "partly cloudy", 3: "overcast", 45: "foggy", 48: "foggy",
           51: "light drizzle", 53: "drizzle", 55: "heavy drizzle", 61: "light rain", 63: "rain",
           65: "heavy rain", 71: "light snow", 73: "snow", 75: "heavy snow", 80: "rain showers",
           81: "rain showers", 82: "heavy showers", 95: "thunderstorm"}


def read_env(path):
    env = {}
    try:
        for line in open(path, encoding="utf-8"):
            if "=" in line and not line.lstrip().startswith("#"):
                k, v = line.split("=", 1)
                env[k.strip()] = v.strip().strip('"').strip("'")
    except FileNotFoundError:
        pass
    return env


ENV = read_env(ENV_FILE)
TOPIC = ENV.get("NTFY_TOPIC")            # kept in .env, like an API key: never in the code
CMD_TOPIC = ENV.get("NTFY_CMD_TOPIC")
if not TOPIC or not CMD_TOPIC:
    sys.exit("!! Add NTFY_TOPIC and NTFY_CMD_TOPIC to .env")


# ---------- where are you: radar frames -> one row per minute ----------
class Radar:
    def __init__(self):
        self.P, self.polys = self._calibration()
        self.minutes = pd.DataFrame(columns=["seen", "zone", "two", "metres"])

    @staticmethod
    def _calibration():
        labels = pd.read_csv(f"{E1_SESSION}/labels.csv", dtype={"target": str, "posture": str})
        marks = pd.read_csv(f"{E1_SESSION}/marks.csv", dtype={"id": str}).set_index("id")
        zones = pd.read_csv(ZONES)
        polys = [(z.zone, Path(np.array([[float(v) for v in p.split()] for p in z.corners.split("|")])))
                 for _, z in zones.iterrows()]
        db = sqlite3.connect(f"file:{RADAR_DB}?mode=ro", uri=True)
        src, dst = [], []
        for _, r in labels[(labels.kind == "static") & (labels.posture == "stand")].iterrows():
            w = pd.read_sql("SELECT x1, y1 FROM radar WHERE pc_time BETWEEN ? AND ? AND x1 IS NOT NULL",
                            db, params=(r.t_start + 1, r.t_end - 1))
            if len(w) >= 10:
                src.append(np.median(w.to_numpy() / 1000, axis=0))
                dst.append(marks.loc[r.target, ["x_m", "y_m"]].to_numpy(float))
        db.close()
        P, *_ = np.linalg.lstsq(np.c_[np.array(src), np.ones(len(src))], np.array(dst), rcond=None)
        return P, polys

    def _zones(self, frames):
        """Zone per frame; also room x, y (m) for frames after the rotation."""
        det = frames.x1.notna()
        frames["zone"] = None
        frames["rx"] = np.nan
        frames["ry"] = np.nan
        old = det & (frames.minute < ROTATED_AT)
        if old.any():
            r = np.hypot(frames.x1[old], frames.y1[old]).to_numpy() / 1000
            out = np.empty(len(r), dtype=object)
            lo = 0
            for hi, name in RANGE_BANDS:
                out[(r >= lo) & (r < hi)] = name
                lo = hi
            frames.loc[old, "zone"] = out
        new = det & (frames.minute >= ROTATED_AT)
        if new.any():
            pts = np.c_[frames.loc[new, ["x1", "y1"]].to_numpy() / 1000, np.ones(new.sum())] @ self.P
            out = np.full(len(pts), "room", dtype=object)
            for name, path in reversed(self.polys):
                out[path.contains_points(pts)] = name
            frames.loc[new, "zone"] = out
            frames.loc[new, "rx"], frames.loc[new, "ry"] = pts[:, 0], pts[:, 1]

    def minutes_between(self, t_from, t_to):
        """One row per minute: seen?, zone, share of frames with 2+ people, metres walked."""
        db = sqlite3.connect(f"file:{RADAR_DB}?mode=ro", uri=True)
        f = pd.read_sql("SELECT pc_time, x1, y1, x2 FROM radar WHERE pc_time >= ? AND pc_time < ?", db,
                        params=(t_from.timestamp(), t_to.timestamp()))
        db.close()
        if f.empty:
            return None
        f["minute"] = pd.to_datetime(f.pc_time, unit="s").dt.floor("min")
        self._zones(f)
        g = f.groupby("minute").agg(
            seen=("x1", lambda v: v.notna().mean() >= SEEN_FRAC),
            zone=("zone", lambda z: z.dropna().mode().iloc[0] if z.notna().any() else None),
            two=("x2", lambda v: v.notna().mean()))
        g.loc[~g.seen, "zone"] = None
        # metres walked: path of the per-second median position, ignoring jitter and jumps
        sec = f.dropna(subset=["rx"]).assign(s=lambda d: np.floor(d.pc_time)).groupby("s")[["rx", "ry"]].median()
        if len(sec) > 1:
            step = np.hypot(np.diff(sec.rx), np.diff(sec.ry))
            gap = np.diff(sec.index.to_numpy())
            ok = (step > STEP_MIN_M) & (step < STEP_MAX_M) & (gap <= 2)
            m = pd.to_datetime(sec.index[1:].to_numpy(), unit="s").floor("min")
            g["metres"] = pd.Series(np.where(ok, step, 0.0), index=m).groupby(level=0).sum()
        else:
            g["metres"] = np.nan
        return g

    def update(self, t_from, t_to):
        """Add the complete minutes in [t_from, t_to) to self.minutes."""
        g = self.minutes_between(t_from, t_to)
        if g is None:
            return
        self.minutes = pd.concat([self.minutes[~self.minutes.index.isin(g.index)], g]).sort_index()
        self.minutes = self.minutes[self.minutes.index >= t_to - pd.Timedelta(hours=30)]


class State:
    """Questions the rules ask about the minute table, as of time `now`.
    'Active' = seen somewhere other than the bed, with one-minute blips removed:
    the radar rarely sees you in bed, and odd single detections happen while you're out."""
    def __init__(self, m, now):
        self.now = now
        self.m = m[m.index < now]
        seen = self.m.seen.astype(bool).to_numpy()
        active = seen & (self.m.zone.to_numpy() != "bed")
        idx = np.flatnonzero(np.diff(np.r_[0, active.astype(int), 0]))
        for a, b in zip(idx[::2], idx[1::2]):
            if b - a < MIN_RUN:
                active[a:b] = False
        self.active = pd.Series(active, index=self.m.index)
        on = self.active[self.active]
        self.last_seen = on.index.max() if len(on) else None
        self.home_now = self.last_seen is not None and now - self.last_seen <= pd.Timedelta(minutes=2)
        self.zone = self.m.zone.get(self.last_seen) if self.home_now else None

    def streak(self, zone, tolerance=3):
        """Minutes you've been in `zone` up to now, ignoring breaks of <= tolerance minutes."""
        z = self.m.zone.to_numpy()[::-1]
        run, gap = 0, 0
        for v in z:
            if v == zone:
                run += 1 + gap
                gap = 0
            else:
                gap += 1
                if gap > tolerance:
                    break
        return run

    def minutes_in(self, zone, since):
        w = self.m[self.m.index >= since]
        return int((w.zone == zone).sum())

    def bed_seen(self, start, end):
        w = self.m[(self.m.index > start) & (self.m.index < end)]
        return bool((w.zone == "bed").any())

    def arrival(self):
        """If you just reappeared: (gap in minutes, came from bed?, when you vanished)."""
        if not self.home_now:
            return None
        a = self.active
        off = a[~a & (a.index < self.last_seen)]
        if off.empty:
            return None
        run_start = a[(a.index > off.index.max())].index.min()      # start of the current run
        if self.now - run_start > pd.Timedelta(minutes=MIN_RUN + 2):
            return None                                             # not just arrived
        before = a[(a.index < run_start) & a]
        if before.empty:
            return None
        vanished = before.index.max()
        gap = (run_start - vanished).total_seconds() / 60
        return gap, self.bed_seen(vanished, run_start), vanished


# ---------- external data, as it stood at `now` ----------
def ext_query(sql, params=()):
    db = sqlite3.connect(f"file:{EXT_DB}?mode=ro", uri=True)
    try:
        return pd.read_sql(sql, db, params=params)
    except Exception:
        return pd.DataFrame()
    finally:
        db.close()


def utc_iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%S+00:00")


def weather_at(now):
    w = ext_query("SELECT * FROM weather WHERE polled_at <= ? ORDER BY polled_at DESC LIMIT 1", (utc_iso(now),))
    f = ext_query("SELECT * FROM forecast WHERE polled_at = (SELECT MAX(polled_at) FROM forecast WHERE polled_at <= ?)",
                  (utc_iso(now),))
    out = {}
    if len(w):
        r = w.iloc[0]
        out.update(temp_c=round(float(r.temp_c)), feels_like_c=round(float(r.apparent_c)),
                   sky_now=WEATHER.get(int(r.weather_code), "unsettled"))
    if len(f):
        f["t"] = pd.to_datetime(f.forecast_time)
        nxt = f[(f.t >= now.floor("h")) & (f.t < now + pd.Timedelta(hours=3))]
        if len(nxt):
            out["rain_chance_next_3h_percent"] = int(nxt.precip_prob.max())
            wet = nxt[nxt.precip_prob >= 50]
            if len(wet):
                out["rain_likely_from"] = wet.t.min().strftime("%H:%M")
    return out


def prayer_windows(now):
    p = ext_query("SELECT * FROM prayer_times WHERE date = ?", (now.strftime("%Y-%m-%d"),))
    if p.empty:
        return {}
    r = p.iloc[0]
    day = now.normalize()
    t = {k: day + pd.Timedelta(hours=int(r[k][:2]), minutes=int(r[k][3:5]))
         for k in ["fajr", "sunrise", "dhuhr", "asr", "maghrib", "isha"]}
    t["isha_end"] = day + pd.Timedelta(hours=int(ISHA_END[:2]), minutes=int(ISHA_END[3:]))
    ends = {"fajr": t["sunrise"], "dhuhr": t["asr"], "asr": t["maghrib"], "maghrib": t["isha"], "isha": t["isha_end"]}
    return {k: (t[k], ends[k]) for k in ["fajr", "dhuhr", "asr", "maghrib", "isha"]}


def trains_at(now):
    tr = ext_query("SELECT * FROM trains WHERE polled_at = (SELECT MAX(polled_at) FROM trains WHERE polled_at <= ?)",
                   (utc_iso(now),))
    if tr.empty:
        return []
    out = []
    for _, r in tr.iterrows():
        dep = now.normalize() + pd.Timedelta(hours=int(r["std"][:2]), minutes=int(r["std"][3:5]))
        if dep < now - pd.Timedelta(hours=12):
            dep += pd.Timedelta(days=1)
        status = ("cancelled" if r.cancelled or r.etd == "Cancelled" else
                  "on time" if r.etd == "On time" else
                  "delayed" if r.etd == "Delayed" else f"expected {r.etd}")
        out.append({"time": r["std"], "dep": dep, "status": status, "reason": r.reason})
    return sorted(out, key=lambda x: x["dep"])


# ---------- sending ----------
class Sender:
    def __init__(self, dry=False, use_llm=True, log=True):
        self.dry, self.use_llm, self.log = dry, use_llm, log
        self.mode = "dry" if dry else "live"
        self.db = sqlite3.connect(NOTIFY_DB)
        self.db.execute("""CREATE TABLE IF NOT EXISTS notifications (
            id INTEGER PRIMARY KEY, sent_at TEXT, rule TEXT, day TEXT, facts TEXT, message TEXT,
            used_llm INTEGER, llm_ms REAL, send_ms REAL, ok INTEGER, error TEXT, mode TEXT)""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS feedback (
            received_at TEXT, notif_id INTEGER, value TEXT, raw TEXT)""")
        self.db.execute("""CREATE TABLE IF NOT EXISTS daily_stats (
            day TEXT PRIMARY KEY, stats TEXT)""")
        self.db.commit()
        self.replay_log = []          # replay mode keeps its own log in memory
        self.snoozed = {}             # rule -> until
        self.handled = set()          # returns already greeted
        self.hold = None              # "company" or "prayer": nothing is sent meanwhile
        self.held = set()             # rules held back during the current hold
        self.queue = []               # ... and the messages waiting for it to end
        self.company = False
        self.ready = None             # the train quoted by "getting ready"
        self.stats_cache = {}         # replay: daily stats in memory
        self.radar = None

    def sent(self, rule, day=None, within_min=None, now=None):
        rows = [r for r in self.replay_log if r["rule"] == rule] if not self.log else [
            {"rule": rule, "day": d, "sent_at": pd.Timestamp(s)} for d, s in self.db.execute(
                "SELECT day, sent_at FROM notifications WHERE rule = ? AND mode = ?", (rule, self.mode))]
        if day is not None:
            rows = [r for r in rows if r["day"] == day]
        if within_min is not None:
            rows = [r for r in rows if now - r["sent_at"] < pd.Timedelta(minutes=within_min)]
        return bool(rows)

    def phrase(self, event, facts, fallback, now):
        if not self.use_llm:
            return fallback, False, 0.0
        facts = {**facts, "current_time": now.strftime("%H:%M"), "day": now.strftime("%A")}
        rules = PERSONA + (" Never mention prayer, religion or what the reminder is for." if DISCREET else "")
        prompt = f"{rules}\nEvent: {event}\nFacts: {json.dumps(facts, default=str)}\nNotification:"
        t0 = time.perf_counter()
        try:
            r = requests.post("http://localhost:11434/api/generate",
                              json={"model": LLM_MODEL, "prompt": prompt, "stream": False,
                                    "options": {"temperature": 0.8, "num_predict": 60}},
                              timeout=LLM_TIMEOUT_S)
            text = r.json()["response"].strip().strip('"').split("\n")[0].strip().strip('"')
            return (text or fallback), bool(text), (time.perf_counter() - t0) * 1000
        except Exception:
            return fallback, False, (time.perf_counter() - t0) * 1000

    def send(self, rule, now, day, title, event, facts, fallback, tags="", priority="default", snooze=False):
        if self.hold and not rule.startswith("company"):
            if rule not in self.held:                 # queued, sent when the hold ends
                self.held.add(rule)
                self.queue.append(dict(rule=rule, queued=now, day=day, title=title, event=event, facts=facts,
                                       fallback=fallback, tags=tags, priority=priority, snooze=snooze))
                print(f"  {now:%H:%M}  held ({self.hold}): {rule}")
            return
        msg, used_llm, llm_ms = self.phrase(event, facts, fallback, now)
        if not self.log:
            self.replay_log.append({"rule": rule, "day": day, "sent_at": now, "message": msg})
            print(f"  {now:%H:%M}  [{rule}] {title}: {msg}")
            return
        cur = self.db.execute(
            "INSERT INTO notifications (sent_at, rule, day, facts, message, used_llm, llm_ms, mode) VALUES (?,?,?,?,?,?,?,?)",
            (now.isoformat(timespec="seconds"), rule, day, json.dumps(facts, default=str), msg, int(used_llm),
             round(llm_ms, 1), self.mode))
        nid = cur.lastrowid
        ok, err, send_ms = 1, None, 0.0
        if self.dry:
            print(f"[dry] {now:%H:%M} [{rule}] {title}: {msg}")
        else:
            cmd = f"https://ntfy.sh/{CMD_TOPIC}"
            actions = [f"http, Useful, {cmd}, method=POST, body=fb {nid} up, clear=true",
                       f"http, Not useful, {cmd}, method=POST, body=fb {nid} down, clear=true"]
            if snooze:
                actions.insert(0, f"http, Snooze 30m, {cmd}, method=POST, body=snooze {rule} 30 {nid}, clear=true")
            t0 = time.perf_counter()
            try:
                r = requests.post(f"https://ntfy.sh/{TOPIC}", data=msg.encode("utf-8"), timeout=10,
                                  headers={"Title": title, "Priority": priority, "Tags": tags,
                                           "Actions": "; ".join(actions)})
                r.raise_for_status()
            except Exception as e:
                ok, err = 0, repr(e)[:300]
            send_ms = (time.perf_counter() - t0) * 1000
            print(f"{now:%H:%M} [{rule}] {'sent' if ok else 'FAILED'}: {msg}")
        self.db.execute("UPDATE notifications SET send_ms = ?, ok = ?, error = ? WHERE id = ?",
                        (round(send_ms, 1), ok, err, nid))
        self.db.commit()

    def poll_commands(self, since):
        """Button taps come back as messages on the command topic."""
        try:
            r = requests.get(f"https://ntfy.sh/{CMD_TOPIC}/json", params={"poll": "1", "since": since}, timeout=10)
            lines = [json.loads(x) for x in r.text.splitlines() if x.strip()]
        except Exception:
            return since
        for m in lines:
            if m.get("event") != "message":
                continue
            since = m["id"]
            parts = m.get("message", "").split()
            at = datetime.fromtimestamp(m["time"]).isoformat(timespec="seconds")
            if parts[:1] == ["fb"] and len(parts) == 3:
                self.db.execute("INSERT INTO feedback VALUES (?,?,?,?)", (at, int(parts[1]), parts[2], m["message"]))
                print(f"feedback: notification {parts[1]} -> {parts[2]}")
            elif parts[:1] == ["snooze"] and len(parts) >= 3:
                self.snoozed[parts[1]] = pd.Timestamp.now() + pd.Timedelta(minutes=int(parts[2]))
                nid = int(parts[3]) if len(parts) > 3 else None
                self.db.execute("INSERT INTO feedback VALUES (?,?,?,?)", (at, nid, "snooze", m["message"]))
                print(f"snoozed {parts[1]} for {parts[2]} min")
        self.db.commit()
        return since


# ---------- the rules ----------
def day_key(now):
    """After-midnight hours count as the previous day (late nights)."""
    return (now - pd.Timedelta(hours=4)).strftime("%Y-%m-%d")


def at(now, hhmm):
    return now.normalize() + pd.Timedelta(hours=int(hhmm[:2]), minutes=int(hhmm[3:]))


def next_trains(now, n=2):
    ok = [t for t in trains_at(now) if t["dep"] >= now + pd.Timedelta(minutes=WALK_MIN)]
    return ok[:n]


def check(S, now, s):
    day = day_key(now)
    hour = now.hour + now.minute / 60
    windows = prayer_windows(now)

    # 0. holds: company mode (2+ people) and do-not-disturb while in the prayer zone
    last10 = S.m[S.m.index >= now - pd.Timedelta(minutes=10)]
    crowded = int(((last10.two.astype(float) >= 0.5) & last10.seen.astype(bool)).sum())
    if not s.company and crowded >= COMPANY_ON:
        s.company = True
        s.hold = None
        s.send("company_on", now, day, "Company", "other people have arrived; MIRA will stay quiet until they leave",
               {}, "You have company. I'll pretend I'm a normal room.", tags="busts_in_silhouette")
    elif s.company and crowded <= COMPANY_OFF:
        s.company = False
        s.hold = None
        s.send("company_off", now, day, "Back to normal", "the visitors have left; MIRA resumes",
               {}, "They've gone. Normal levels of judgement resume.", tags="wave")
    new_hold = "company" if s.company else ("prayer" if S.zone == "prayer" else None)
    if new_hold != s.hold:
        s.hold = new_hold
        if not new_hold:                         # hold over: send what waited (if under an hour old)
            queue, s.queue, s.held = s.queue, [], set()
            for q in queue:
                if now - q.pop("queued") <= pd.Timedelta(minutes=60):
                    s.send(now=now, **q)

    # 1. woke up / came home
    arr = S.arrival()
    if arr and arr[2] not in s.handled:
        gap, from_bed, vanished = arr
        s.handled.add(vanished)            # one message per return
        if gap >= AWAY_MIN and MORNING[0] <= hour < MORNING[1] \
                and not s.sent("morning_brief", day=now.strftime("%Y-%m-%d")):
            facts = weather_at(now)
            tr = next_trains(now, 1)
            if tr:
                facts["next_train_to_blackfriars"] = f"{tr[0]['time']} ({tr[0]['status']})"
            nxt = [(k, w[0]) for k, w in windows.items() if w[0] > now and k in PRAYERS]
            if nxt and not DISCREET:
                facts["next_prayer"] = f"{nxt[0][0]} at {nxt[0][1]:%H:%M}"
            fb = (f"Morning. It's {facts.get('temp_c', '?')}C and {facts.get('sky_now', 'unclear')}"
                  f"{', rain likely from ' + facts['rain_likely_from'] if 'rain_likely_from' in facts else ''}.")
            s.send("morning_brief", now, now.strftime("%Y-%m-%d"), "Good morning",
                   "user has just got up; give a short morning brief", facts, fb, tags="sunrise")
        elif gap >= AWAY_MIN and not s.sent("welcome_home", within_min=120, now=now):
            facts = {"not_seen_for": f"{int(gap // 60)} h {int(gap % 60)} min", **weather_at(now)}
            fb = f"Back after {facts['not_seen_for']}. The room stayed exactly where you left it."
            s.send("welcome_home", now, day, "Welcome back",
                   "user has just come back into the room after a long time out of view (out, or asleep)",
                   facts, fb, tags="house")

    # 1b. watchdog: the radar logger has gone quiet (no frames at all, not just no one seen)
    if len(S.m):
        silent = (now - S.m.index.max()).total_seconds() / 60
        if silent >= SILENT_MIN and not s.sent("radar_silent", within_min=180, now=now):
            s.send("radar_silent", now, day, "Radar offline",
                   "no radar data has arrived for a while; the logger may have stopped",
                   {"minutes_without_data": int(silent)},
                   f"No radar data for {int(silent)} minutes. Either the logger has stopped or you've become very still.",
                   tags="warning", priority="high")

    # 2. desk break
    desk = S.streak("desk") if S.zone == "desk" else 0
    if desk >= DESK_LIMIT_MIN and not s.sent("desk_break", within_min=DESK_REPEAT_MIN, now=now) \
            and s.snoozed.get("desk_break", now - pd.Timedelta(seconds=1)) < now:
        s.send("desk_break", now, day, "Desk check", "user has been at the desk a long time without a break",
               {"minutes_at_desk": desk},
               f"{desk} minutes at the desk. The chair has started to take your shape.",
               tags="hourglass", snooze=True)

    # 3. late night at the desk
    if LATE_NIGHT[0] <= hour < LATE_NIGHT[1] and S.zone == "desk" and S.streak("desk") >= 10 \
            and not s.sent("late_night", day=day):
        s.send("late_night", now, day, "It's late", "user is still at the desk late at night",
               {"time": now.strftime("%H:%M")},
               f"It's {now:%H:%M}. Tomorrow-you has asked me to pass on their disappointment.", tags="zzz")

    # 4. lie-in: not seen since the night, last seen near the bed
    if at(now, LIE_IN_AT) <= now < at(now, "15:00") and not S.home_now and S.last_seen is not None \
            and S.last_seen < now.normalize() + pd.Timedelta(hours=5) \
            and S.bed_seen(S.last_seen, now) \
            and not s.sent("lie_in", day=now.strftime("%Y-%m-%d")) \
            and not s.sent("morning_brief", day=now.strftime("%Y-%m-%d")):
        facts = {"not_seen_since": S.last_seen.strftime("%H:%M"), **weather_at(now)}
        s.send("lie_in", now, now.strftime("%Y-%m-%d"), "Still there?",
               "the user seems to still be in bed late in the morning", facts,
               f"It's {now:%H:%M}. Last seen at {facts['not_seen_since']}. Just confirming you still exist.",
               tags="bed")

    # 5. getting ready: at the mirror for 2+ minutes in the daytime -> trains and rain
    if S.zone == "mirror" and S.streak("mirror", tolerance=1) >= 2 and 6 <= hour < 16 \
            and not s.sent("getting_ready", day=now.strftime("%Y-%m-%d")):
        tr = next_trains(now, 2)
        facts = weather_at(now)
        if tr:
            facts["next_trains_to_blackfriars"] = [f"{t['time']} ({t['status']})" for t in tr]
            facts["minutes_until_first"] = int((tr[0]["dep"] - now).total_seconds() // 60)
        fb = (f"Next train {tr[0]['time']} ({tr[0]['status']}), in {facts['minutes_until_first']} min. "
              if tr else "No trains found. ") + \
             (f"Rain chance {facts['rain_chance_next_3h_percent']}%." if "rain_chance_next_3h_percent" in facts else "")
        if tr and not s.hold:
            s.ready = {"time": tr[0]["time"], "dep": tr[0]["dep"]}
        s.send("getting_ready", now, now.strftime("%Y-%m-%d"), "Heading out?",
               "user is getting ready at the mirror and will probably leave soon", facts, fb,
               tags="steam_locomotive", priority="high")

    # 6. train trouble after getting ready
    if s.sent("getting_ready", within_min=60, now=now) and not s.sent("train_alert", within_min=60, now=now):
        bad = [t for t in next_trains(now, 3) if t["status"] in ("cancelled", "delayed")]
        if bad:
            t = bad[0]
            facts = {"train": t["time"], "status": t["status"], "reason": t["reason"] or "not given"}
            s.send("train_alert", now, day, "Train problem", "the user's train has a problem", facts,
                   f"The {t['time']} is {t['status']}. {t['reason'] or ''}".strip(), tags="warning", priority="high")

    # 7. prayer reminder: window ends soon, you're home, not seen in the prayer zone since it started
    for p in PRAYERS:
        if p not in windows:
            continue
        start, end = windows[p]
        if end - pd.Timedelta(minutes=PRAYER_REMIND_MIN) <= now < end and S.home_now \
                and S.minutes_in("prayer", start) < PRAYER_SEEN_MIN \
                and not s.sent(f"prayer_{p}", day=now.strftime("%Y-%m-%d")):
            left = int((end - now).total_seconds() // 60)
            facts = {"minutes_left": left} if DISCREET else {"prayer": p, "minutes_left": left, "ends": f"{end:%H:%M}"}
            fb = (f"Gentle reminder: {left} minutes left." if DISCREET
                  else f"{p.title()} ends at {end:%H:%M}, {left} minutes left.")
            s.send(f"prayer_{p}", now, now.strftime("%Y-%m-%d"), "Reminder",
                   "a time window the user cares about is closing soon", facts, fb, tags="bell")

    # 8. missed train: "getting ready" quoted a train, it has left, and you're still in the room
    if s.ready and S.home_now and s.ready["dep"] + pd.Timedelta(minutes=1) <= now <= s.ready["dep"] + pd.Timedelta(minutes=30):
        nxt = next_trains(now, 1)
        facts = {"missed_train": s.ready["time"]}
        if nxt:
            facts["next_train"] = f"{nxt[0]['time']} ({nxt[0]['status']})"
        fb = f"The {s.ready['time']} has left without you." + \
             (f" The {nxt[0]['time']} is still believing in you." if nxt else "")
        s.send("missed_train", now, day, "Missed it", "the user was getting ready but is still home after their train left",
               facts, fb, tags="snail", priority="high")
        s.ready = None
    elif s.ready and now > s.ready["dep"] + pd.Timedelta(minutes=30):
        s.ready = None

    # 9. snack radar: several separate kitchen visits within an hour
    visits = kitchen_visits(S.m[S.m.index >= now - pd.Timedelta(minutes=60)])
    if visits >= SNACK_VISITS and S.home_now and not s.sent("snack_radar", within_min=120, now=now):
        s.send("snack_radar", now, day, "Snack radar", "the user keeps going back to the kitchen",
               {"kitchen_visits_last_hour": visits},
               f"{visits} kitchen visits in an hour. The fridge contents have not changed since the last one.", tags="cookie")

    # 10. daylight check: an hour before sunset, home, and not been out today
    if "maghrib" in windows:
        sunset = windows["maghrib"][0]                      # maghrib is at sunset
        if sunset - pd.Timedelta(minutes=DAYLIGHT_BEFORE_MIN) <= now < sunset - pd.Timedelta(minutes=DAYLIGHT_BEFORE_MIN - 10) \
                and S.home_now and not s.sent("daylight", day=now.strftime("%Y-%m-%d")):
            a = S.active[S.active.index >= now.normalize() + pd.Timedelta(hours=5)].to_numpy()
            if a.any():
                a = a[np.argmax(a):]                         # from when you were first up today
                runs = np.diff(np.flatnonzero(np.diff(np.r_[1, a.astype(int), 1])))[::2] if (~a).any() else [0]
                longest_off = max(runs) if len(runs) else 0
                if longest_off < AWAY_MIN:
                    facts = {"sunset": f"{sunset:%H:%M}", "minutes_of_daylight_left": int((sunset - now).total_seconds() // 60),
                             **weather_at(now)}
                    s.send("daylight", now, now.strftime("%Y-%m-%d"), "Daylight",
                           "the user hasn't left the house today and the sun sets soon", facts,
                           f"Sunset at {sunset:%H:%M} and you haven't been outside. The sky is still there. Allegedly.",
                           tags="sunny")

    # 11. highlight of the day: the stat most unlike your usual, first time you're seen after SUMMARY_AT
    if (now >= at(now, SUMMARY_AT) or now.hour < 4) and S.home_now and not s.sent("highlight", day=day):
        today = day_stats(S.m[S.m.index >= pd.Timestamp(day) + pd.Timedelta(hours=5)])
        hist = history_stats(s, day)
        name, facts, fb = pick_highlight(today, hist)
        s.send("highlight", now, day, "Today's highlight", "share one highlight stat about the user's day", facts, fb,
               tags="trophy")
        if s.log:
            s.db.execute("INSERT OR REPLACE INTO daily_stats VALUES (?, ?)", (day, json.dumps(today)))
            s.db.commit()
        else:
            s.stats_cache[day] = today


# ---------- highlight stats ----------
def kitchen_visits(w, min_stay=2, min_apart=5):
    """Separate trips to the kitchen: >= min_stay minutes there, >= min_apart minutes away in between
    (so flickering at the zone edge is not counted as lots of visits)."""
    z = (w.zone == "kitchen").to_numpy()
    visits, run, away = 0, 0, min_apart
    for v in z:
        if v:
            run += 1
            if run == min_stay and away >= min_apart:
                visits += 1
            if run >= min_stay:
                away = 0
        else:
            run = 0
            away += 1
    return visits


def day_stats(w):
    z = w.zone.to_numpy()
    desk = (z == "desk").astype(int)
    longest, run, gap = 0, 0, 0
    for v in desk:                              # longest desk session, allowing breaks of <= 3 min
        if v:
            run, gap = run + 1 + gap, 0
        else:
            gap += 1
            if gap > 3:
                run, gap = 0, 0
        longest = max(longest, run)
    metres = float(np.nansum(w.metres.astype(float))) if w.metres.notna().any() else None
    return {"desk_minutes": int(desk.sum()), "longest_desk_session": int(longest),
            "kitchen_visits": kitchen_visits(w),
            "hours_in_room": round(float(w.seen.astype(bool).sum()) / 60, 1),
            "metres_walked": round(metres) if metres else None}


def history_stats(s, day, n=7):
    """Stats for up to n earlier days: from the log, else worked out from the radar once."""
    out = []
    for k in range(1, n + 1):
        d = (pd.Timestamp(day) - pd.Timedelta(days=k)).strftime("%Y-%m-%d")
        if s.log:
            row = s.db.execute("SELECT stats FROM daily_stats WHERE day = ?", (d,)).fetchone()
            st = json.loads(row[0]) if row else None
        else:
            st = s.stats_cache.get(d)
        if st is None and s.radar is not None:
            g = s.radar.minutes_between(pd.Timestamp(d) + pd.Timedelta(hours=5), pd.Timestamp(d) + pd.Timedelta(hours=28))
            if g is not None and g.seen.sum() > 60:
                st = day_stats(g)
                if s.log:
                    s.db.execute("INSERT OR REPLACE INTO daily_stats VALUES (?, ?)", (d, json.dumps(st)))
                    s.db.commit()
                else:
                    s.stats_cache[d] = st
        if st:
            out.append(st)
    return out


def pick_highlight(today, hist):
    def hm(m):
        return f"{m // 60} h {m % 60} min" if m >= 60 else f"{m} min"
    lines = {
        "longest_desk_session": lambda v, u, rec: f"Longest desk session: {hm(v)}{', a new record' if rec else ''}"
                                                  f" (usual {hm(u)}). Your chair has filed a complaint.",
        "desk_minutes": lambda v, u, rec: f"{hm(v)} at the desk today, against a usual {hm(u)}."
                                          f"{' A new record.' if rec else ''}",
        "kitchen_visits": lambda v, u, rec: f"{v} kitchen visits today, usual {u}. The fridge is not a portal.",
        "metres_walked": lambda v, u, rec: f"You walked {v} m today without leaving the room (usual {u} m)."
                                           f"{' A new record.' if rec else ''}",
        "hours_in_room": lambda v, u, rec: f"{v} h in the room today, usual {u} h.",
    }
    best = None
    for k in lines:
        v = today.get(k)
        past = [h[k] for h in hist if h.get(k) is not None]
        if v is None or len(past) < 2 or np.mean(past) <= 0 or v <= 0:
            continue
        score = abs(np.log(v / np.mean(past)))
        if best is None or score > best[0]:
            best = (score, k, v, np.mean(past), v > max(past))
    if best is None:                                   # not enough history yet
        v = today["longest_desk_session"]
        return "longest_desk_session", {"longest_desk_session_min": v}, \
            f"Longest desk session today: {hm(v)}. Noted, for the record."
    _, k, v, mean, rec = best
    u = round(mean, 1) if k == "hours_in_room" else int(round(mean))
    facts = {"stat": k.replace("_", " "), "today": v, "usual": u, "new_record": bool(rec)}
    return k, facts, lines[k](v, u, rec)


# ---------- main loops ----------
def live(dry):
    radar, s = Radar(), Sender(dry=dry)
    s.radar = radar
    now = pd.Timestamp.now().floor("min")
    radar.update(now - pd.Timedelta(hours=30), now)
    since = "5m"
    print(f"MIRA running ({'dry run' if dry else 'sending to ntfy.sh/' + TOPIC}). Ctrl+C to stop.")
    while True:
        try:
            now = pd.Timestamp.now()
            radar.update(now.floor("min") - pd.Timedelta(minutes=3), now.floor("min"))
            check(State(radar.minutes, now.floor("min")), now.floor("min"), s)
            since = s.poll_commands(since)
        except KeyboardInterrupt:
            raise
        except Exception as e:
            print(f"{datetime.now():%H:%M:%S} loop error: {e!r}")
        time.sleep(LOOP_S)


def replay(date, use_llm):
    radar, s = Radar(), Sender(use_llm=use_llm, log=False)
    s.radar = radar
    t0 = pd.Timestamp(date) + pd.Timedelta(hours=4)
    radar.update(t0 - pd.Timedelta(hours=26), t0 + pd.Timedelta(hours=24))
    print(f"Replaying {date} 04:00 -> next day 04:00 (nothing is sent)")
    for now in pd.date_range(t0, t0 + pd.Timedelta(hours=24), freq="min"):
        check(State(radar.minutes, now), now, s)
    os.makedirs("results", exist_ok=True)
    pd.DataFrame(s.replay_log).to_csv(f"results/replay_{date}.csv", index=False)
    print(f"{len(s.replay_log)} notifications -> results/replay_{date}.csv")


if __name__ == "__main__":
    args = sys.argv[1:]
    if "--test" in args:
        Sender().send("test", pd.Timestamp.now().floor("min"), "test", "MIRA", "a system test",
                      {}, "Systems online. Tap a button, I'm curious.", tags="robot", snooze=True)
    elif "--replay" in args:
        replay(args[args.index("--replay") + 1], "--llm" in args)
    else:
        live("--dry" in args)