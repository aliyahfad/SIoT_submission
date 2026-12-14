
# every time script is run, it fetches current weather and adds data as a new row to siot_external.db databse to build up history over time

import requests
import os
import time
import sqlite3
from datetime import datetime, timezone, date

DB_PATH = "siot_external.db"

# weather constants
LAT = 51.571297
LON = -0.2228664


URL = "https://api.open-meteo.com/v1/forecast"
PARAMS = {
    "latitude": LAT,
    "longitude": LON,
    "current": [
        "temperature_2m",
        "precipitation",
        "apparent_temperature",
        "weather_code",
        "wind_speed_10m",
    ],
}
FORECAST_PARAMS = {
    "latitude": LAT,
    "longitude": LON,
    "hourly": ["temperature_2m", "precipitation_probability", "precipitation", "weather_code"],
    "forecast_hours": 12,          # the next 12 hours
    "timezone": "GMT",             # same as your current-weather times
}

#train constants
RDM_KEY = os.environ.get("RDM_API_KEY", "")
RDM_URL = "https://api1.raildata.org.uk/1010-live-departure-board-dep1_2/LDBWS/api/20220120/GetDepartureBoard/"
HOME_CRS = "BCZ"   # Brent Cross West
TO_CRS = "BFR"     # Blackfriars

# prayer time constants
PRAYER_URL = "https://www.londonprayertimes.com/api/times/"
PRAYER_KEY = os.environ.get("PRAYER_API_KEY", "")   

def get_weather():
    """Call the API and return just the values we want, as a dict."""
    r = requests.get(URL, params=PARAMS, timeout=10)  # timeout: don't hang forever
    # stops program is api run has errors - bad data is not saved
    r.raise_for_status()
    current = r.json()["current"]      # the part you printed
    return {
        "reading_time": current["time"],   # Open-Meteo's time for the reading (GMT)
        "temp_c": current["temperature_2m"],
        "apparent_c": current["apparent_temperature"],
        "precip_mm": current["precipitation"],
        "weather_code": current["weather_code"],
        "wind_kmh": current["wind_speed_10m"],
    }

def get_forecast():
    r = requests.get(URL, params=FORECAST_PARAMS, timeout=10)
    r.raise_for_status()
    h = r.json()["hourly"]         # each value is a list, one entry per hour
    return [{"forecast_time": h["time"][i],
             "temp_c": h["temperature_2m"][i],
             "precip_prob": h["precipitation_probability"][i],
             "precip_mm": h["precipitation"][i],
             "weather_code": h["weather_code"][i]} for i in range(len(h["time"]))]

def get_trains():
    r = requests.get(
        RDM_URL + HOME_CRS,
        headers={"x-apikey": RDM_KEY.strip(),
                 "User-Agent": "SIoT-coursework/1.0 (student project)",
                 "Accept": "application/json"},
        params={"numRows": 10, "filterCrs": TO_CRS, "filterType": "to"},
        timeout=10,
    )
    r.raise_for_status()
    trains = []
    for t in r.json().get("trainServices") or []:
        trains.append({
            "service_id": t.get("serviceID"),
            "std": t.get("std"),
            "etd": t.get("etd"),
            "platform": t.get("platform"),
            "destination": t["destination"][0]["locationName"],
            "cancelled": int(t.get("isCancelled", False)),
            "reason": t.get("delayReason") or t.get("cancelReason"),
        })
    return trains

def get_prayer_times():
    r = requests.get(PRAYER_URL,
                     params={"format": "json", "key": PRAYER_KEY,
                             "date": date.today().isoformat(), "24hours": "true"},
                     headers={"User-Agent": "SIoT-coursework/1.0 (student project)"},
                     timeout=10)
    r.raise_for_status()
    p = r.json()
    return {k: p[k] for k in ["date", "fajr", "sunrise", "dhuhr", "asr", "magrib", "isha"]}

def setup_db():
    """Open (or create) the database file and make sure the table exists."""
    con = sqlite3.connect(DB_PATH)
    con.execute("""
        CREATE TABLE IF NOT EXISTS weather (
            polled_at    TEXT,     -- when WE asked (UTC), lines up with sensor data
            reading_time TEXT,     -- when Open-Meteo says the reading is for
            temp_c       REAL,
            apparent_c   REAL,
            precip_mm    REAL,
            weather_code INTEGER,
            wind_kmh     REAL
        )
    """)

    con.execute("""
        CREATE TABLE IF NOT EXISTS forecast (
            polled_at     TEXT,     -- when we asked (UTC)
            forecast_time TEXT,     -- the hour the forecast is for (GMT)
            lead_h        INTEGER,  -- how many hours ahead (0 = this hour)
            temp_c REAL, precip_prob INTEGER, precip_mm REAL, weather_code INTEGER
        )
    """)

    con.execute("""
        CREATE TABLE IF NOT EXISTS prayer_times (
            date TEXT PRIMARY KEY,
            fajr TEXT, sunrise TEXT, dhuhr TEXT, asr TEXT,
            maghrib TEXT, isha TEXT, polled_at TEXT
        )
    """)

    con.execute("""
        CREATE TABLE IF NOT EXISTS poll_log (
            polled_at  TEXT,      -- when the attempt happened (UTC)
            ok         INTEGER,   -- 1 = worked, 0 = failed
            latency_ms REAL,      -- how long the request took
            error      TEXT       -- what went wrong (NULL if ok)
        )
    """)

    con.execute("""
        CREATE TABLE IF NOT EXISTS trains (
            polled_at TEXT, service_id TEXT, std TEXT, etd TEXT,
            platform TEXT, destination TEXT, cancelled INTEGER, reason TEXT
        )
    """)
    try:
        con.execute("ALTER TABLE poll_log ADD COLUMN source TEXT")
    except sqlite3.OperationalError:
        pass   # column already exists
    return con


def save_weather(con, w):
    """Insert one row. The ? placeholders are filled in order from the tuple."""
    polled_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    con.execute(
        "INSERT INTO weather VALUES (?, ?, ?, ?, ?, ?, ?)",
        (polled_at, w["reading_time"], w["temp_c"], w["apparent_c"],
         w["precip_mm"], w["weather_code"], w["wind_kmh"]),
    )
    con.commit()   # without this, nothing is written to the file

def do_forecast(con):
    hour = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H")
    if con.execute("SELECT 1 FROM forecast WHERE polled_at LIKE ?", (hour + "%",)).fetchone():
        return                     # already saved this hour
    polled_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = [(polled_at, f["forecast_time"], i, f["temp_c"], f["precip_prob"],
             f["precip_mm"], f["weather_code"]) for i, f in enumerate(get_forecast())]
    con.executemany("INSERT INTO forecast VALUES (?, ?, ?, ?, ?, ?, ?)", rows)
    con.commit()

def save_trains(con, trains):
    polled_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = [(polled_at, t["service_id"], t["std"], t["etd"], t["platform"],
             t["destination"], t["cancelled"], t["reason"]) for t in trains]
    con.executemany("INSERT INTO trains VALUES (?, ?, ?, ?, ?, ?, ?, ?)", rows)
    con.commit()

def save_prayer_times(con, p):
    polled_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    con.execute("INSERT INTO prayer_times VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (p["date"], p["fajr"], p["sunrise"], p["dhuhr"], p["asr"],
                 p["magrib"], p["isha"], polled_at))
    con.commit()




def do_weather(con):
    save_weather(con, get_weather())

def do_trains(con):
    save_trains(con, get_trains())

def do_prayers(con):
    today = date.today().isoformat()
    if con.execute("SELECT 1 FROM prayer_times WHERE date = ?", (today,)).fetchone():
        return    # today's already saved
    save_prayer_times(con, get_prayer_times())

def poll_source(con, name, job):
    polled_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    start = time.perf_counter()
    try:
        job(con)
        ok, error = 1, None
    except Exception as e:
        ok, error = 0, repr(e)[:300]
    latency_ms = (time.perf_counter() - start) * 1000
    con.execute("INSERT INTO poll_log (polled_at, ok, latency_ms, error, source) VALUES (?, ?, ?, ?, ?)",
                (polled_at, ok, round(latency_ms, 1), error, name))
    con.commit()
    print(polled_at, name, "ok" if ok else f"FAILED: {error}", f"{latency_ms:.0f} ms")


if __name__ == "__main__":
    INTERVAL_S = 300                       # 5 minutes
    con = setup_db()
    while True:
        start = time.time()
        poll_source(con, "weather", do_weather)
        poll_source(con, "trains", do_trains)
        poll_source(con, "prayers", do_prayers)
        poll_source(con, "forecast", do_forecast)
        elapsed = time.time() - start
        time.sleep(max(0, INTERVAL_S - elapsed))
