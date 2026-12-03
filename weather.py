
# every time script is run, it fetches current weather and adds data as a new row to siot_external.db databse to build up history over time

import requests
import time
import sqlite3
from datetime import datetime, timezone

LAT = 51.571297
LON = -0.2228664
DB_PATH = "siot_external.db"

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
        CREATE TABLE IF NOT EXISTS poll_log (
            polled_at  TEXT,      -- when the attempt happened (UTC)
            ok         INTEGER,   -- 1 = worked, 0 = failed
            latency_ms REAL,      -- how long the request took
            error      TEXT       -- what went wrong (NULL if ok)
        )
    """)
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

def poll_once(con):
    polled_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    start = time.perf_counter()
    try:
        w = get_weather()
        save_weather(con, w)
        ok, error = 1, None
    except Exception as e:
        ok, error = 0, repr(e)[:300]
    latency_ms = (time.perf_counter() - start) * 1000
    con.execute("INSERT INTO poll_log VALUES (?, ?, ?, ?)",
                (polled_at, ok,  round(latency_ms, 1), error))
    con.commit()
    print(polled_at, "ok" if ok else f"FAILED: {error}", f"{latency_ms:.0f} ms")


if __name__ == "__main__":
    INTERVAL_S = 300                       # 5 minutes
    con = setup_db()
    while True:
        start = time.time()
        poll_once(con)
        elapsed = time.time() - start
        time.sleep(max(0, INTERVAL_S - elapsed))
