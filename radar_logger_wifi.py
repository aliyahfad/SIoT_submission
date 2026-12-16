"""Log every radar frame from the ESP32 to SQLite: over Wi-Fi (UDP) or over USB.

    python radar_logger.py            Wi-Fi (default)
    python radar_logger.py serial     USB cable, as before

Wi-Fi packets are "esp_ms,x1,y1,v1,x2,y2,v2,x3,y3,v3|tag". The tag is an HMAC made with the
key shared between secrets.h on the ESP32 and RADAR_HMAC_KEY in .env: packets with a wrong
tag (not from your ESP32, or changed on the way) or an old timestamp (replayed) are dropped.
Each minute, a row in link_log records how many packets arrived and how many were dropped.
"""
import hashlib
import hmac
import os
import socket
import sqlite3
import sys
import time

MODE = sys.argv[1] if len(sys.argv) > 1 else "wifi"
PORT = "COM9"                                             # USB mode only
UDP_PORT = 5005
DB_PATH = r"C:\SIoT\SIoT_submission\siot_radar.db"
ENV_FILE = r"C:\SIoT\SIoT_submission\.env"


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


db = sqlite3.connect(DB_PATH, timeout=30)   # wait (not crash) if another program is reading
db.execute("""
    CREATE TABLE IF NOT EXISTS radar (
        pc_time REAL,        -- laptop clock (unix seconds): use this to line up with camera/diary/weather
        esp_ms  INTEGER,     -- ESP32 clock: use this for frame timing / dropped frames
        x1 INTEGER, y1 INTEGER, v1 INTEGER,
        x2 INTEGER, y2 INTEGER, v2 INTEGER,
        x3 INTEGER, y3 INTEGER, v3 INTEGER
    )
""")
db.execute("""
    CREATE TABLE IF NOT EXISTS link_log (
        minute REAL, mode TEXT,
        received INTEGER, bad_tag INTEGER, replayed INTEGER, malformed INTEGER
    )
""")


def parse(line):
    """'esp_ms,x1,...,v3' -> (esp_ms, targets) or None."""
    parts = line.split(",")
    if len(parts) != 10:
        return None
    try:
        vals = [int(p) for p in parts]
    except ValueError:
        return None
    esp_ms, targets = vals[0], vals[1:]
    for i in range(0, 9, 3):                  # empty slots (0,0,0) -> NULL
        if targets[i] == 0 and targets[i + 1] == 0:
            targets[i:i + 3] = [None, None, None]
    return esp_ms, targets


def lines_serial():
    import serial
    ser = serial.Serial(PORT, 115200, timeout=1)
    try:
        while True:
            line = ser.readline().decode(errors="ignore").strip()
            yield (line if line and not line.startswith("#") else None), "ok"
    finally:
        ser.close()


def lines_wifi():
    key = read_env(ENV_FILE).get("RADAR_HMAC_KEY", "").encode()
    if not key:
        sys.exit("!! RADAR_HMAC_KEY missing from .env")
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", UDP_PORT))
    sock.settimeout(1.0)
    print(f"Listening for the ESP32 on UDP port {UDP_PORT}")
    last_ms = None
    while True:
        try:
            data, _ = sock.recvfrom(512)
        except socket.timeout:
            yield None, "ok"
            continue
        text = data.decode(errors="ignore").strip()
        line, _, tag = text.rpartition("|")
        good = hmac.new(key, line.encode(), hashlib.sha256).hexdigest()[:16]
        if not line or not hmac.compare_digest(tag, good):
            yield None, "bad_tag"
            continue
        esp_ms = int(line.split(",", 1)[0])
        if last_ms is not None and esp_ms <= last_ms and esp_ms > last_ms - 60000:
            yield None, "replayed"                # same or older frame again (ESP32 reboot resets the clock)
            continue
        last_ms = esp_ms
        yield line, "ok"


rows = 0
stats = {"received": 0, "bad_tag": 0, "replayed": 0, "malformed": 0}
minute = int(time.time() // 60)
source = lines_wifi() if MODE == "wifi" else lines_serial()
try:
    for line, status in source:
        now_min = int(time.time() // 60)
        if now_min != minute:                     # one link_log row per minute
            try:
                db.execute("INSERT INTO link_log VALUES (?,?,?,?,?,?)",
                           (minute * 60, MODE, stats["received"], stats["bad_tag"], stats["replayed"], stats["malformed"]))
                db.commit()
            except sqlite3.Error as e:
                print(f"{time.strftime('%H:%M:%S')}  !! database error (link_log): {e}")
            if stats["bad_tag"] or stats["replayed"]:
                print(f"!! last minute: {stats['bad_tag']} bad tags, {stats['replayed']} replayed packets dropped")
            stats = dict.fromkeys(stats, 0)
            minute = now_min
        if status != "ok":
            stats[status] += 1
            continue
        if line is None:
            continue
        p = parse(line)
        if p is None:
            stats["malformed"] += 1
            continue
        stats["received"] += 1
        try:
            db.execute("INSERT INTO radar VALUES (?,?,?,?,?,?,?,?,?,?,?)", [time.time(), p[0], *p[1]])
            rows += 1
            if rows % 10 == 0:                    # commit about once a second (the live view reads these)
                db.commit()
            if rows % 3000 == 0:                  # a status line every ~5 min
                print(f"{time.strftime('%H:%M:%S')}  {rows} frames logged ({MODE}) | latest: {line}")
        except sqlite3.Error as e:                # log and carry on rather than stop
            print(f"{time.strftime('%H:%M:%S')}  !! database error, retrying: {e}")
            time.sleep(1)
except KeyboardInterrupt:
    pass
finally:
    db.commit()
    db.close()
    print(f"Stopped. {rows} frames saved to {DB_PATH}")