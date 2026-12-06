"""Read CSV lines from the ESP32 over USB and log every radar frame to SQLite.

"""
import sqlite3
import time

import serial

PORT = "COM9"                                  
DB_PATH = r"C:\SIoT\SIoT_submission\siot_radar.db"        


ser = serial.Serial(PORT, 115200, timeout=1)
db = sqlite3.connect(DB_PATH)
db.execute("""
    CREATE TABLE IF NOT EXISTS radar (
        pc_time REAL,        -- laptop clock (unix seconds): use this to line up with camera/diary/weather
        esp_ms  INTEGER,     -- ESP32 clock: use this for frame timing / dropped frames
        x1 INTEGER, y1 INTEGER, v1 INTEGER,
        x2 INTEGER, y2 INTEGER, v2 INTEGER,
        x3 INTEGER, y3 INTEGER, v3 INTEGER
    )
""")

rows = 0
try:
    while True:
        line = ser.readline().decode(errors="ignore").strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split(",")
        if len(parts) != 10:
            continue                       # half a line (e.g. right after connecting)

        try:
            vals = [int(p) for p in parts]
        except ValueError:
            continue                       # garbled line (e.g. boot noise) – skip it
        esp_ms, targets = vals[0], vals[1:]

        # turn empty slots (0,0,0) into NULLs
        for i in range(0, 9, 3):
            if targets[i] == 0 and targets[i + 1] == 0:
                targets[i:i + 3] = [None, None, None]

        db.execute("INSERT INTO radar VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                   [time.time(), esp_ms, *targets])
        rows += 1
        if rows % 50 == 0:                 # commit every ~5 s rather than every frame
            db.commit()
            print(f"{rows} frames logged | latest: {line}")
except KeyboardInterrupt:
    pass
finally:
    db.commit()
    db.close()
    ser.close()
    print(f"Stopped. {rows} frames saved to {DB_PATH}")