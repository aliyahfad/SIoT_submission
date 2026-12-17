// Copy this file to secrets.h (same folder) and fill in your own values.
// secrets.h is gitignored and must never be committed.
#pragma once
#define WIFI_SSID  "your-wifi-name"
#define WIFI_PASS  "your-wifi-password"
#define LAPTOP_IP  "192.168.x.x"     // the laptop running radar_logger_wifi.py
#define UDP_PORT   5005
#define HMAC_KEY   "long-random-shared-key"   // same value as RADAR_HMAC_KEY in .env