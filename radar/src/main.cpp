#include <Arduino.h>
#include <WiFi.h>
#include <WiFiUdp.h>
#include "mbedtls/md.h"
#include "secrets.h"   // WIFI_SSID, WIFI_PASS, LAPTOP_IP, UDP_PORT, HMAC_KEY - not in git

// HLK-LD2450 -> ESP32 -> Wi-Fi (UDP) to the laptop, and USB serial as before.
// One line per radar frame (~10 per second):
//   esp_ms,x1,y1,v1,x2,y2,v2,x3,y3,v3
// x, y in mm (radar's own frame), v in cm/s. A target slot of 0,0,0 = no target.
// Over Wi-Fi each line is sent as "line|tag", where tag = first 8 bytes of
// HMAC-SHA256(HMAC_KEY, line) in hex: the laptop drops anything it can't verify.

#define RADAR_RX 16   // ESP32 pin that RECEIVES  -> wire to radar TX
#define RADAR_TX 17   // ESP32 pin that TRANSMITS -> wire to radar RX

const uint8_t HEADER[4] = {0xAA, 0xFF, 0x03, 0x00};
const int FRAME_LEN = 30;        // 4 header + 3 targets x 8 bytes + 2 tail (55 CC)
uint8_t frame[FRAME_LEN];
int pos = 0;                     // how many bytes of the current frame we have

WiFiUDP udp;
unsigned long lastWifiCheck = 0;

// LD2450 sign convention: top bit 1 = positive, 0 = negative; other 15 bits = magnitude.
int16_t decodeSigned(uint8_t lo, uint8_t hi) {
  int16_t v = ((hi & 0x7F) << 8) | lo;
  return (hi & 0x80) ? v : -v;
}

// SHA-256 of two pieces of data joined together (plain hash functions exist in every ESP32 core)
void sha256(const uint8_t* a, size_t alen, const uint8_t* b, size_t blen, uint8_t* out) {
  mbedtls_md_context_t ctx;
  mbedtls_md_init(&ctx);
  mbedtls_md_setup(&ctx, mbedtls_md_info_from_type(MBEDTLS_MD_SHA256), 0);
  mbedtls_md_starts(&ctx);
  mbedtls_md_update(&ctx, a, alen);
  mbedtls_md_update(&ctx, b, blen);
  mbedtls_md_finish(&ctx, out);
  mbedtls_md_free(&ctx);
}

// HMAC-SHA256 built from SHA-256 (RFC 2104): H((K ^ opad) || H((K ^ ipad) || msg))
void hmacTag(const char* msg, size_t len, char* out) {   // out: 17 chars
  uint8_t ipad[64], opad[64], inner[32], h[32];
  size_t klen = strlen(HMAC_KEY);                         // key is 32 chars, shorter than the 64-byte block
  for (int i = 0; i < 64; i++) {
    uint8_t k = i < (int)klen ? (uint8_t)HMAC_KEY[i] : 0;
    ipad[i] = k ^ 0x36;
    opad[i] = k ^ 0x5c;
  }
  sha256(ipad, 64, (const uint8_t*)msg, len, inner);
  sha256(opad, 64, inner, 32, h);
  for (int i = 0; i < 8; i++) sprintf(out + 2 * i, "%02x", h[i]);
}

void sendFrame() {
  char line[128];
  int n = snprintf(line, sizeof(line), "%lu", millis());
  for (int t = 0; t < 3; t++) {
    int o = 4 + t * 8;                              // start of this target's 8 bytes
    int16_t x = decodeSigned(frame[o],     frame[o + 1]);
    int16_t y = decodeSigned(frame[o + 2], frame[o + 3]);
    int16_t v = decodeSigned(frame[o + 4], frame[o + 5]);
    // bytes o+6, o+7 = distance resolution (not needed)
    n += snprintf(line + n, sizeof(line) - n, ",%d,%d,%d", x, y, v);
  }
  Serial.println(line);                            // USB still works as before

  if (WiFi.status() == WL_CONNECTED) {
    char tag[17];
    hmacTag(line, n, tag);
    udp.beginPacket(LAPTOP_IP, UDP_PORT);
    udp.printf("%s|%s", line, tag);
    udp.endPacket();
  }
}

void connectWifi() {
  WiFi.mode(WIFI_STA);
  WiFi.setSleep(false);              // lower latency; the radar is on mains power anyway
  WiFi.setAutoReconnect(true);
  WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.print("# connecting to Wi-Fi");
  for (int i = 0; i < 40 && WiFi.status() != WL_CONNECTED; i++) { delay(250); Serial.print("."); }
  if (WiFi.status() == WL_CONNECTED) {
    Serial.printf("\n# Wi-Fi OK, ESP32 IP %s, sending to %s:%d\n",
                  WiFi.localIP().toString().c_str(), LAPTOP_IP, UDP_PORT);
  } else {
    Serial.println("\n# Wi-Fi not connected yet - will keep trying (USB output still works)");
  }
}

void setup() {
  Serial.begin(115200);                                     // USB (optional now)
  Serial2.begin(256000, SERIAL_8N1, RADAR_RX, RADAR_TX);    // radar's fixed baud
  connectWifi();
  Serial.println("# esp_ms,x1,y1,v1,x2,y2,v2,x3,y3,v3");
}

void loop() {
  if (millis() - lastWifiCheck > 10000) {                   // every 10 s: reconnect if dropped
    lastWifiCheck = millis();
    if (WiFi.status() != WL_CONNECTED) WiFi.reconnect();
  }

  while (Serial2.available()) {
    uint8_t b = Serial2.read();

    // Stage 1: find the 4-byte header, byte by byte
    if (pos < 4) {
      if (b == HEADER[pos])      { frame[pos++] = b; }
      else if (b == HEADER[0])   { frame[0] = b; pos = 1; }   // could be a new start
      else                       { pos = 0; }
      continue;
    }

    // Stage 2: collect the rest of the frame
    frame[pos++] = b;
    if (pos == FRAME_LEN) {
      if (frame[28] == 0x55 && frame[29] == 0xCC) sendFrame();   // only send valid frames
      pos = 0;
    }
  }
}