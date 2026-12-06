#include <Arduino.h>

// HLK-LD2450 -> ESP32 -> USB serial as CSV lines
// One line per radar frame (~10 per second):
//   esp_ms,x1,y1,v1,x2,y2,v2,x3,y3,v3
// x, y in mm (radar's own frame), v in cm/s. A target slot of 0,0,0 = no target.

#define RADAR_RX 16   // ESP32 pin that RECEIVES  -> wire to radar TX
#define RADAR_TX 17   // ESP32 pin that TRANSMITS -> wire to radar RX

const uint8_t HEADER[4] = {0xAA, 0xFF, 0x03, 0x00};
const int FRAME_LEN = 30;        // 4 header + 3 targets x 8 bytes + 2 tail (55 CC)
uint8_t frame[FRAME_LEN];
int pos = 0;                     // how many bytes of the current frame we have

// LD2450 sign convention: top bit 1 = positive, 0 = negative; other 15 bits = magnitude.
int16_t decodeSigned(uint8_t lo, uint8_t hi) {
  int16_t v = ((hi & 0x7F) << 8) | lo;
  return (hi & 0x80) ? v : -v;
}

void printFrame() {
  Serial.print(millis());
  for (int t = 0; t < 3; t++) {
    int o = 4 + t * 8;                              // start of this target's 8 bytes
    int16_t x = decodeSigned(frame[o],     frame[o + 1]);
    int16_t y = decodeSigned(frame[o + 2], frame[o + 3]);
    int16_t v = decodeSigned(frame[o + 4], frame[o + 5]);
    // bytes o+6, o+7 = distance resolution (not needed)
    Serial.printf(",%d,%d,%d", x, y, v);
  }
  Serial.println();
}

void setup() {
  Serial.begin(115200);                                     // USB to laptop
  Serial2.begin(256000, SERIAL_8N1, RADAR_RX, RADAR_TX);    // radar's fixed baud
  Serial.println("# esp_ms,x1,y1,v1,x2,y2,v2,x3,y3,v3");
}

void loop() {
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
      if (frame[28] == 0x55 && frame[29] == 0xCC) printFrame();  // only print valid frames
      pos = 0;
    }
  }
}