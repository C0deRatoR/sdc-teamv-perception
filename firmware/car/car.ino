// Team V car firmware (Arduino Uno).
//
// The laptop runs the vision model and sends one-letter commands over the HC-05 (or USB):
//   G go, S slow, X stop, L turn left, R turn right, B back up
//   C cruise control (P04 ACC): cruise when the road is clear, hold a gap behind anything ahead
//   V vehicle following (P13): hold the gap behind a lead and turn towards it when an IR sees it
// plus two extras that don't change driving: H horn (resend while held), and headlights
// A auto (LDR), O on, F off (latched).
// It should resend the current command every ~100 ms. The Uno also keeps its own safety rules,
// so the car is safe even when the laptop is wrong, slow or disconnected:
//   - no command for 500 ms            -> stop (failsafe)
//   - ultrasonic: too close or TTC low  -> brake, held until 2 s clear (P03 AEB / P07 stop)
//   - ultrasonic: getting close         -> slow + beeping (P03 warning)
//   - IR obstacle on one side           -> turn away from it (P16)
//   - LDR dark for 1 s / light for 3 s  -> headlights on / off (P10, no flicker from shadows)
// Bench test without the laptop: Arduino IDE Serial Monitor at 115200, send "G". The wheels run for
// 0.5 s and stop (failsafe). The monitor also prints sensor readings 5 times a second.
//
// WIRING
//   Power:  2x18650 (+) -> rocker switch -> L298N 12V;  (-) -> L298N GND.
//           L298N 5V (5V-EN jumper ON) -> Uno 5V.  All grounds joined.
//   L298N:  ENA->D5  IN1->D7  IN2->D8   (left motors, OUT1/OUT2, both left motors in parallel)
//           ENB->D6  IN3->D12 IN4->D13  (right motors, OUT3/OUT4, both right motors in parallel)
//           Remove the ENA/ENB jumper caps so the Uno controls speed.
//   HC-SR04: VCC->5V  GND  TRIG->A0  ECHO->A1
//   IR left: OUT->D2   IR right: OUT->D3   (VCC->5V, GND)
//   LDR module: DO->A4 (VCC->5V, GND). Set the dark threshold with the module's pot.
//   Buzzer: + -> D9, - -> GND
//   LEDs (each through a 220-330 ohm resistor to GND): headlights x2 -> A2, red -> A3, yellow -> A5
//   HC-05: VCC->5V  GND  TXD->D10.  Leave RXD unconnected: the car never sends to the HC-05, and its
//          RX takes 3.3 V, so a direct wire from D11 (5 V) could damage it.

#include <SoftwareSerial.h>

// Pins
const uint8_t ENA = 5, IN1 = 7, IN2 = 8;    // left motors
const uint8_t ENB = 6, IN3 = 12, IN4 = 13;  // right motors
const uint8_t TRIG = A0, ECHO = A1;
const uint8_t IR_LEFT = 2, IR_RIGHT = 3;
const uint8_t BUZZER = 9;
const uint8_t HEADLIGHTS = A2, LED_RED = A3, LDR_DO = A4, LED_YELLOW = A5;
const uint8_t BT_RX = 10, BT_TX = 11;

// Tuning
const int CRUISE_PWM = 180;
const int SLOW_PWM = 120;   // spec says 40 % speed, but TT motors stall below ~100 PWM
const int TURN_PWM = 200;   // skid-steer pivots need more torque than driving straight
const bool FLIP_LEFT = false, FLIP_RIGHT = false;  // set true if that side drives backwards on "G"
const unsigned long LINK_TIMEOUT_MS = 500;
const float BRAKE_CM = 15, WARN_CM = 40;            // car-scale versions of the 1 m / 2 m spec zones
const float BRAKE_TTC_S = 0.8, WARN_TTC_S = 2.0;    // (spec P03)
const unsigned long BRAKE_HOLD_MS = 2000;           // (spec P07) path must stay clear this long
const unsigned long PING_INTERVAL_MS = 60;          // HC-SR04 needs ~60 ms between pings
const unsigned long HORN_HOLD_MS = 250;             // horn stops this long after the last H
const float NO_ECHO_CM = 999;
// P04 / P13 gap keeping (spec: 50 cm behind a lead; halved for this car, and kept above BRAKE_CM).
// No wheel encoders, so this is a PD controller on the ultrasonic gap that sets PWM directly.
// Tune GAP_KP / GAP_KD on the floor: raise KP if it lags behind the lead, raise KD if it overshoots.
const float GAP_CM = 30;
const float GAP_KP = 4;          // PWM per cm of extra gap
const float GAP_KD = 1;          // PWM per cm/s of closing speed
const float FOLLOW_LOST_CM = 100; // V mode: nothing this close ahead means the lead is lost -> wait
const unsigned long DARK_ON_MS = 1000, LIGHT_OFF_MS = 3000;  // P10 headlight delays
const uint8_t IR_BLOCKED = LOW;  // most IR obstacle modules pull OUT low when they see something
const uint8_t LDR_DARK = HIGH;   // flip if the headlights come on in the light

SoftwareSerial bt(BT_RX, BT_TX);
char command = 'X';
unsigned long lastCommandMs = 0;
float distanceCm = NO_ECHO_CM;
float closingCmPerS = 0;
unsigned long lastPingMs = 0;
unsigned long lastDangerMs = 0;
bool braking = false;
unsigned long lastHornMs = 0;
bool hornHeard = false;
char lightMode = 'A';  // A auto (LDR), O on, F off

void setMotor(uint8_t en, uint8_t a, uint8_t b, int speed) {
  digitalWrite(a, speed > 0);
  digitalWrite(b, speed < 0);
  analogWrite(en, abs(speed));
}

void drive(int left, int right) {  // -255..255 per side
  setMotor(ENA, IN1, IN2, FLIP_LEFT ? -left : left);
  setMotor(ENB, IN3, IN4, FLIP_RIGHT ? -right : right);
}

void readCommands(unsigned long now) {
  while (bt.available() || Serial.available()) {
    char c = toupper(bt.available() ? bt.read() : Serial.read());
    if (c && strchr("GSXLRBCV", c)) {
      command = c;
      lastCommandMs = now;
    } else if (c == 'H') {
      lastHornMs = now;
      hornHeard = true;
    } else if (c && strchr("AOF", c)) {
      lightMode = c;
    }
  }
}

float readDistanceCm() {
  digitalWrite(TRIG, LOW);
  delayMicroseconds(2);
  digitalWrite(TRIG, HIGH);
  delayMicroseconds(10);
  digitalWrite(TRIG, LOW);
  // pulseInLong, not pulseIn: SoftwareSerial interrupts would make pulseIn read short.
  unsigned long us = pulseInLong(ECHO, HIGH, 25000UL);  // 25 ms ~ 4 m
  return us == 0 ? NO_ECHO_CM : us / 58.0;
}

void updateRange(unsigned long now) {
  if (now - lastPingMs < PING_INTERVAL_MS) return;
  float dt = (now - lastPingMs) / 1000.0;
  // Median of the last 3 pings: one bad echo can't fake a close object or a high closing speed.
  static float raw1 = NO_ECHO_CM, raw2 = NO_ECHO_CM;
  float raw = readDistanceCm();
  float d = max(min(raw, raw1), min(max(raw, raw1), raw2));
  raw2 = raw1;
  raw1 = raw;
  if (d < NO_ECHO_CM && distanceCm < NO_ECHO_CM) {
    float v = (distanceCm - d) / dt;
    closingCmPerS = 0.7 * closingCmPerS + 0.3 * v;  // smooth the noisy derivative
  } else {
    closingCmPerS = 0;
  }
  distanceCm = d;
  lastPingMs = now;
}

float ttcS() {
  return closingCmPerS > 5 ? distanceCm / closingCmPerS : 999;  // not closing in -> no collision
}

// Forward PWM that holds GAP_CM behind whatever is ahead. A clear road (no echo) gives a huge gap
// error, which clamps to CRUISE_PWM: that is ACC's speed mode. Below SLOW_PWM the TT motors stall,
// so anything less is 0.
int gapPwm() {
  float error = distanceCm - GAP_CM;
  float pwm = SLOW_PWM + GAP_KP * error - GAP_KD * closingCmPerS;
  if (error <= 0 || pwm < SLOW_PWM) return 0;
  return min(pwm, (float)CRUISE_PWM);
}

// Auto headlights only change after the LDR has read the other way for a while, so a passing
// shadow or a flash of light doesn't flicker them.
bool autoHeadlights(unsigned long now) {
  static bool on = false;
  static unsigned long agreedMs = 0;
  bool dark = digitalRead(LDR_DO) == LDR_DARK;
  if (dark == on) {
    agreedMs = now;
  } else if (now - agreedMs > (dark ? DARK_ON_MS : LIGHT_OFF_MS)) {
    on = dark;
  }
  return on;
}

void setBuzzer(bool on) {
  static bool wasOn = false;
  if (on == wasOn) return;  // re-calling tone() every loop makes it click
  if (on) tone(BUZZER, 2000); else noTone(BUZZER);
  wasOn = on;
}

void printStatus(unsigned long now) {
  static unsigned long lastPrintMs = 0;
  if (now - lastPrintMs < 200) return;
  lastPrintMs = now;
  Serial.print("cmd="); Serial.print(command);
  Serial.print(" d="); Serial.print(distanceCm, 0);
  Serial.print("cm ttc="); Serial.print(ttcS(), 1);
  Serial.print(" irL="); Serial.print(digitalRead(IR_LEFT) == IR_BLOCKED);
  Serial.print(" irR="); Serial.print(digitalRead(IR_RIGHT) == IR_BLOCKED);
  Serial.print(" dark="); Serial.print(digitalRead(LDR_DO) == LDR_DARK);
  Serial.print(" brake="); Serial.println(braking);
}

void setup() {
  const uint8_t outputs[] = {ENA, IN1, IN2, ENB, IN3, IN4, TRIG, BUZZER, HEADLIGHTS, LED_RED, LED_YELLOW};
  for (uint8_t pin : outputs) pinMode(pin, OUTPUT);
  pinMode(ECHO, INPUT);
  // Pull-ups make an unplugged IR sensor read clear, not blocked, so the car can be tested before
  // the sensors are wired. The modules drive OUT low on detection, which still wins.
  pinMode(IR_LEFT, INPUT_PULLUP);
  pinMode(IR_RIGHT, INPUT_PULLUP);
  pinMode(LDR_DO, INPUT);
  drive(0, 0);
  Serial.begin(115200);
  bt.begin(9600);  // HC-05 factory baud rate
}

void loop() {
  unsigned long now = millis();
  readCommands(now);
  updateRange(now);

  float ttc = ttcS();
  bool gapMode = command == 'C' || command == 'V';
  bool danger = distanceCm < BRAKE_CM || ttc < BRAKE_TTC_S;
  // In C/V the gap controller does the slowing down, so the warning zone would only add beeping.
  bool warn = !gapMode && (distanceCm < WARN_CM || ttc < WARN_TTC_S);
  if (danger) {
    braking = true;
    lastDangerMs = now;
  } else if (braking && now - lastDangerMs > BRAKE_HOLD_MS) {
    braking = false;
  }
  bool irL = digitalRead(IR_LEFT) == IR_BLOCKED;
  bool irR = digitalRead(IR_RIGHT) == IR_BLOCKED;
  bool linkLost = now - lastCommandMs > LINK_TIMEOUT_MS;
  if (linkLost) command = 'X';  // so the status line shows the failsafe stop
  bool wantsForward = !linkLost && strchr("GSLRCV", command);

  // Highest priority first. Only forward motion is blocked: the sensors all face forward.
  int left = 0, right = 0;
  if (linkLost || command == 'X') {
    // stop
  } else if (command == 'B') {
    left = right = -SLOW_PWM;
  } else if (braking || (irL && irR)) {
    // stop
  } else if (command == 'V' && (irL || irR)) {
    // The lead has moved off to one side: pivot towards it, not away like the swerve below.
    left = irL ? -TURN_PWM : TURN_PWM; right = -left;
  } else if (irL || (command == 'R' && !irR)) {
    left = TURN_PWM; right = -TURN_PWM;
  } else if (irR || command == 'L') {
    left = -TURN_PWM; right = TURN_PWM;
  } else if (command == 'V' && distanceCm > FOLLOW_LOST_CM) {
    // lead lost: wait for it to come back into view
  } else if (gapMode) {
    left = right = gapPwm();
  } else {
    left = right = (command == 'S' || warn) ? SLOW_PWM : CRUISE_PWM;
  }
  drive(left, right);

  bool slowed = left == right && left > 0 && left < CRUISE_PWM;
  digitalWrite(LED_RED, left == 0 && right == 0);
  digitalWrite(LED_YELLOW, slowed);
  bool autoOn = autoHeadlights(now);  // called every loop so its timer keeps running
  digitalWrite(HEADLIGHTS, lightMode == 'O' || (lightMode == 'A' && autoOn));
  bool horn = hornHeard && now - lastHornMs < HORN_HOLD_MS;
  bool beepPhase = (now / 125) % 2;  // 4 Hz beeping for the warning
  setBuzzer(horn || (wantsForward && (braking || (warn && beepPhase))));

  printStatus(now);
}
