// 미션1 주행용 아두이노 코드 (Mega 2560). mission1/real_car.py 와 짝을 이룬다. 2026-12-28
// = 12/11 measure_drive.ino 의 모터·조향 부분 그대로 + us_read.ino 의 초음파 6개. 엔코더는 뺐다(실차에서 떼어 냄)
// 노트북 → 아두이노 : "C,왼쪽PWM,오른쪽PWM,조향PWM\n" (각 -255~255),  "x\n" = 모두 정지
// 아두이노 → 노트북 : "S,ms,0,0,0,0,조향ADC\n" 1초에 100번(measure_drive.ino 와 같은 칸 수)
//                    "U,ms,us0,...,us5\n" 초음파 한 바퀴마다. ECHO 시간(us), -1 = 소리가 안 돌아옴, -2 = 센서 응답 없음
// [안전] 0.2초 동안 명령이 안 오면 모든 모터를 스스로 끈다. 켜질 때 모든 모터 0.
#include <Arduino.h>
#include <avr/interrupt.h>
#include <util/atomic.h>
#include <stdlib.h>

const byte STEER_ADC_PIN = A0;          // 조향 가변저항
const byte SI1 = 40, SI2 = 41, STEER_PWM_PIN = 2;
const byte RI1 = 42, RI2 = 43, RP = 3;
const byte LI1 = 44, LI2 = 45, LP = 4;
const bool REVERSE_RIGHT = true;
const bool REVERSE_LEFT  = true;
const bool REVERSE_STEER = true;        // 조향 음수 = 왼쪽

const unsigned long SAMPLE_MS = 10;
const unsigned long CMD_TIMEOUT_MS = 200;

// ---- 초음파 ---------------------------------------------------------------
// ECHO를 기다리며 멈춰 있으면(us_read.ino 방식, 최대 30ms) 모터 명령이 밀린다 → 타이머5가 50us마다 ECHO 핀을 대신 본다(거리 0.9cm 단위)
const byte TRIG[6]  = {22, 24, 26, 28, 30, 32};   // 좌, 앞, 우, 뒤우, 뒤가운데, 뒤좌
const byte ECHO_[6] = {23, 25, 27, 29, 31, 33};
const unsigned long TICK_HZ = 20000;
const long TICK_US = 1000000L / TICK_HZ;
const unsigned long LIMIT_US = 25000;             // 약 4.3m. 그물은 4m 넘는 값을 안 쓴다
const unsigned long GAP_MS = 8;                   // 앞 센서의 소리를 듣지 않게 쉬는 시간

enum { US_OFF, US_WAIT, US_HIGH, US_DONE };
volatile byte usState = US_OFF;
volatile unsigned int usTicks = 0;
volatile uint8_t *usPort = 0;
volatile uint8_t usMask = 0;

ISR(TIMER5_COMPA_vect) {
  if (usState == US_WAIT) {
    if (*usPort & usMask) { usState = US_HIGH; usTicks = 0; }
  } else if (usState == US_HIGH) {
    usTicks++;
    if (!(*usPort & usMask)) usState = US_DONE;
  }
}

void usStep() {                                   // loop마다 불리고 기다리지 않는다
  static byte k = 0;
  static bool waiting = false;
  static unsigned long t0 = 0, endMs = 0;
  static long d[6];
  if (!waiting) {
    if (millis() - endMs < GAP_MS) return;
    if (!digitalRead(ECHO_[k])) {
      usPort = portInputRegister(digitalPinToPort(ECHO_[k]));
      usMask = digitalPinToBitMask(ECHO_[k]);
      digitalWrite(TRIG[k], HIGH); delayMicroseconds(12); digitalWrite(TRIG[k], LOW);
      t0 = micros();
      usState = US_WAIT;
      waiting = true;
      return;
    }
    d[k] = -1;                                    // 앞 신호가 아직 안 끝남(멀 때 200ms까지 HIGH인 센서가 있다)
  } else {
    byte st; unsigned int n;
    ATOMIC_BLOCK(ATOMIC_RESTORESTATE) { st = usState; n = usTicks; }
    const unsigned long dt = micros() - t0;
    if (st == US_DONE) d[k] = (long)n * TICK_US;
    else if (st == US_WAIT && dt > 4000) d[k] = -2;
    else if (st == US_HIGH && dt > LIMIT_US) d[k] = -1;
    else return;
    usState = US_OFF;
    waiting = false;
  }
  endMs = millis();
  if (++k < 6) return;
  k = 0;
  Serial.print(F("U,")); Serial.print(endMs);
  for (byte i = 0; i < 6; i++) { Serial.print(','); Serial.print(d[i]); }
  Serial.println();
}

// ---- 모터 ---------------------------------------------------------------
int8_t curSign[3] = {0, 0, 0};   // 0 왼쪽, 1 오른쪽, 2 조향

void setMotor(byte idx, byte i1, byte i2, byte pwmPin, int value, bool reverse) {
  if (reverse) value = -value;
  value = constrain(value, -255, 255);
  const int8_t s = (value > 0) - (value < 0);
  if (s != curSign[idx]) {          // 방향이 바뀔 때만 잠깐 끊고 방향 핀을 바꾼다
    analogWrite(pwmPin, 0);
    digitalWrite(i1, LOW);
    digitalWrite(i2, LOW);
    if (s != 0) {
      delayMicroseconds(100);
      digitalWrite(i1, s > 0 ? HIGH : LOW);
      digitalWrite(i2, s < 0 ? HIGH : LOW);
    }
    curSign[idx] = s;
  }
  analogWrite(pwmPin, abs(value));
}

void applyCommand(int left, int right, int steer) {
  setMotor(0, LI1, LI2, LP, left, REVERSE_LEFT);
  setMotor(1, RI1, RI2, RP, right, REVERSE_RIGHT);
  setMotor(2, SI1, SI2, STEER_PWM_PIN, steer, REVERSE_STEER);
}

// ---- 명령 받기 ------------------------------------------------------------
char lineBuf[40];
byte lineLen = 0;
unsigned long lastCmdMs = 0;
bool stoppedByTimeout = true;

void handleLine(char *s) {
  if (s[0] == 'x' && s[1] == '\0') {
    applyCommand(0, 0, 0);
    lastCmdMs = millis();
    stoppedByTimeout = false;
    return;
  }
  if (s[0] != 'C' || s[1] != ',') return;
  char *p = s + 2, *end;
  long v[3];
  for (byte i = 0; i < 3; i++) {
    v[i] = strtol(p, &end, 10);
    if (end == p) return;                 // 숫자가 아님 → 무시
    if (i < 2) { if (*end != ',') return; p = end + 1; }
    else if (*end != '\0') return;
  }
  applyCommand((int)constrain(v[0], -255, 255), (int)constrain(v[1], -255, 255), (int)constrain(v[2], -255, 255));
  lastCmdMs = millis();
  stoppedByTimeout = false;
}

void readSerial() {
  while (Serial.available()) {
    const char c = Serial.read();
    if (c == '\n' || c == '\r') {
      if (lineLen > 0) {
        lineBuf[lineLen] = '\0';
        handleLine(lineBuf);
      }
      lineLen = 0;
    } else if (lineLen < sizeof(lineBuf) - 1) {
      lineBuf[lineLen++] = c;
    } else {
      lineLen = 0;                        // 너무 긴 줄은 버림
    }
  }
}

// ---- 시작 -----------------------------------------------------------------
void setup() {
  const byte motorPins[] = {SI1, SI2, STEER_PWM_PIN, RI1, RI2, RP, LI1, LI2, LP};
  for (byte pin : motorPins) { pinMode(pin, OUTPUT); digitalWrite(pin, LOW); }
  for (byte i = 0; i < 6; i++) { pinMode(TRIG[i], OUTPUT); digitalWrite(TRIG[i], LOW); pinMode(ECHO_[i], INPUT); }
  pinMode(LED_BUILTIN, OUTPUT);
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    TCCR5A = 0; TCCR5B = 0; TCNT5 = 0;
    OCR5A = F_CPU / TICK_HZ - 1;
    TIFR5 = _BV(OCF5A);
    TIMSK5 = _BV(OCIE5A);
    TCCR5B = _BV(WGM52) | _BV(CS50);
  }
  Serial.begin(115200);
  Serial.println(F("READY"));
}

void loop() {
  readSerial();
  const unsigned long nowMs = millis();
  if (!stoppedByTimeout && nowMs - lastCmdMs > CMD_TIMEOUT_MS) {
    applyCommand(0, 0, 0);                // [안전] 명령 끊김 → 모두 정지
    stoppedByTimeout = true;
  }
  digitalWrite(LED_BUILTIN, stoppedByTimeout ? LOW : HIGH);
  usStep();

  static unsigned long lastSample = 0;
  if (nowMs - lastSample >= SAMPLE_MS) {
    lastSample = nowMs;
    Serial.print(F("S,")); Serial.print(nowMs);
    Serial.print(F(",0,0,0,0,")); Serial.println(analogRead(STEER_ADC_PIN));
  }
}
