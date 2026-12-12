// 측정 전용 아두이노 코드 (Mega 2560). measure.py / hardware.py 와 짝을 이룬다.
// 노트북 → 아두이노 : "C,왼쪽PWM,오른쪽PWM,조향PWM\n"  (각 -255~255, 그대로 출력. ramp·PID 없음)
//                    "x\n" = 모두 정지
// 아두이노 → 노트북 : 1초에 100번
//   "S,ms,앞바퀴속도mm/s,뒷바퀴속도mm/s,앞누적개수,뒤누적개수,조향ADC\n"
// [안전] 0.2초 동안 명령이 안 오면 모든 모터를 스스로 끈다. 켜질 때 모든 모터 0.
#include <Arduino.h>
#include <avr/interrupt.h>
#include <util/atomic.h>
#include <stdlib.h>

// ---- 바꿀 수 있는 값 ----------------------------------------------------
const float WHEEL_CIRC_M = 0.597;       // 바퀴 둘레(m). 지름 19cm 가정, 실측 후 바꿀 것
const int   PULSES_PER_REV = 100;       // 바퀴 한 바퀴에 A선이 올라가는 횟수.
                                        // 손으로 한 바퀴 돌렸을 때 누적 개수가 400 늘면 100, 100 늘면 25로 바꾼다.
const byte  STEER_ADC_PIN = A0;         // ★ 조향 가변저항이 연결된 아날로그 핀 (확인 필요)

// 모터 드라이버 핀 (기존 drive_encoder.ino 와 동일)
const byte SI1 = 40, SI2 = 41, STEER_PWM_PIN = 2;
const byte RI1 = 42, RI2 = 43, RP = 3;
const byte LI1 = 44, LI2 = 45, LP = 4;
const bool REVERSE_RIGHT = true;
const bool REVERSE_LEFT  = true;
const bool REVERSE_STEER = true;       // 조향 -값이 오른쪽으로 가면 true 로

// 엔코더 핀 (Mega: D18=PD3(A), D19=PD2(B) / D16=PH1(A), D17=PH0(B))
const byte FRONT_A = 18, FRONT_B = 19;
const byte REAR_A  = 16, REAR_B  = 17;
const int8_t FRONT_FORWARD_STEP = 1, REAR_FORWARD_STEP = 1;  // 앞으로 굴릴 때 개수가 늘도록

const unsigned long SAMPLE_MS = 10;          // 100 Hz 출력
const unsigned long CMD_TIMEOUT_MS = 200;    // 명령 끊김 판정
const unsigned long ENC_ZERO_US = 200000UL;  // 0.2초 동안 신호 없으면 속도 0
const unsigned long ENCODER_SAMPLE_HZ = 20000;
// -------------------------------------------------------------------------

// 16·17번 핀은 외부 인터럽트가 없어서(Mega의 외부 인터럽트 핀 2·3은 PWM으로 사용 중)
// 기존처럼 타이머5로 20kHz마다 네 선을 읽는다. 개수는 4체배(A·B 모든 변화)로 세고,
// 속도는 "A선이 올라간 순간 사이의 시간"으로 구한다(신호 간격이 고르게 나오도록).

struct Wheel {
  volatile long count;          // 4체배 누적 개수
  volatile unsigned long lastEdgeUs;   // 마지막 A 상승 시각
  volatile unsigned long intervalUs;   // 직전 A 상승 간격(0 = 방향이 바뀌어 아직 모름)
  volatile int8_t dir;          // 마지막 A 상승 때 방향(+1 앞, -1 뒤)
  volatile bool hasEdge;        // A 상승을 한 번이라도 봤는지
};
Wheel frontW = {0, 0, 0, 0, false};
Wheel rearW  = {0, 0, 0, 0, false};

volatile byte prevState = 0;

const int8_t quadratureStep[16] = {
   0,  1, -1,  0,
  -1,  0,  0,  1,
   1,  0,  0, -1,
   0, -1,  1,  0
};

inline byte readEncoderState() {
  return (PIND & 0x0C) | (PINH & 0x03);   // bit3 앞A, bit2 앞B, bit1 뒤A, bit0 뒤B
}

inline void onARising(Wheel &w, int8_t d, unsigned long now) {
  if (d == 0) return;
  if (w.hasEdge && d == w.dir) {
    w.intervalUs = now - w.lastEdgeUs;
  } else {
    w.intervalUs = 0;           // 첫 신호이거나 방향이 바뀜 → 다음 신호까지 속도 0
  }
  w.dir = d;
  w.lastEdgeUs = now;
  w.hasEdge = true;
}

ISR(TIMER5_COMPA_vect) {
  const byte cur = readEncoderState();
  const byte prev = prevState;
  if (cur == prev) return;

  const byte fT = (prev & 0x0C) | ((cur >> 2) & 0x03);
  const byte rT = ((prev & 0x03) << 2) | (cur & 0x03);
  const int8_t fStep = quadratureStep[fT] * FRONT_FORWARD_STEP;
  const int8_t rStep = quadratureStep[rT] * REAR_FORWARD_STEP;
  frontW.count += fStep;
  rearW.count  += rStep;

  const bool fRise = !(prev & 0x08) && (cur & 0x08);
  const bool rRise = !(prev & 0x02) && (cur & 0x02);
  if (fRise || rRise) {
    const unsigned long now = micros();
    if (fRise) onARising(frontW, fStep, now);
    if (rRise) onARising(rearW, rStep, now);
  }
  prevState = cur;
}

// 바퀴 속도(mm/s, 부호 있음)
long wheelSpeedMm(Wheel &w, long &countOut) {
  unsigned long lastUs, interval;
  int8_t d;
  bool has;
  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    countOut = w.count;
    lastUs = w.lastEdgeUs;
    interval = w.intervalUs;
    d = w.dir;
    has = w.hasEdge;
  }
  if (!has || interval == 0) return 0;
  const unsigned long elapsed = micros() - lastUs;
  if (elapsed > ENC_ZERO_US) return 0;
  const unsigned long dt = elapsed > interval ? elapsed : interval;  // 신호가 늦어지면 속도를 낮춤
  const float mmPerPulse = WHEEL_CIRC_M * 1000.0 / PULSES_PER_REV;
  return (long)(d * mmPerPulse * 1e6 / dt);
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
  for (byte pin : motorPins) {
    pinMode(pin, OUTPUT);
    digitalWrite(pin, LOW);
  }
  pinMode(LED_BUILTIN, OUTPUT);
  digitalWrite(LED_BUILTIN, LOW);

  const byte encoderPins[] = {FRONT_A, FRONT_B, REAR_A, REAR_B};
  for (byte pin : encoderPins) pinMode(pin, INPUT_PULLUP);

  ATOMIC_BLOCK(ATOMIC_RESTORESTATE) {
    prevState = readEncoderState();
    TCCR5A = 0;
    TCCR5B = 0;
    TCNT5 = 0;
    OCR5A = F_CPU / ENCODER_SAMPLE_HZ - 1;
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

  static unsigned long lastSample = 0;
  if (nowMs - lastSample >= SAMPLE_MS) {
    lastSample += SAMPLE_MS;
    if (nowMs - lastSample >= SAMPLE_MS) lastSample = nowMs;   // 많이 밀렸으면 맞춤
    long fc, rc;
    const long fv = wheelSpeedMm(frontW, fc);
    const long rv = wheelSpeedMm(rearW, rc);
    const int adc = analogRead(STEER_ADC_PIN);
    Serial.print(F("S,"));
    Serial.print(nowMs);   Serial.print(',');
    Serial.print(fv);      Serial.print(',');
    Serial.print(rv);      Serial.print(',');
    Serial.print(fc);      Serial.print(',');
    Serial.print(rc);      Serial.print(',');
    Serial.println(adc);
  }
}
