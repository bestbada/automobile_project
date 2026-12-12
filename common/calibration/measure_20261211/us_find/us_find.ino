// 초음파(HC-SR04 계열) 핀 자동 찾기. 모터 명령 기능 없음(모터 핀은 항상 LOW).
// 안전: TRIG 후보 핀은 LOW로만 세게 당기고 HIGH는 약한 내부 풀업으로만 올린다.
//       → 그 핀이 사실 ECHO(센서 출력)여도 서로 강하게 부딪히지 않는다.
// 노트북 → 아두이노: f = 다시 찾기(기본), F = 강한 HIGH로 찾기(약한 방식으로 못 찾았을 때만)
// 아두이노 → 노트북: "IDLE,핀,0/1"  "HIT,TRIG,ECHO,횟수,us"  "DONE,개수"  이후 계속 "U,ms,us1,us2,..."(찾은 순서)
const byte MOTOR[] = {2, 3, 4, 40, 41, 42, 43, 44, 45};
byte cand[60], nc = 0;                 // 조사할 핀(통신·모터·엔코더·조향 센서 핀은 제외)
byte trg[8], ech[8], np = 0;
bool strongHigh = false;

bool skip(byte p) {
  for (byte m : MOTOR) if (p == m) return true;
  return p < 5 || (p >= 16 && p <= 19) || p == A0;
}

void pulse(byte t) {
  pinMode(t, OUTPUT); digitalWrite(t, LOW); delayMicroseconds(10);
  if (strongHigh) digitalWrite(t, HIGH); else pinMode(t, INPUT_PULLUP);   // 풀업으로 천천히 올린다
  delayMicroseconds(strongHigh ? 12 : 60);
  pinMode(t, OUTPUT); digitalWrite(t, LOW);
}

// ECHO가 올라갔다 내려올 때까지의 시간(us). 0 = 응답 없음
unsigned long echoUs(byte e, unsigned long limit) {
  unsigned long t0 = micros();
  while (!digitalRead(e)) if (micros() - t0 > 3000) return 0;            // 응답은 1ms 안에 시작한다
  unsigned long t1 = micros();
  while (digitalRead(e)) if (micros() - t1 > limit) return 0;
  return micros() - t1;
}

void idleAll() { for (byte i = 0; i < nc; i++) { digitalWrite(cand[i], LOW); pinMode(cand[i], INPUT_PULLUP); } }

// 한 TRIG 핀을 쏘고 모든 핀을 살펴 '낮음→높음→낮음' 이 된 핀을 찾는다
void scan() {
  np = 0;
  idleAll(); delay(50);
  static bool low[60];
  for (byte i = 0; i < nc; i++) {
    low[i] = true;
    for (byte k = 0; k < 20; k++) { if (digitalRead(cand[i])) low[i] = false; delayMicroseconds(200); }
    if (low[i]) { Serial.print(F("IDLE,")); Serial.print(cand[i]); Serial.println(F(",0")); }
  }
  for (byte i = 0; i < nc && np < 8; i++) {
    // 이미 ECHO로 확인된 핀은 쏘지 않는다
    bool used = false;
    for (byte k = 0; k < np; k++) if (ech[k] == cand[i]) used = true;
    if (used) continue;
    byte hits[60] = {0}; unsigned long sum[60] = {0};
    for (byte rep = 0; rep < 6; rep++) {
      unsigned long up[60] = {0}; bool done[60] = {false};
      pulse(cand[i]);
      unsigned long t0 = micros();
      while (micros() - t0 < 45000UL) {
        for (byte j = 0; j < nc; j++) {
          if (j == i || !low[j] || done[j]) continue;
          bool v = digitalRead(cand[j]);
          unsigned long t = micros();
          if (v && !up[j]) { if (t - t0 < 4000) up[j] = t; }
          else if (!v && up[j]) { if (t - up[j] > 80) { hits[j]++; sum[j] += t - up[j]; } done[j] = true; }
        }
      }
      pinMode(cand[i], INPUT_PULLUP);
      delay(15);
    }
    byte best = 255;
    for (byte j = 0; j < nc; j++) if (hits[j] >= 4 && (best == 255 || hits[j] > hits[best])) best = j;
    if (best != 255) {
      trg[np] = cand[i]; ech[np] = cand[best]; np++;
      Serial.print(F("HIT,")); Serial.print(cand[i]); Serial.print(','); Serial.print(cand[best]); Serial.print(',');
      Serial.print(hits[best]); Serial.print(','); Serial.println(sum[best] / hits[best]);
    }
  }
  Serial.print(F("DONE,")); Serial.println(np);
}

void setup() {
  for (byte m : MOTOR) { pinMode(m, OUTPUT); digitalWrite(m, LOW); }
  for (byte p = 5; p <= 69; p++) if (!skip(p) && nc < 60) cand[nc++] = p;
  Serial.begin(115200);
  Serial.println(F("READY"));
  scan();
}

void loop() {
  if (Serial.available()) {
    char c = Serial.read();
    if (c == 'f' || c == 'F') { strongHigh = (c == 'F'); scan(); }
  }
  if (!np) { delay(50); return; }
  static unsigned long d[8];
  for (byte k = 0; k < np; k++) {                 // 서로의 소리를 듣지 않게 하나씩 쏜다
    pulse(trg[k]); d[k] = echoUs(ech[k], 30000UL);
    delay(12);
  }
  Serial.print(F("U,")); Serial.print(millis());
  for (byte k = 0; k < np; k++) { Serial.print(','); Serial.print(d[k]); }
  Serial.println();
}
