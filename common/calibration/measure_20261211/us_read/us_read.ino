// 초음파 6개 읽기(HC-SR04 계열). 모터 명령 기능 없음(모터 핀은 항상 LOW).
// TRIG 22,24,26,28,30,32 / ECHO 23,25,27,29,31,33  (us_find.ino 로 확인)
// 출력: "U,ms,us0,...,us5"  값 = ECHO 시간(us). -1 = 소리가 안 돌아옴(너무 멂), -2 = 센서 응답 자체가 없음
const byte MOTOR[] = {2, 3, 4, 40, 41, 42, 43, 44, 45};
const byte TRIG[6] = {22, 24, 26, 28, 30, 32};
const byte ECHO_[6] = {23, 25, 27, 29, 31, 33};
const unsigned long LIMIT_US = 30000;   // 약 5m

long ping(byte k) {
  if (digitalRead(ECHO_[k])) return -1;                       // 앞 신호가 아직 안 끝남(멀 때 200ms까지 HIGH인 센서가 있다)
  digitalWrite(TRIG[k], HIGH); delayMicroseconds(12); digitalWrite(TRIG[k], LOW);
  unsigned long t0 = micros();
  while (!digitalRead(ECHO_[k])) if (micros() - t0 > 4000) return -2;
  unsigned long t1 = micros();
  while (digitalRead(ECHO_[k])) if (micros() - t1 > LIMIT_US) return -1;
  return micros() - t1;
}

void setup() {
  for (byte m : MOTOR) { pinMode(m, OUTPUT); digitalWrite(m, LOW); }
  for (byte k = 0; k < 6; k++) { pinMode(TRIG[k], OUTPUT); digitalWrite(TRIG[k], LOW); pinMode(ECHO_[k], INPUT); }
  Serial.begin(115200);
}

void loop() {
  long d[6];
  for (byte k = 0; k < 6; k++) { d[k] = ping(k); delay(8); }  // 서로의 소리를 듣지 않게 하나씩
  Serial.print(F("U,")); Serial.print(millis());
  for (byte k = 0; k < 6; k++) { Serial.print(','); Serial.print(d[k]); }
  Serial.println();
}
