#include <ESP32Servo.h>
#include <math.h>

// ======================= PINS =======================
const int HIP_PIN  = 19;
const int KNEE_PIN = 17;

// ======================= GEOMETRY (meters) =======================
// Set these to your REAL link lengths (hip axis -> knee axis, knee axis -> foot).
const float L1 = 0.20f;
const float L2 = 0.20f;

// ======================= GAIT =======================
const float STEP_LENGTH = 0.20f;
const float STEP_HEIGHT = 0.12f;
const float Z_HOME      = -0.32f;   // must be less than L1 + L2 in magnitude
const float T_CYCLE     = 4.0f;     // seconds per full gait cycle
const int   KNEE_BEND   = 1;        // +1 = knee backward, -1 = knee forward

// ======================= CLIK =======================
const float KP      = 25.0f;
const float DAMPING = 0.005f;

// ======================= SERVO MAPPING =======================
// Flip a DIR to -1 if that joint moves the wrong way on your robot.
// Flip a ZERO_OFFSET to -90.0f if that joint's 90 deg neutral is in the opposite direction.
const float HIP_DIR          = 1.0f;
const float KNEE_DIR         = 1.0f;
const float HIP_ZERO_OFFSET  = -95.0f;
const float KNEE_ZERO_OFFSET = 90.0f;
const float HIP_TRIM         = 0.0f;   // degrees, fine mechanical offset
const float KNEE_TRIM        = 0.0f;
const float SERVO_MIN_DEG    = 10.0f;
const float SERVO_MAX_DEG    = 170.0f;
const int   SERVO_MIN_US     = 500;
const int   SERVO_MAX_US     = 2500;

Servo hipServo, kneeServo;

// ======================= STATE =======================
float q1, q2;            // planar angles (measured from +X toward +Z)
float tGait = 0.0f;
unsigned long lastUs = 0;
bool running = true;
int printCount = 0;

// Bezier control points (x, z)
float P0x, P0z, P1x, P1z, P2x, P2z, P3x, P3z;

// ======================= KINEMATICS =======================
void forwardKinematics(float a1, float a2, float &x, float &z) {
  x = L1 * cosf(a1) + L2 * cosf(a1 + a2);
  z = L1 * sinf(a1) + L2 * sinf(a1 + a2);
}

void analyticalIK(float x, float z, float &o1, float &o2) {
  float r2 = x * x + z * z;
  float maxR2 = (L1 + L2) * (L1 + L2);
  if (r2 > maxR2) r2 = maxR2 - 1e-6f;
  float c2 = (r2 - L1 * L1 - L2 * L2) / (2.0f * L1 * L2);
  c2 = constrain(c2, -1.0f, 1.0f);
  float s2 = KNEE_BEND * sqrtf(1.0f - c2 * c2);
  o2 = atan2f(s2, c2);
  o1 = atan2f(z, x) - atan2f(L2 * s2, L1 + L2 * c2);
}

// ======================= TRAJECTORY =======================
void initBezier() {
  float xs = -STEP_LENGTH / 2.0f;
  float xe =  STEP_LENGTH / 2.0f;
  float zl = Z_HOME + STEP_HEIGHT * 1.33f;
  P0x = xs; P0z = Z_HOME;
  P1x = xs; P1z = zl;
  P2x = xe; P2z = zl;
  P3x = xe; P3z = Z_HOME;
}

void getTrajectory(float t, float &px, float &pz, float &vx, float &vz) {
  t = fmodf(t, T_CYCLE);
  float Tsw = T_CYCLE / 2.0f;
  float Tst = T_CYCLE / 2.0f;

  if (t < Tsw) {                       // swing: cubic Bezier through the air
    float s = t / Tsw;
    float u = 1.0f - s;
    px = u*u*u*P0x + 3*u*u*s*P1x + 3*u*s*s*P2x + s*s*s*P3x;
    pz = u*u*u*P0z + 3*u*u*s*P1z + 3*u*s*s*P2z + s*s*s*P3z;
    float dx = 3*u*u*(P1x-P0x) + 6*u*s*(P2x-P1x) + 3*s*s*(P3x-P2x);
    float dz = 3*u*u*(P1z-P0z) + 6*u*s*(P2z-P1z) + 3*s*s*(P3z-P2z);
    vx = dx / Tsw;
    vz = dz / Tsw;
  } else {                             // stance: straight line on the ground
    float s = (t - Tsw) / Tst;
    px = (1 - s) * P3x + s * P0x;
    pz = (1 - s) * P3z + s * P0z;
    vx = (P0x - P3x) / Tst;
    vz = (P0z - P3z) / Tst;
  }
}

// ======================= CLIK STEP =======================
void clikStep(float dt, float xd, float zd, float vxd, float vzd) {
  float x, z;
  forwardKinematics(q1, q2, x, z);
  float ex = xd - x;
  float ez = zd - z;

  // Jacobian
  float s1 = sinf(q1), c1 = cosf(q1);
  float s12 = sinf(q1 + q2), c12 = cosf(q1 + q2);
  float a = -L1 * s1 - L2 * s12;
  float b = -L2 * s12;
  float c =  L1 * c1 + L2 * c12;
  float d =  L2 * c12;

  // Damped least squares: dq = J^T (J J^T + lambda^2 I)^-1 * v
  float lam2 = DAMPING * DAMPING;
  float A00 = a*a + b*b + lam2;
  float A01 = a*c + b*d;
  float A11 = c*c + d*d + lam2;
  float det = A00 * A11 - A01 * A01;

  float v0 = vxd + KP * ex;
  float v1 = vzd + KP * ez;

  float w0 = ( A11 * v0 - A01 * v1) / det;
  float w1 = (-A01 * v0 + A00 * v1) / det;

  float dq1 = a * w0 + c * w1;
  float dq2 = b * w0 + d * w1;

  q1 += dq1 * dt;
  q2 += dq2 * dt;
}

// ======================= SERVO OUTPUT =======================
void writeJoints(float hipRad, float kneeRad) {
  float hipDeg  = 90.0f + HIP_DIR  * (degrees(hipRad)  + HIP_ZERO_OFFSET)  + HIP_TRIM;
  float kneeDeg = 90.0f + KNEE_DIR * (degrees(kneeRad) + KNEE_ZERO_OFFSET) + KNEE_TRIM;

  hipDeg  = constrain(hipDeg,  SERVO_MIN_DEG, SERVO_MAX_DEG);
  kneeDeg = constrain(kneeDeg, SERVO_MIN_DEG, SERVO_MAX_DEG);

  float usPerDeg = (SERVO_MAX_US - SERVO_MIN_US) / 180.0f;
  hipServo.writeMicroseconds((int)(SERVO_MIN_US + hipDeg * usPerDeg));
  kneeServo.writeMicroseconds((int)(SERVO_MIN_US + kneeDeg * usPerDeg));
}

// Planar angles -> URDF-style joint angles
void planarToJoint(float p1, float p2, float &hip, float &knee) {
  hip  = -PI / 2.0f - p1;
  knee = -p2;
}

// ======================= SETUP / LOOP =======================
void setup() {
  Serial.begin(115200);

  ESP32PWM::allocateTimer(0);
  ESP32PWM::allocateTimer(1);
  hipServo.setPeriodHertz(50);
  kneeServo.setPeriodHertz(50);
  hipServo.attach(HIP_PIN, SERVO_MIN_US, SERVO_MAX_US);
  kneeServo.attach(KNEE_PIN, SERVO_MIN_US, SERVO_MAX_US);

  initBezier();

  // Start pose from IK
  float px, pz, vx, vz;
  getTrajectory(0.0f, px, pz, vx, vz);
  analyticalIK(px, pz, q1, q2);

  float hipT, kneeT;
  planarToJoint(q1, q2, hipT, kneeT);

  // Neutral pose (both servos at 90 deg)
  float hipStart  = -radians(HIP_ZERO_OFFSET);
  float kneeStart = -radians(KNEE_ZERO_OFFSET);

  // Slowly move from the 90 deg neutral pose to the start pose (~2 s)
  writeJoints(hipStart, kneeStart);
  delay(1000);
  const int N = 100;
  for (int i = 1; i <= N; i++) {
    float f = (float)i / N;
    float h = hipStart  + (hipT  - hipStart)  * f;
    float k = kneeStart + (kneeT - kneeStart) * f;
    writeJoints(h, k);
    delay(20);
  }

  Serial.println("Ready. Send 'g' to go, 's' to stop.");
  lastUs = micros();
}

void loop() {
  if (Serial.available()) {
    char ch = Serial.read();
    if (ch == 's') { running = false; Serial.println("Stopped"); }
    if (ch == 'g') { running = true;  lastUs = micros(); Serial.println("Running"); }
  }
  if (!running) return;

  unsigned long now = micros();
  if (now - lastUs < 10000UL) return;          // 100 Hz control loop
  float dt = (now - lastUs) * 1e-6f;
  lastUs = now;
  if (dt > 0.05f) dt = 0.05f;

  tGait += dt;

  float xd, zd, vxd, vzd;
  getTrajectory(tGait, xd, zd, vxd, vzd);
  clikStep(dt, xd, zd, vxd, vzd);

  float hip, knee;
  planarToJoint(q1, q2, hip, knee);
  writeJoints(hip, knee);

  // Debug at ~5 Hz
  if (++printCount >= 20) {
    printCount = 0;
    float x, z;
    forwardKinematics(q1, q2, x, z);
    Serial.printf("des(%.3f, %.3f)  act(%.3f, %.3f)  hip=%.1f  knee=%.1f deg\n",
                  xd, zd, x, z, degrees(hip), degrees(knee));
  }
}