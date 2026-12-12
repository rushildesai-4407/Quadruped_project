
/*
 * ESP32 2-DOF Quadruped Leg Controller
 *
 * Joints:
 *   1. Hip pitch
 *   2. Knee
 *
 * Features:
 *   - Inverse Kinematics (IK) position control
 *   - Forward Kinematics (FK)
 *   - Jacobian-based velocity control
 *   - Damped Least Squares (DLS)
 *   - Stance and swing foot trajectories
 *   - Joint-limit and workspace warnings
 *   - Serial Monitor control
 *
 * Library:
 *   ESP32Servo
 *
 * Serial Monitor:
 *   Baud rate: 115200
 *   Commands:
 *     g : Start/stop walking
 *     m : Switch control mode
 *     + : Increase walking speed
 *     - : Decrease walking speed
 *
 * Coordinate system:
 *   x = forward
 *   z = upward
 *   theta1 = hip angle from downward vertical
 *   theta2 = knee angle relative to thigh
 *
 * IMPORTANT:
 *   Verify servo directions, offsets, pulse limits, and
 *   mechanical joint limits before operating the linkage.
 */



// IK branch: +1 or -1
const int ELBOW = +1;

// Servo mapping:
// servo angle = offset + sign * model angle
const float HIP_SIGN = +1.0f;
const float HIP_OFFSET_DEG = 90.0f;

// Example reversed knee mapping.
// Verify against the actual linkage before use.
const float KNEE_SIGN = -1.0f;
const float KNEE_OFFSET_DEG = 180.0f;

// Model joint limits in degrees
const float T1_MIN = -60.0f;
const float T1_MAX =  60.0f;

const float T2_MIN = 10.0f;
const float T2_MAX = 150.0f;



// Gait parameters
float gaitPeriod = 1.2f;

const float DUTY = 0.5f;
const float STRIDE = 0.20f;
const float STEP_H = 0.15f;

const float X0 = 0.00f;
const float Z_GROUND = -0.15f;

// Jacobian controller parameters
const float KP_POS = 8.0f;
const float LAMBDA = 0.02f;

// Maximum commanded model joint speed
const float SERVO_MAX_SPEED_DPS = 300.0f;

// Control loop
const float DT = 0.02f;  // 50 Hz

const float D2R = PI / 180.0f;
const float R2D = 180.0f / PI;

// =====================================================
// GLOBAL VARIABLES

struct Vec2 {
  float x;
  float z;
};

float th1 = 0.0f;
float th2 = 0.0f;

bool walking = false;
bool velocityMode = false;

float phase = 0.0f;

// Diagnostics
bool workspaceWarningShown = false;
bool jointWarningShown = false;

// =====================================================
// FORWARD KINEMATICS
// =====================================================

Vec2 fk(float t1, float t2) {
  Vec2 p;

  p.x = L1 * sinf(t1)
      + L2 * sinf(t1 + t2);

  p.z = -L1 * cosf(t1)
      - L2 * cosf(t1 + t2);

  return p;
}

// =====================================================
// INVERSE KINEMATICS
// =====================================================

// Returns false if the target is outside the theoretical
// workspace. The target is projected to the reachable
// radial boundary before calculating the joint angles.
//
// This function does not guarantee compliance with
// mechanical joint limits.

bool ik(float x, float z, float &t1, float &t2) {

  float r2 = x * x + z * z;

  float rMin = fabsf(L1 - L2);
  float rMax = L1 + L2;

  float r = sqrtf(r2);

  bool reachable = true;

  // Avoid undefined angles at the exact hip origin.
  if (r < 0.0001f) {
    x = 0.0f;
    z = -0.0001f;
    r = 0.0001f;
    reachable = false;
  }

  // Keep target inside the theoretical workspace.
  if (r > rMax) {
    float scale = (rMax - 0.001f) / r;

    x *= scale;
    z *= scale;

    reachable = false;
  }

  if (r < rMin) {
    float scale = (rMin + 0.001f) / r;

    x *= scale;
    z *= scale;

    reachable = false;
  }

  float D =
      (x * x + z * z - L1 * L1 - L2 * L2)
      / (2.0f * L1 * L2);

  D = constrain(D, -1.0f, 1.0f);

  t2 = atan2f(
      ELBOW * sqrtf(fmaxf(0.0f, 1.0f - D * D)),
      D
  );

  float phi = atan2f(x, -z);

  float beta = atan2f(
      L2 * sinf(t2),
      L1 + L2 * cosf(t2)
  );

  t1 = phi - beta;

  return reachable;
}

void jacobian(float t1, float t2, float J[2][2]) {

  float s1 = sinf(t1);
  float c1 = cosf(t1);

  float s12 = sinf(t1 + t2);
  float c12 = cosf(t1 + t2);

  J[0][0] = L1 * c1 + L2 * c12;
  J[0][1] = L2 * c12;

  J[1][0] = L1 * s1 + L2 * s12;
  J[1][1] = L2 * s12;
}

void dlsSolve(
    const float J[2][2],
    const Vec2 &v,
    float &td1,
    float &td2
) {

  float A00 =
      J[0][0] * J[0][0]
    + J[0][1] * J[0][1]
    + LAMBDA * LAMBDA;

  float A01 =
      J[0][0] * J[1][0]
    + J[0][1] * J[1][1];

  float A11 =
      J[1][0] * J[1][0]
    + J[1][1] * J[1][1]
    + LAMBDA * LAMBDA;

  float det = A00 * A11 - A01 * A01;

  // Damping should keep the determinant positive.
  if (fabsf(det) < 1e-9f) {
    td1 = 0.0f;
    td2 = 0.0f;
    return;
  }

  float y0 = (A11 * v.x - A01 * v.z) / det;
  float y1 = (-A01 * v.x + A00 * v.z) / det;

  td1 = J[0][0] * y0 + J[1][0] * y1;
  td2 = J[0][1] * y0 + J[1][1] * y1;
}

void trajectory(float ph, Vec2 &p, Vec2 &v) {

  float Ts = DUTY * gaitPeriod;
  float Tsw = (1.0f - DUTY) * gaitPeriod;

  if (ph < DUTY) {

    // Stance: move foot backward along the ground.

    float s = ph / DUTY;

    p.x = X0 + STRIDE * 0.5f - STRIDE * s;
    p.z = Z_GROUND;

    v.x = -STRIDE / Ts;
    v.z = 0.0f;

  } else {

    // Swing: lift foot and return it forward.

    float s = (ph - DUTY) / (1.0f - DUTY);

    float a = 2.0f * PI * s;

    p.x = X0 - STRIDE * 0.5f
        + STRIDE * (
            s - sinf(a) / (2.0f * PI)
          );

    p.z = Z_GROUND
        + STEP_H * (1.0f - cosf(a)) * 0.5f;

    v.x = STRIDE * (1.0f - cosf(a)) / Tsw;

    v.z = STEP_H * PI * sinf(a) / Tsw;
  }
}


void writeJoint(
    Servo &sv,
    float thetaRad,
    float sign,
    float offsetDeg
) {

  float deg = offsetDeg + sign * thetaRad * R2D;

  // Convert calibrated servo angle to pulse width.
  deg = constrain(deg, 0.0f, 180.0f);

  int us = SERVO_MIN_US
         + (int)(
             (deg / 180.0f)
             * (SERVO_MAX_US - SERVO_MIN_US)
           );

  sv.writeMicroseconds(us);
}

void outputServos() {

  writeJoint(
      hipServo,
      th1,
      HIP_SIGN,
      HIP_OFFSET_DEG
  );

  writeJoint(
      kneeServo,
      th2,
      KNEE_SIGN,
      KNEE_OFFSET_DEG
  );
}


bool jointLimitsValid(float t1, float t2) {

  return
      t1 >= T1_MIN * D2R &&
      t1 <= T1_MAX * D2R &&
      t2 >= T2_MIN * D2R &&
      t2 <= T2_MAX * D2R;
}

void applyJointLimits() {

  th1 = constrain(
      th1,
      T1_MIN * D2R,
      T1_MAX * D2R
  );

  th2 = constrain(
      th2,
      T2_MIN * D2R,
      T2_MAX * D2R
  );
}


void goToStand() {

  bool reachable = ik(X0, Z_GROUND, th1, th2);

  if (!reachable) {
    Serial.println(
        "WARN: Stand target outside workspace."
    );
  }

  if (!jointLimitsValid(th1, th2)) {
    Serial.println(
        "WARN: Stand pose exceeds model joint limits."
    );
  }

  applyJointLimits();

  outputServos();
}


void handleSerial() {

  while (Serial.available() > 0) {

    char c = Serial.read();

    if (c == 'g' || c == 'G') {

      walking = !walking;

      if (walking) {

        // Start from the beginning of the gait.
        phase = 0.0f;

        Serial.println("gait ON");

      } else {

        phase = 0.0f;

        goToStand();

        Serial.println("gait OFF");
      }

    } else if (c == 'm' || c == 'M') {

      // Synchronize the model with the current
      // desired trajectory position before switching.

      if (walking) {

        Vec2 p, v;

        trajectory(phase, p, v);

        float a1, a2;

        bool reachable = ik(p.x, p.z, a1, a2);

        if (!reachable) {
          Serial.println(
              "WARN: Mode-switch target outside workspace."
          );
        }

        th1 = a1;
        th2 = a2;

        if (!jointLimitsValid(th1, th2)) {
          Serial.println(
              "WARN: Mode-switch target exceeds joint limits."
          );
        }

        applyJointLimits();
        outputServos();
      }

      velocityMode = !velocityMode;

      Serial.println(
          velocityMode
          ? "mode: Jacobian velocity"
          : "mode: IK position"
      );

    } else if (c == '+') {

      gaitPeriod = fmaxf(0.4f, gaitPeriod - 0.1f);

      Serial.print("period ");
      Serial.println(gaitPeriod, 2);

    } else if (c == '-') {

      gaitPeriod = fminf(3.0f, gaitPeriod + 0.1f);

      Serial.print("period ");
      Serial.println(gaitPeriod, 2);
    }
  }
}


void setup() {
  goToStand();
}


void loop() {

  static uint32_t tNext = micros();

  handleSerial();

  if (walking) {

    // Advance gait phase.
    phase += DT / gaitPeriod;

    if (phase >= 1.0f) {
      phase -= 1.0f;
    }

    Vec2 pDes;
    Vec2 vDes;

    trajectory(phase, pDes, vDes);

    // -----------------------------------------------
    // MODE A: INVERSE KINEMATICS POSITION CONTROL
    // -----------------------------------------------

    if (!velocityMode) {

      float a1, a2;

      bool reachable = ik(
          pDes.x,
          pDes.z,
          a1,
          a2
      );

      if (!reachable && !workspaceWarningShown) {

        Serial.println(
            "WARN: Target outside workspace."
        );

        workspaceWarningShown = true;
      }

      if (reachable) {
        workspaceWarningShown = false;
      }

      if (!jointLimitsValid(a1, a2)) {

        if (!jointWarningShown) {

          Serial.println(
              "WARN: IK solution exceeds joint limits."
          );

          jointWarningShown = true;
        }

      } else {

        jointWarningShown = false;
      }

      th1 = a1;
      th2 = a2;

    }

    // -----------------------------------------------
    // MODE B: JACOBIAN VELOCITY CONTROL
    // -----------------------------------------------

    else {

      // Actual foot position predicted by the model.
      Vec2 pAct = fk(th1, th2);

      // Desired velocity plus position correction.
      Vec2 vCmd;

      vCmd.x =
          vDes.x
        + KP_POS * (pDes.x - pAct.x);

      vCmd.z =
          vDes.z
        + KP_POS * (pDes.z - pAct.z);

      float J[2][2];

      jacobian(th1, th2, J);

      float td1, td2;

      dlsSolve(
          J,
          vCmd,
          td1,
          td2
      );

      // Limit model joint velocity.
      float vmax = SERVO_MAX_SPEED_DPS * D2R;

      td1 = constrain(td1, -vmax, vmax);
      td2 = constrain(td2, -vmax, vmax);

      // Integrate joint velocities.
      th1 += td1 * DT;
      th2 += td2 * DT;

      if (!jointLimitsValid(th1, th2)) {

        if (!jointWarningShown) {

          Serial.println(
              "WARN: Jacobian controller reached joint limits."
          );

          jointWarningShown = true;
        }

      } else {

        jointWarningShown = false;
      }
    }

    // Apply model joint limits and output servo commands.
    applyJointLimits();

    outputServos();
  }

  // -----------------------------------------------
  // FIXED-RATE CONTROL LOOP
  // -----------------------------------------------

  tNext += (uint32_t)(DT * 1000000.0f);

  int32_t wait = (int32_t)(tNext - micros());

  if (wait > 0) {

    delayMicroseconds(wait);

  } else {

    // Prevent timing drift after an overrun.
    tNext = micros();
  }
}

