import numpy as np
import matplotlib.pyplot as plt
import roboticstoolbox as rtb
from spatialmath import SE3

# =====================================================================
# 1. ROBOT MODEL DEFINITION (Robotics Toolbox DH Parameters)
# =====================================================================
L1 = 0.25  # Femur (thigh) length in meters
L2 = 0.25  # Tibia (shank) length in meters

# Define a 2-DOF planar leg using Standard Denavit-Hartenberg (DH) parameters
# Note: In standard 2D DH, movement is in the X-Y plane. We treat Y as vertical (Z).
leg = rtb.DHRobot([
    rtb.RevoluteDH(a=L1, alpha=0, d=0),
    rtb.RevoluteDH(a=L2, alpha=0, d=0)
], name="Quadruped_2DOF_Leg")

print(leg)

# =====================================================================
# 2. KINEMATICS & CONTROL FUNCTIONS
# =====================================================================
def forward_kinematics(q, l1=L1, l2=L2):
    """Computes end-effector (x, z) position from joint angles q = [q1, q2]."""
    q1, q2 = q[0], q[1]
    x = l1 * np.cos(q1) + l2 * np.cos(q1 + q2)
    z = l1 * np.sin(q1) + l2 * np.sin(q1 + q2)
    return np.array([x, z])

def analytical_ik(x, z, l1=L1, l2=L2, knee_bend=-1):
    """
    Analytical Inverse Kinematics for a 2-link planar leg.
    knee_bend = -1 or 1 selects knee-backward vs knee-forward configuration.
    """
    r_sq = x**2 + z**2
    cos_q2 = (r_sq - l1**2 - l2**2) / (2 * l1 * l2)
    
    # Clamp to [-1, 1] to prevent NaN from floating-point inaccuracies at workspace boundary
    cos_q2 = np.clip(cos_q2, -1.0, 1.0)
    sin_q2 = knee_bend * np.sqrt(1.0 - cos_q2**2)
    
    q2 = np.arctan2(sin_q2, cos_q2)
    q1 = np.arctan2(z, x) - np.arctan2(l2 * sin_q2, l1 + l2 * cos_q2)
    return np.array([q1, q2])

def analytical_jacobian(q, l1=L1, l2=L2):
    """Computes the 2x2 translational Jacobian in the sagittal plane."""
    q1, q2 = q[0], q[1]
    s1 = np.sin(q1)
    c1 = np.cos(q1)
    s12 = np.sin(q1 + q2)
    c12 = np.cos(q1 + q2)
    
    J = np.array([
        [-l1 * s1 - l2 * s12, -l2 * s12],
        [ l1 * c1 + l2 * c12,  l2 * c12]
    ])
    return J

def damped_pseudo_inverse(J, damping=0.01):
    """Computes Damped Least Squares (DLS) pseudo-inverse for singularity robustness."""
    I = np.eye(J.shape[0])
    return J.T @ np.linalg.inv(J @ J.T + (damping**2) * I)

# =====================================================================
# 3. PATH & MOTION PLANNING (Cubic Bézier Swing + Linear Stance)
# =====================================================================
def cubic_bezier(p0, p1, p2, p3, s):
    """
    Evaluates position and first derivative (ds) of a 3D/2D Cubic Bézier curve
    for normalized phase s in [0, 1].
    """
    pos = ((1 - s)**3 * p0 +
           3 * (1 - s)**2 * s * p1 +
           3 * (1 - s) * s**2 * p2 +
           s**3 * p3)
           
    dpos_ds = (3 * (1 - s)**2 * (p1 - p0) +
               6 * (1 - s) * s * (p2 - p1) +
               3 * s**2 * (p3 - p2))
    return pos, dpos_ds

def generate_gait_trajectory(step_length=0.14, step_height=0.07, z_home=-0.35, 
                             T_cycle=1.0, dt=0.005):
    """
    Generates one full gait cycle (50% Swing phase, 50% Stance phase)
    returning desired positions [x, z] and velocities [vx, vz].
    """
    t_steps = np.arange(0, T_cycle, dt)
    T_swing = T_cycle / 2.0
    T_stance = T_cycle / 2.0
    
    x_start = -step_length / 2.0
    x_end   =  step_length / 2.0
    
    # Control points for Swing Phase (Cubic Bézier)
    P0 = np.array([x_start, z_home])
    P1 = np.array([x_start, z_home + step_height * 1.33]) # Lift-off vertical tangent
    P2 = np.array([x_end,   z_home + step_height * 1.33]) # Touch-down vertical tangent
    P3 = np.array([x_end,   z_home])
    
    pos_traj = []
    vel_traj = []
    
    for t in t_steps:
        if t < T_swing:
            # Swing phase: Foot moves forward in the air
            s = t / T_swing
            ds_dt = 1.0 / T_swing
            pos, dpos_ds = cubic_bezier(P0, P1, P2, P3, s)
            vel = dpos_ds * ds_dt
        else:
            # Stance phase: Foot sweeps backward on ground at constant height
            s = (t - T_swing) / T_stance
            ds_dt = 1.0 / T_stance
            pos = (1 - s) * P3 + s * P0
            vel = (P0 - P3) * ds_dt
            
        pos_traj.append(pos)
        vel_traj.append(vel)
        
    return t_steps, np.array(pos_traj), np.array(vel_traj)

# =====================================================================
# 4. MAIN SIMULATION LOOP (CLIK Velocity Control)
# =====================================================================
dt = 0.01
T_total = 2.0  # Simulate 2 full gait cycles
t_cycle, pos_des_cycle, vel_des_cycle = generate_gait_trajectory(T_cycle=1.0, dt=dt)

# Tile trajectory for 2 cycles
t_vec = np.arange(0, T_total, dt)
pos_des = np.vstack([pos_des_cycle, pos_des_cycle])
vel_des = np.vstack([vel_des_cycle, vel_des_cycle])

# Initialize joint angles at the exact starting point using Analytical IK
q_current = analytical_ik(pos_des[0, 0], pos_des[0, 1], knee_bend=1)

# Controller Gains
Kp = np.diag([25.0, 25.0])  # Task-space proportional gain

# Data logging arrays
q_log = []
qd_log = []
pos_actual_log = []

for i in range(len(t_vec)):
    x_d = pos_des[i]
    dx_d = vel_des[i]
    
    # 1. Measure current foot position via Forward Kinematics
    x_curr = forward_kinematics(q_current)
    
    # 2. Compute task-space position error
    error = x_d - x_curr
    
    # 3. Compute Jacobian and its Damped Pseudo-Inverse
    # (You can also call leg.jacob0(q_current)[0:2, :] from Robotics Toolbox)
    J = analytical_jacobian(q_current)
    J_pinv = damped_pseudo_inverse(J, damping=0.005)
    
    # 4. CLIK Control Law: Feedforward Velocity + Proportional Error Feedback
    dq_cmd = J_pinv @ (dx_d + Kp @ error)
    
    # Log states
    q_log.append(q_current.copy())
    qd_log.append(dq_cmd.copy())
    pos_actual_log.append(x_curr.copy())
    
    # 5. Numerical Integration (Euler step simulating velocity-controlled actuators)
    q_current = q_current + dq_cmd * dt

q_log = np.array(q_log)
qd_log = np.array(qd_log)
pos_actual_log = np.array(pos_actual_log)

# =====================================================================
# 5. TELEMETRY PLOTS & ROBOTICS TOOLBOX ANIMATION
# =====================================================================
fig, axs = plt.subplots(2, 2, figsize=(12, 8))
fig.suptitle("Quadruped 2-DOF Leg: Path Planning, IK & CLIK Velocity Control", fontsize=14)

# Plot 1: Task-Space Foot Trajectory
axs[0, 0].plot(pos_des[:, 0], pos_des[:, 1], 'r--', linewidth=2, label='Desired Bézier Path')
axs[0, 0].plot(pos_actual_log[:, 0], pos_actual_log[:, 1], 'b-', linewidth=1.5, label='Actual Foot Path (CLIK)')
axs[0, 0].set_title("Sagittal Plane Foot Trajectory (X vs Z)")
axs[0, 0].set_xlabel("X Position [m]")
axs[0, 0].set_ylabel("Z Height [m]")
axs[0, 0].legend()
axs[0, 0].grid(True)
axs[0, 0].axis('equal')

# Plot 2: End-Effector Velocities
axs[0, 1].plot(t_vec, vel_des[:, 0], 'r-', label='Desired Vx [m/s]')
axs[0, 1].plot(t_vec, vel_des[:, 1], 'b-', label='Desired Vz [m/s]')
axs[0, 1].set_title("End-Effector Task-Space Velocities")
axs[0, 1].set_xlabel("Time [s]")
axs[0, 1].set_ylabel("Velocity [m/s]")
axs[0, 1].legend()
axs[0, 1].grid(True)

# Plot 3: Joint Angles (IK Output)
axs[1, 0].plot(t_vec, np.rad2deg(q_log[:, 0]), label='Hip Angle q1 [deg]')
axs[1, 0].plot(t_vec, np.rad2deg(q_log[:, 1]), label='Knee Angle q2 [deg]')
axs[1, 0].set_title("Joint Angles Over Time")
axs[1, 0].set_xlabel("Time [s]")
axs[1, 0].set_ylabel("Angle [deg]")
axs[1, 0].legend()
axs[1, 0].grid(True)

# Plot 4: Commanded Joint Velocities
axs[1, 1].plot(t_vec, qd_log[:, 0], label='Hip Velocity dq1 [rad/s]')
axs[1, 1].plot(t_vec, qd_log[:, 1], label='Knee Velocity dq2 [rad/s]')
axs[1, 1].set_title("Commanded Joint Velocities (Velocity Control)")
axs[1, 1].set_xlabel("Time [s]")
axs[1, 1].set_ylabel("Angular Velocity [rad/s]")
axs[1, 1].legend()
axs[1, 1].grid(True)

plt.tight_layout()
plt.show()

# Run 3D/2D Stick-Figure Animation in Robotics Toolbox
print("Launching Robotics Toolbox animation...")
leg.plot(q_log, dt=dt, block=True, limits=[-0.4, 0.4, -0.5, 0.1, -0.1, 0.1])