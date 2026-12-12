import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# =====================================================================
# 1. ROBOT GEOMETRY & MODEL PARAMETERS
# =====================================================================
L1 = 0.25          # Femur (thigh) length [m]
L2 = 0.25          # Tibia (shank) length [m]
BODY_LENGTH = 0.60 # Hip-to-hip longitudinal distance [m]
BODY_WIDTH  = 0.30 # Hip-to-hip lateral distance [m]

# Hip coordinates in the Robot Body Frame [X, Y, Z]
HIP_OFFSETS = {
    'FL': np.array([ BODY_LENGTH / 2,  BODY_WIDTH / 2, 0.0]),
    'FR': np.array([ BODY_LENGTH / 2, -BODY_WIDTH / 2, 0.0]),
    'HL': np.array([-BODY_LENGTH / 2,  BODY_WIDTH / 2, 0.0]),
    'HR': np.array([-BODY_LENGTH / 2, -BODY_WIDTH / 2, 0.0])
}

# Trot Gait Phase Offsets: FL & HR in phase (0.0), FR & HL shifted by 50% (0.5)
PHASE_OFFSETS = {
    'FL': 0.0,
    'HR': 0.0,
    'FR': 0.5,
    'HL': 0.5
}

LEG_NAMES = ['FL', 'FR', 'HL', 'HR']

# =====================================================================
# 2. KINEMATICS & JACOBIAN FUNCTIONS (Local Sagittal Plane X-Z)
# =====================================================================
def forward_kinematics(q, l1=L1, l2=L2):
    """Returns both knee and foot (x, z) positions in the local hip frame."""
    q1, q2 = q[0], q[1]
    x_knee = l1 * np.cos(q1)
    z_knee = l1 * np.sin(q1)
    
    x_foot = x_knee + l2 * np.cos(q1 + q2)
    z_foot = z_knee + l2 * np.sin(q1 + q2)
    return np.array([x_foot, z_foot]), np.array([x_knee, z_knee])

def analytical_ik(x, z, l1=L1, l2=L2, knee_bend=1):
    """Analytical Inverse Kinematics for a 2-link planar leg."""
    r_sq = x**2 + z**2
    cos_q2 = (r_sq - l1**2 - l2**2) / (2 * l1 * l2)
    cos_q2 = np.clip(cos_q2, -1.0, 1.0)
    sin_q2 = knee_bend * np.sqrt(1.0 - cos_q2**2)
    
    q2 = np.arctan2(sin_q2, cos_q2)
    q1 = np.arctan2(z, x) - np.arctan2(l2 * sin_q2, l1 + l2 * cos_q2)
    return np.array([q1, q2])

def analytical_jacobian(q, l1=L1, l2=L2):
    """Computes the 2x2 translational Jacobian in the sagittal plane."""
    q1, q2 = q[0], q[1]
    s1, c1 = np.sin(q1), np.cos(q1)
    s12, c12 = np.sin(q1 + q2), np.cos(q1 + q2)
    
    return np.array([
        [-l1 * s1 - l2 * s12, -l2 * s12],
        [ l1 * c1 + l2 * c12,  l2 * c12]
    ])

def damped_pseudo_inverse(J, damping=0.005):
    """Damped Least Squares (DLS) pseudo-inverse."""
    I = np.eye(J.shape[0])
    return J.T @ np.linalg.inv(J @ J.T + (damping**2) * I)

# =====================================================================
# 3. PHASE-BASED TROT TRAJECTORY GENERATOR
# =====================================================================
def cubic_bezier(p0, p1, p2, p3, s):
    """Evaluates position and derivative of a 2D Cubic Bezier curve for s in [0, 1]."""
    pos = ((1 - s)**3 * p0 +
           3 * (1 - s)**2 * s * p1 +
           3 * (1 - s) * s**2 * p2 +
           s**3 * p3)
           
    dpos_ds = (3 * (1 - s)**2 * (p1 - p0) +
               6 * (1 - s) * s * (p2 - p1) +
               3 * s**2 * (p3 - p2))
    return pos, dpos_ds

def get_leg_trajectory_at_time(t, phase_offset, step_length=0.14, step_height=0.07, 
                               z_home=-0.35, T_cycle=0.8):
    """
    Computes instantaneous desired local [x, z] position and [vx, vz] velocity 
    for a leg given master time t and the leg's phase_offset in [0, 1).
    """
    # Normalized phase in [0, 1)
    phi = ((t / T_cycle) + phase_offset) % 1.0
    
    T_swing = T_cycle * 0.5
    T_stance = T_cycle * 0.5
    
    x_start = -step_length / 2.0
    x_end   =  step_length / 2.0
    
    P0 = np.array([x_start, z_home])
    P1 = np.array([x_start, z_home + step_height * 1.33])
    P2 = np.array([x_end,   z_home + step_height * 1.33])
    P3 = np.array([x_end,   z_home])
    
    if phi < 0.5:
        # Swing phase (0.0 <= phi < 0.5)
        s = phi / 0.5
        ds_dt = 1.0 / T_swing
        pos, dpos_ds = cubic_bezier(P0, P1, P2, P3, s)
        vel = dpos_ds * ds_dt
        in_swing = 1
    else:
        # Stance phase (0.5 <= phi < 1.0)
        s = (phi - 0.5) / 0.5
        ds_dt = 1.0 / T_stance
        pos = (1.0 - s) * P3 + s * P0
        vel = (P0 - P3) * ds_dt
        in_swing = 0
        
    return pos, vel, in_swing

# =====================================================================
# 4. 4-LEG CLIK SIMULATION LOOP
# =====================================================================
dt = 0.01
T_cycle = 0.8
T_total = 2.4  # 3 full gait cycles
t_vec = np.arange(0, T_total, dt)
N_steps = len(t_vec)

Kp = np.diag([30.0, 30.0])  # CLIK proportional gain

# Initialize state dictionaries for all 4 legs
q_curr = {}
q_log = {leg: np.zeros((N_steps, 2)) for leg in LEG_NAMES}
pos_des_log = {leg: np.zeros((N_steps, 2)) for leg in LEG_NAMES}
pos_act_log = {leg: np.zeros((N_steps, 2)) for leg in LEG_NAMES}
knee_act_log = {leg: np.zeros((N_steps, 2)) for leg in LEG_NAMES}
swing_state_log = {leg: np.zeros(N_steps) for leg in LEG_NAMES}

# Set initial joint angles at t = 0 using Analytical IK
for leg in LEG_NAMES:
    p0, _, _ = get_leg_trajectory_at_time(0.0, PHASE_OFFSETS[leg], T_cycle=T_cycle)
    q_curr[leg] = analytical_ik(p0[0], p0[1], knee_bend=1)

# Run Time-Stepping Simulation
for i, t in enumerate(t_vec):
    for leg in LEG_NAMES:
        # 1. Get desired local trajectory state for this leg's phase
        x_d, dx_d, in_swing = get_leg_trajectory_at_time(
            t, PHASE_OFFSETS[leg], T_cycle=T_cycle
        )
        
        # 2. Forward Kinematics
        x_curr, x_knee = forward_kinematics(q_curr[leg])
        
        # 3. CLIK Control Law
        error = x_d - x_curr
        J = analytical_jacobian(q_curr[leg])
        J_pinv = damped_pseudo_inverse(J, damping=0.005)
        dq_cmd = J_pinv @ (dx_d + Kp @ error)
        
        # 4. Log Telemetry
        q_log[leg][i] = q_curr[leg]
        pos_des_log[leg][i] = x_d
        pos_act_log[leg][i] = x_curr
        knee_act_log[leg][i] = x_knee
        swing_state_log[leg][i] = in_swing
        
        # 5. Integrate Joint Angles
        q_curr[leg] = q_curr[leg] + dq_cmd * dt

# =====================================================================
# 5. TELEMETRY PLOTS (Gait Phase, Foot Heights & Joint Angles)
# =====================================================================
fig_telem, axs = plt.subplots(2, 2, figsize=(13, 8))
fig_telem.suptitle("Quadruped Trot Gait: 4-Leg Coordination & CLIK Telemetry", fontsize=14)

# Plot 1: Trot Contact Schedule (Stance vs Swing)
for idx, leg in enumerate(LEG_NAMES):
    # Plot bars where leg is in STANCE (1 - swing_state)
    stance = 1 - swing_state_log[leg]
    axs[0, 0].fill_between(t_vec, idx - 0.35, idx + 0.35, where=(stance > 0.5),
                           color='tab:blue' if leg in ['FL', 'HR'] else 'tab:orange', alpha=0.8)
axs[0, 0].set_yticks(range(4))
axs[0, 0].set_yticklabels(['FL (Pair 1)', 'FR (Pair 2)', 'HL (Pair 2)', 'HR (Pair 1)'])
axs[0, 0].set_title("Trot Contact Schedule (Colored = Stance / Ground Contact)")
axs[0, 0].set_xlabel("Time [s]")
axs[0, 0].grid(True, axis='x', linestyle='--')

# Plot 2: Foot X Positions (Anti-Phase Verification)
axs[0, 1].plot(t_vec, pos_act_log['FL'][:, 0], 'b-', linewidth=2, label='FL & HR (Pair 1)')
axs[0, 1].plot(t_vec, pos_act_log['FR'][:, 0], 'r--', linewidth=2, label='FR & HL (Pair 2)')
axs[0, 1].set_title("Longitudinal Foot Position X(t) in Local Hip Frame")
axs[0, 1].set_xlabel("Time [s]")
axs[0, 1].set_ylabel("X Position [m]")
axs[0, 1].legend()
axs[0, 1].grid(True)

# Plot 3: Foot Z Heights (Clearance Verification)
axs[1, 0].plot(t_vec, pos_act_log['FL'][:, 1], 'b-', linewidth=2, label='FL & HR Z-Height')
axs[1, 0].plot(t_vec, pos_act_log['FR'][:, 1], 'r--', linewidth=2, label='FR & HL Z-Height')
axs[1, 0].set_title("Vertical Foot Trajectory Z(t) in Local Hip Frame")
axs[1, 0].set_xlabel("Time [s]")
axs[1, 0].set_ylabel("Z Height [m]")
axs[1, 0].legend()
axs[1, 0].grid(True)

# Plot 4: Joint Angles for Diagonal Pair 1 vs Pair 2
axs[1, 1].plot(t_vec, np.rad2deg(q_log['FL'][:, 0]), 'b-', label='FL Hip (q1)')
axs[1, 1].plot(t_vec, np.rad2deg(q_log['FL'][:, 1]), 'b:', label='FL Knee (q2)')
axs[1, 1].plot(t_vec, np.rad2deg(q_log['FR'][:, 0]), 'r-', label='FR Hip (q1)')
axs[1, 1].plot(t_vec, np.rad2deg(q_log['FR'][:, 1]), 'r:', label='FR Knee (q2)')
axs[1, 1].set_title("Joint Angles: FL vs FR (50% Phase Shift)")
axs[1, 1].set_xlabel("Time [s]")
axs[1, 1].set_ylabel("Angle [deg]")
axs[1, 1].legend(loc='upper right', fontsize=8)
axs[1, 1].grid(True)

plt.tight_layout()

# =====================================================================
# 6. 3D FULL-QUADRUPED ANIMATION
# =====================================================================
fig_3d = plt.figure(figsize=(9, 7))
ax3d = fig_3d.add_subplot(111, projection='3d')
ax3d.set_title("3D Quadruped Trot Simulation (Blue = FL/HR Pair, Red = FR/HL Pair)")

# Draw Robot Torso Rectangle connecting the 4 Hips
torso_order = ['FL', 'FR', 'HR', 'HL', 'FL']
torso_pts = np.array([HIP_OFFSETS[k] for k in torso_order])
ax3d.plot(torso_pts[:, 0], torso_pts[:, 1], torso_pts[:, 2], 'k-', linewidth=3, label='Torso')

# Draw Faint Ground Plane Grid at z = -0.35
gx, gy = np.meshgrid(np.linspace(-0.5, 0.5, 5), np.linspace(-0.3, 0.3, 5))
gz = np.full_like(gx, -0.35)
ax3d.plot_wireframe(gx, gy, gz, color='gray', alpha=0.3)

# Initialize Leg Line Objects
leg_lines = {}
colors = {'FL': 'blue', 'HR': 'blue', 'FR': 'red', 'HL': 'red'}
for leg in LEG_NAMES:
    line, = ax3d.plot([], [], [], 'o-', color=colors[leg], linewidth=3, markersize=6)
    leg_lines[leg] = line

ax3d.set_xlim([-0.55, 0.55])
ax3d.set_ylim([-0.40, 0.40])
ax3d.set_zlim([-0.45, 0.15])
ax3d.set_xlabel('X (Forward) [m]')
ax3d.set_ylabel('Y (Lateral) [m]')
ax3d.set_zlabel('Z (Vertical) [m]')
ax3d.view_init(elev=22, azim=-45)

def update_animation(frame):
    for leg in LEG_NAMES:
        hip_xyz = HIP_OFFSETS[leg]
        
        # Transform local 2D (x, z) coordinates into 3D Body Frame (X, Y, Z)
        knee_xz = knee_act_log[leg][frame]
        foot_xz = pos_act_log[leg][frame]
        
        knee_xyz = hip_xyz + np.array([knee_xz[0], 0.0, knee_xz[1]])
        foot_xyz = hip_xyz + np.array([foot_xz[0], 0.0, foot_xz[1]])
        
        xs = [hip_xyz[0], knee_xyz[0], foot_xyz[0]]
        ys = [hip_xyz[1], knee_xyz[1], foot_xyz[1]]
        zs = [hip_xyz[2], knee_xyz[2], foot_xyz[2]]
        
        leg_lines[leg].set_data(xs, ys)
        leg_lines[leg].set_3d_properties(zs)
    return list(leg_lines.values())

ani = FuncAnimation(fig_3d, update_animation, frames=N_steps, interval=dt*1000, blit=False)
plt.show()