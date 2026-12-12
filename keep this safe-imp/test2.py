#!/usr/bin/env python3
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
import math
import time
import numpy as np
import matplotlib.pyplot as plt
import roboticstoolbox as rtb
from spatialmath import SE3

L1 = 0.25  # thigh length in meters
L2 = 0.25  # shank length in meters

class TrajectoryLegController(Node):
    def __init__(self):
        super().__init__('trajectory_leg_controller')
        self.publisher_ = self.create_publisher(JointState, 'joint_states', 10)
        
        # Run at 100Hz
        self.timer_period = 0.01  
        self.timer = self.create_timer(self.timer_period, self.timer_callback)

        # 1. HARDWARE PARAMETERS
        self.L1 = L1  
        self.L2 = L2
        self.step_length = 0.3
        self.step_height = 0.07
        self.z_home = -0.35
        self.T_cycle = 1.0

        self.t_accumulated = 0.0
        self.last_time = time.time()

    def analytical_ik(self, x, z, knee_bend=-1):
        """ Calculates exact joint angles for a given X, Z coordinate """
        r_sq = x**2 + z**2
        
        # Failsafe: Prevent math errors if the target is out of physical reach
        max_reach = (self.L1 + self.L2) ** 2
        if r_sq > max_reach:
            r_sq = max_reach - 0.0001
            
        cos_q2 = (r_sq - self.L1**2 - self.L2**2) / (2.0 * self.L1 * self.L2)
        cos_q2 = max(-1.0, min(1.0, cos_q2)) # Clamp to [-1, 1]
        
        # knee_bend = -1 forces the knee to bend backwards like a quadruped/dog
        sin_q2 = knee_bend * math.sqrt(1.0 - cos_q2**2)
        
        q2 = math.atan2(sin_q2, cos_q2)
        q1 = math.atan2(z, x) - math.atan2(self.L2 * sin_q2, self.L1 + self.L2 * cos_q2)
        return q1, q2

    def get_trajectory(self, t):
        """ Generates the exact X, Z coordinates for the stepping motion """
        t = t % self.T_cycle
        T_swing = self.T_cycle / 2.0
        T_stance = self.T_cycle / 2.0
        
        x_start = -self.step_length / 2.0
        x_end   =  self.step_length / 2.0
        
        P0x, P0z = x_start, self.z_home
        P1x, P1z = x_start, self.z_home + self.step_height * 1.33
        P2x, P2z = x_end,   self.z_home + self.step_height * 1.33
        P3x, P3z = x_end,   self.z_home
        
        if t < T_swing:
            s = t / T_swing
            s_inv = 1.0 - s
            x = (s_inv**3)*P0x + 3*(s_inv**2)*s*P1x + 3*s_inv*(s**2)*P2x + (s**3)*P3x
            z = (s_inv**3)*P0z + 3*(s_inv**2)*s*P1z + 3*s_inv*(s**2)*P2z + (s**3)*P3z
        else:
            s = (t - T_swing) / T_stance
            s_inv = 1.0 - s
            x = s_inv * P3x + s * P0x
            z = s_inv * P3z + s * P0z
            
        return x, z

    def timer_callback(self):
        current_time = time.time()
        dt = current_time - self.last_time
        self.last_time = current_time
        if dt > 0.05: dt = 0.05
        self.t_accumulated += dt
        
        # 1. Get exact desired X, Z position on the trajectory
        x_d, z_d = self.get_trajectory(self.t_accumulated)
        
        # 2. Find exact angles using exact Analytical IK
        q1, q2 = self.analytical_ik(x_d, z_d, knee_bend=-1)
        
        # 3. FIX COORDINATE MISMATCH
        # Your math thinks 0 is Forward (+X). URDF thinks 0 is Down (-Z).
        # We add 90 degrees (pi/2 radians) to the hip so RViz matches your math.
        rviz_hip = q1 + (math.pi / 2.0)
        rviz_knee = q2
        
        # 4. ENFORCE 180 DEGREE LIMITS
        # This forcefully stops RViz from letting the leg flip into the base link
        rviz_hip = max(-1.57, min(1.57, rviz_hip))
        rviz_knee = max(-3.14, min(3.14, rviz_knee))
        
        # Publish exact positions to RViz
        msg = JointState()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.name = ['hip_joint', 'knee_joint']
        msg.position = [rviz_hip, rviz_knee]
        self.publisher_.publish(msg)

def main(args=None):
    rclpy.init(args=args)
    node = TrajectoryLegController()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()

if __name__ == '__main__':
    main()