#!/usr/bin/env python3
"""
run_arm_control_3dof.py

3-DOF planar arm control "assignment":

1) Model:
   - 3 revolute joints (joint1, joint2, joint3) rotating about +z.
   - Planar XY motion, link lengths taken from arm_3dof.xml:
       L1 = 0.25, L2 = 0.25, L3 = 0.20.

2) Control Objective:
   - Make the end-effector follow a circular trajectory in the XY plane:
       x_d(t) = x_center + R * cos(omega * t)
       y_d(t) = y_center + R * sin(omega * t)

3) Controller:
   - Task-space PD (Jacobian-based):
       e = [x_d - x;  y_d - y]
       v_d = Kp * e - Kd * (J * qdot)   (simple damping)
       qdot_cmd = J^+ * v_d            (Jacobian pseudoinverse)
       q_cmd(t+dt) = q(t) + qdot_cmd * dt
   - Use MuJoCo position actuators to track q_cmd.

4) What you can study / modify for assignment:
   - Implement PID in joint space instead of just integrating qdot_cmd.
   - Change Kp, Kd, trajectory, and see overshoot / steady-state error.
   - Examine Jacobian singularities and how regularization affects control.
"""

import os
import time
import math
import numpy as np
import mujoco
from mujoco import viewer

# ---------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------
XML_PATH = os.path.join(os.path.dirname(__file__), "arm_3dof.xml")


# ---------------------------------------------------------------------
# Robot Parameters (must match your XML link lengths)
# ---------------------------------------------------------------------
L1 = 0.25
L2 = 0.25
L3 = 0.20


# ---------------------------------------------------------------------
# Kinematics: Forward and Jacobian for 3R planar arm
# ---------------------------------------------------------------------
def fk_3r_planar(q):
    """
    Forward kinematics for 3R planar arm.
    q: [q1, q2, q3] (radians)
    Returns:
        x, y (end-effector position in plane)
    """
    q1, q2, q3 = q
    c1 = math.cos(q1)
    s1 = math.sin(q1)
    c12 = math.cos(q1 + q2)
    s12 = math.sin(q1 + q2)
    c123 = math.cos(q1 + q2 + q3)
    s123 = math.sin(q1 + q2 + q3)

    x = L1 * c1 + L2 * c12 + L3 * c123
    y = L1 * s1 + L2 * s12 + L3 * s123
    return np.array([x, y])


def jacobian_3r_planar(q):
    """
    Analytical Jacobian J(q) for 3R planar arm.
    J is 2x3 mapping joint velocities to end-effector linear velocity:
        [ xdot ]   [J11 J12 J13] [q1dot]
        [ ydot ] = [J21 J22 J23] [q2dot]
                                 [q3dot]
    """
    q1, q2, q3 = q
    c1 = math.cos(q1)
    s1 = math.sin(q1)
    c12 = math.cos(q1 + q2)
    s12 = math.sin(q1 + q2)
    c123 = math.cos(q1 + q2 + q3)
    s123 = math.sin(q1 + q2 + q3)

    # d/dq (x)
    J11 = -L1 * s1 - L2 * s12 - L3 * s123
    J12 = -L2 * s12 - L3 * s123
    J13 = -L3 * s123

    # d/dq (y)
    J21 = L1 * c1 + L2 * c12 + L3 * c123
    J22 = L2 * c12 + L3 * c123
    J23 = L3 * c123

    J = np.array([[J11, J12, J13],
                  [J21, J22, J23]])
    return J


# ---------------------------------------------------------------------
# Desired EE Trajectory (Circle in XY)
# ---------------------------------------------------------------------
def desired_ee_trajectory(t):
    """
    Time-parametrized desired end-effector position (x_d, y_d).
    Here: a circle centered somewhere in front of the base.

    You can tweak:
      center_x, center_y, radius R, angular speed omega.
    """
    center_x = 0.45
    center_y = 0.0
    R = 0.10
    omega = 0.25 * 2.0 * math.pi  # 0.25 Hz

    x_d = center_x + R * math.cos(omega * t)
    y_d = center_y + R * math.sin(omega * t)
    return np.array([x_d, y_d])


# ---------------------------------------------------------------------
# Main control loop
# ---------------------------------------------------------------------
def main():
    # Load model
    if not os.path.exists(XML_PATH):
        raise FileNotFoundError(f"Could not find {XML_PATH}")
    print(f"Loading model: {XML_PATH}")
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    data = mujoco.MjData(model)

    # Sanity: timestep from model
    dt = model.opt.timestep
    print(f"Simulation timestep dt = {dt}")

    # Control gains (tune these)
    Kp_task = 5.0   # task-space proportional gain
    Kd_task = 2.0   # damping in task-space (via J*qdot)
    # Regularization for pseudo-inverse (to avoid singularities)
    reg_lambda = 1e-4

    # Initialize controller state
    # We'll maintain a "desired joint position" vector q_cmd, starting at initial q
    q_cmd = np.copy(data.qpos[0:3])

    # For optional logging / terminal print
    last_print_t = 0.0
    print_interval = 0.5  # seconds

    # Launch viewer
    with viewer.launch_passive(model, data) as v:
        print("3-DOF planar arm control sim running… Close viewer to stop.")

        while v.is_running():
            t = data.time

            # -------- 1) Read current joint states --------
            # Assuming no freejoint: qpos[0:3] = joint1..3, qvel[0:3] = joint velocities
            q = np.array(data.qpos[0:3])
            qdot = np.array(data.qvel[0:3])

            # -------- 2) Desired EE position from trajectory --------
            x_d = desired_ee_trajectory(t)  # [x_d, y_d]

            # -------- 3) Current EE position from FK --------
            x = fk_3r_planar(q)  # [x, y]

            # -------- 4) Task-space error and desired EE velocity --------
            e = x_d - x  # position error in task space
            # Approximate EE velocity from joint velocities and J(q)
            J = jacobian_3r_planar(q)
            xdot = J @ qdot

            # Task-space PD: v_d = Kp * e - Kd * xdot
            v_d = Kp_task * e - Kd_task * xdot  # desired EE velocity (2D)

            # -------- 5) Joint velocity command from Jacobian pseudoinverse --------
            # J is 2x3, so we compute J^+ = J^T (J J^T + λI)^-1  (damped least-squares)
            JJt = J @ J.T + reg_lambda * np.eye(2)
            J_pinv = J.T @ np.linalg.inv(JJt)  # 3x2

            qdot_cmd = J_pinv @ v_d  # 3x1

            # -------- 6) Integrate to get new desired joint positions --------
            q_cmd = q + qdot_cmd * dt

            # Optional: clip joint commands within actuator ctrlrange (roughly -pi..pi)
            q_cmd = np.clip(q_cmd, -3.14, 3.14)

            # -------- 7) Feed desired joint positions to position actuators --------
            # Assuming actuator order: act_joint1, act_joint2, act_joint3
            data.ctrl[0] = float(q_cmd[0])
            data.ctrl[1] = float(q_cmd[1])
            data.ctrl[2] = float(q_cmd[2])

            # -------- 8) Step the simulation --------
            mujoco.mj_step(model, data)

            # -------- 9) Periodic logging --------
            if t - last_print_t > print_interval:
                ee_err_norm = np.linalg.norm(e)
                print(
                    f"t={t:5.2f}s | "
                    f"q=[{q[0]:+.2f}, {q[1]:+.2f}, {q[2]:+.2f}] rad | "
                    f"x=[{x[0]:+.3f}, {x[1]:+.3f}] m | "
                    f"x_d=[{x_d[0]:+.3f}, {x_d[1]:+.3f}] m | "
                    f"|e|={ee_err_norm:.4f}"
                )
                last_print_t = t

            # -------- 10) Viewer sync + tiny sleep --------
            v.sync()
            time.sleep(0.001)


if __name__ == "__main__":
    main()
