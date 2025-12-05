#!/usr/bin/env python3
import numpy as np
import mujoco
import mujoco.viewer
import matplotlib.pyplot as plt

# ================= CONFIG ========================
XML_PATH = "arm_3dof_adhesion.xml"
DT = 0.002

KPX = np.diag([20, 20, 20])
KDX = np.diag([4, 4, 4])
LAMBDA = 0.4

HOVER_Z = 0.22
GRASP_Z = 0.07
ARC_Z = 0.40
UP_Z = HOVER_Z + 0.45

T_MOVE = 12.0
T_DESC = 10.0
T_ARC = 20.0
T_HOLD = 1.5

# ================================================


def get_ee_state(model, data, site_id, dof_idx):
    x = data.site_xpos[site_id].copy()

    Jp = np.zeros((3, model.nv))
    Jr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, Jp, Jr, site_id)

    Ja = Jp[:, dof_idx]
    qdot = data.qvel[dof_idx]
    xdot = Ja @ qdot
    return Ja, x, xdot


def task_space_control(model, data, site_id, dof_idx, x_des, v_des):
    Ja, x, xdot = get_ee_state(model, data, site_id, dof_idx)

    e = x_des - x
    e_dot = v_des - xdot
    f = KPX @ e + KDX @ e_dot

    JJ = Ja.T @ Ja + LAMBDA * np.eye(len(dof_idx))
    tau = np.linalg.inv(JJ) @ Ja.T @ f

    mujoco.mj_forward(model, data)
    bias = data.qfrc_bias[dof_idx]

    return tau + bias


class MinJerk:
    def __init__(self):
        self.t0 = 0
        self.T = 1
        self.p0 = np.zeros(3)
        self.p1 = np.zeros(3)

    def set(self, t0, p0, p1, T):
        self.t0 = t0
        self.T = max(T, 1e-3)
        self.p0 = np.array(p0)
        self.p1 = np.array(p1)

    def get(self, t):
        tau = np.clip((t - self.t0) / self.T, 0, 1)
        s = 10*tau**3 - 15*tau**4 + 6*tau**5
        sdot = (30*tau**2 - 60*tau**3 + 30*tau**4) / self.T
        pos = self.p0 + s * (self.p1 - self.p0)
        vel = sdot * (self.p1 - self.p0)
        return pos, vel, (tau >= 1)


def arc_mid(start, end, arc_z):
    m = 0.5 * (start + end)
    m[2] = arc_z
    return m


# ================ MAIN ==========================

def main():
    model = mujoco.MjModel.from_xml_path(XML_PATH)
    model.opt.timestep = DT
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)

    # Controlled DOFs
    joint_names = ["joint1_yaw", "joint2_yaw", "joint2_pitch",
                   "joint3_yaw", "joint3_pitch"]

    dof_idx = np.array([model.jnt_dofadr[model.joint(n).id] for n in joint_names])

    motor_idx = np.array([0, 1, 2, 3, 4])
    adhesion_idx = 5

    ee_id = model.site("ee_site").id
    obj_id = model.site("object_site").id
    place_id = model.site("place_site").id

    start_ee = data.site_xpos[ee_id].copy()
    box = data.site_xpos[obj_id].copy()
    target = data.site_xpos[place_id].copy()

    hover_green = box.copy(); hover_green[2] = HOVER_Z
    grasp_green = box.copy(); grasp_green[2] = GRASP_Z

    hover_yellow = target.copy(); hover_yellow[2] = HOVER_Z
    drop_yellow = target.copy();  drop_yellow[2] = GRASP_Z

    mid = arc_mid(hover_green, hover_yellow, ARC_Z)

    planner = MinJerk()
    planner.set(0, start_ee, hover_green, T_MOVE)

    state = "HOVER_GREEN"
    adhesion_cmd = 0

    # Logging arrays
    log_t = []
    log_x = []
    log_x_des = []
    log_err = []
    log_tau = []
    log_adh = []
    log_state = []

    state_map = {
        "HOVER_GREEN": 0,
        "DESCEND_GREEN": 1,
        "GRASP": 2,
        "LIFT_GREEN": 3,
        "MOVE_MID": 4,
        "MOVE_YELLOW_HOVER": 5,
        "DESCEND_YELLOW": 6,
        "DROP": 7,
        "LIFT_UP": 8,
        "STOP": 9
    }

    with mujoco.viewer.launch_passive(model, data) as viewer:

        while viewer.is_running():

            t = data.time
            x_des, v_des, done = planner.get(t)

            # ========== STATE MACHINE ==========
            if done:
                if state == "HOVER_GREEN":
                    state = "DESCEND_GREEN"
                    planner.set(t, x_des, grasp_green, T_DESC)

                elif state == "DESCEND_GREEN":
                    state = "GRASP"
                    adhesion_cmd = 1
                    planner.set(t, x_des, x_des, T_HOLD)

                elif state == "GRASP":
                    state = "LIFT_GREEN"
                    planner.set(t, x_des, hover_green, T_DESC)

                elif state == "LIFT_GREEN":
                    state = "MOVE_MID"
                    planner.set(t, x_des, mid, T_ARC/2)

                elif state == "MOVE_MID":
                    state = "MOVE_YELLOW_HOVER"
                    planner.set(t, x_des, hover_yellow, T_ARC/2)

                elif state == "MOVE_YELLOW_HOVER":
                    state = "DESCEND_YELLOW"
                    planner.set(t, x_des, drop_yellow, T_DESC)

                elif state == "DESCEND_YELLOW":
                    state = "DROP"
                    adhesion_cmd = 0
                    planner.set(t, x_des, x_des, T_HOLD)

                elif state == "DROP":
                    state = "LIFT_UP"
                    up = x_des.copy()
                    up[2] = UP_Z
                    planner.set(t, x_des, up, 4.0)

                elif state == "LIFT_UP":
                    if abs(data.site_xpos[ee_id][2] - UP_Z) < 0.03:
                        state = "STOP"

            # Stop condition
            if state == "STOP":
                break

            # Control
            tau_sel = task_space_control(model, data, ee_id, dof_idx, x_des, v_des)

            full = np.zeros(model.nu)
            full[motor_idx] = tau_sel
            full[adhesion_idx] = adhesion_cmd
            data.ctrl[:] = full

            # ======== LOGGING ========
            Ja, x_actual, xdot = get_ee_state(model, data, ee_id, dof_idx)

            log_t.append(t)
            log_x.append(x_actual.copy())
            log_x_des.append(x_des.copy())
            log_err.append(x_des - x_actual)
            log_tau.append(tau_sel.copy())
            log_adh.append(adhesion_cmd)
            log_state.append(state_map[state])

            mujoco.mj_step(model, data)
            viewer.sync()

    # ====================================================
    # ================ AFTER SIM → PLOTS =================
    # ====================================================

    log_x = np.array(log_x)
    log_t = np.array(log_t)
    log_err = np.array(log_err)
    log_tau = np.array(log_tau)
    log_adh = np.array(log_adh)
    log_state = np.array(log_state)

    # ---------- 3D trajectory ----------
    fig = plt.figure()
    ax = fig.add_subplot(111, projection='3d')
    ax.plot(log_x[:, 0], log_x[:, 1], log_x[:, 2], linewidth=2)

    max_range = np.array([log_x[:, 0].max() - log_x[:, 0].min(),
                          log_x[:, 1].max() - log_x[:, 1].min(),
                          log_x[:, 2].max() - log_x[:, 2].min()]).max() / 2.0

    mid_x = (log_x[:, 0].max() + log_x[:, 0].min()) * 0.5
    mid_y = (log_x[:, 1].max() + log_x[:, 1].min()) * 0.5
    mid_z = (log_x[:, 2].max() + log_x[:, 2].min()) * 0.5

    ax.set_xlim(mid_x - max_range, mid_x + max_range)
    ax.set_ylim(mid_y - max_range, mid_y + max_range)
    ax.set_zlim(mid_z - max_range, mid_z + max_range)

    ax.set_title("End-Effector 3D Trajectory", fontsize=14)
    ax.set_xlabel("X (m)")
    ax.set_ylabel("Y (m)")
    ax.set_zlabel("Z (m)")
    ax.view_init(elev=25, azim=-60)
    plt.tight_layout()
    plt.show()

    # ---------- XYZ vs time ----------
    plt.figure()
    plt.plot(log_t, log_x[:, 0], label='X')
    plt.plot(log_t, log_x[:, 1], label='Y')
    plt.plot(log_t, log_x[:, 2], label='Z')
    plt.legend()
    plt.title("End-Effector Position Over Time")
    plt.xlabel("Time (s)")
    plt.ylabel("Position (m)")
    plt.grid()
    plt.show()

    # ---------- Tracking error ----------
    plt.figure()
    plt.plot(log_t, np.linalg.norm(log_err, axis=1))
    plt.title("Tracking Error |x_des - x|")
    plt.xlabel("Time (s)")
    plt.ylabel("Error (m)")
    plt.grid()
    plt.show()

    # ---------- Joint Torques ----------
    plt.figure()
    for i in range(5):
        plt.plot(log_t, log_tau[:, i], label=f"Tau {i+1}")
    plt.legend()
    plt.title("Joint Torques Over Time")
    plt.xlabel("Time (s)")
    plt.ylabel("Torque (Nm)")
    plt.grid()
    plt.show()

    # ---------- Adhesion on/off ----------
    plt.figure()
    plt.step(log_t, log_adh, where='post')
    plt.title("Adhesion Command")
    plt.xlabel("Time (s)")
    plt.ylabel("0 = off, 1 = on")
    plt.ylim([-0.2, 1.2])
    plt.grid()
    plt.show()

    # ---------- State machine timeline ----------
    plt.figure()
    plt.step(log_t, log_state, where='post')
    plt.title("State Machine Timeline")
    plt.xlabel("Time (s)")
    plt.ylabel("State ID")
    plt.yticks(range(10))
    plt.grid()
    plt.show()


if __name__ == "__main__":
    main()
