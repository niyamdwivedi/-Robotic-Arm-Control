import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path("arm_3dof_adhesion.xml")
data = mujoco.MjData(model)

with mujoco.viewer.launch_passive(model, data):
    print("Viewer running... Just take a screenshot.")
    while True:
        pass
