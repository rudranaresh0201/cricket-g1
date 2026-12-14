"""Step 2: GVHMR result -> G1 joint motion (no physics), saved and filmed next to the input video.
usage: python scripts/h2_retarget.py shot_a"""
import sys, pathlib, numpy as np, mujoco, imageio.v2 as imageio, cv2
from general_motion_retargeting import GeneralMotionRetargeting as GMR, ROBOT_XML_DICT
from general_motion_retargeting.utils.smpl import load_gvhmr_pred_file, get_gvhmr_data_offline_fast

ROOT = pathlib.Path(__file__).resolve().parents[1]
name = sys.argv[1]
src = ROOT / "step1" / name
data, body, out, height = load_gvhmr_pred_file(src / "hmr4d_results.pt", ROOT / "GMR/assets/body_models")
frames, fps = get_gvhmr_data_offline_fast(data, body, out, tgt_fps=30)
rt = GMR(actual_human_height=height, src_human="smplx", tgt_robot="unitree_g1", verbose=False)
q = np.array([rt.retarget(f) for f in frames])

m = mujoco.MjModel.from_xml_path(str(ROBOT_XML_DICT["unitree_g1"])); d = mujoco.MjData(m)
feet = [m.body(n).id for n in ("left_ankle_roll_link", "right_ankle_roll_link")]
def foot_heights():
    out = []
    for qp in q:
        d.qpos[:] = qp; mujoco.mj_forward(m, d)
        out.append([d.xpos[i][2] for i in feet])
    return np.array(out)
h = foot_heights()
q[:, 2] -= np.percentile(h.min(axis=1), 5) - 0.035      # put the stance foot on the floor
h = foot_heights()
lo, hi = m.jnt_range[1:, 0], m.jnt_range[1:, 1]
at_limit = ((q[:, 7:] < lo + 0.02) | (q[:, 7:] > hi - 0.02)).mean(axis=0)
vel = np.abs(np.diff(q[:, 7:], axis=0)).max(axis=0) * fps
names = [m.joint(i + 1).name for i in range(len(vel))]
print(f"{len(q)} frames at {fps} fps, your height estimate {height:.2f} m")
print(f"stance-foot height range {h.min(axis=1).min():.3f}..{h.min(axis=1).max():.3f} m (0.035 = on floor)")
print("fastest joints (rad/s):", [(names[i], round(float(vel[i]), 1)) for i in np.argsort(-vel)[:4]])
print("joints often at their limit:", [(names[i], f"{at_limit[i]:.0%}") for i in np.argsort(-at_limit)[:4] if at_limit[i] > 0.1])
np.savez(src / "g1_motion.npz", qpos=q, fps=fps)

# film from the same direction as the phone: compare body orientation in the world and in the camera
import torch
from scipy.spatial.transform import Rotation as R
pred = torch.load(src / "hmr4d_results.pt")
Rg = R.from_rotvec(pred["smpl_params_global"]["global_orient"][0].numpy()).as_matrix()
Rc = R.from_rotvec(pred["smpl_params_incam"]["global_orient"][0].numpy()).as_matrix()
yup_to_zup = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
fwd = yup_to_zup @ Rg @ Rc.T @ np.array([0.0, 0.0, 1.0])

# a bat in the right hand, out of the thumb side of the fist (placed by hand, not measured from video)
spec = mujoco.MjSpec.from_file(str(ROBOT_XML_DICT["unitree_g1"]))
bat = spec.body("right_wrist_yaw_link").add_body(name="bat", pos=[0.10, 0, 0])
bat.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[0.017, 0.10, 0], pos=[0, 0, 0.06], contype=0, conaffinity=0, mass=0, rgba=[0.1, 0.1, 0.1, 1])
bat.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.045, 0.018, 0.23], pos=[0, 0, 0.39], contype=0, conaffinity=0, mass=0, rgba=[1.0, 0.65, 0.1, 1])
m = spec.compile(); d = mujoco.MjData(m)
r = mujoco.Renderer(m, 480, 480)
cam = mujoco.MjvCamera(); cam.distance = 3.0
cam.azimuth = float(np.degrees(np.arctan2(fwd[1], fwd[0]))); cam.elevation = -8
cap = cv2.VideoCapture(str(src / "0_input_video.mp4"))
vid = []
for qp in q:
    d.qpos[:] = qp; mujoco.mj_forward(m, d)
    cam.lookat[:] = [q[:, 0].mean(), q[:, 1].mean(), 0.75]
    r.update_scene(d, cam); robot = r.render()
    ok, f = cap.read()
    if not ok: break
    f = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
    f = cv2.resize(f, (int(f.shape[1] * 480 / f.shape[0]) // 2 * 2, 480))
    vid.append(np.concatenate([f, robot], axis=1))
imageio.mimsave(src / "g1_side_by_side.mp4", vid, fps=30, macro_block_size=2)
print("wrote", src / "g1_side_by_side.mp4")
