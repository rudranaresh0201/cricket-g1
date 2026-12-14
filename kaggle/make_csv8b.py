"""Three shots -> CSVs for mjlab: same stance heading for all, start at the origin, 0.5 s hold at both ends.
usage: .venv/bin/python kaggle/make_csv8b.py   (writes kaggle/shots8b/<shot>.csv)"""
import numpy as np, mujoco, pathlib
from scipy.spatial.transform import Rotation as R
from general_motion_retargeting import ROBOT_XML_DICT
ROOT = pathlib.Path(__file__).resolve().parents[1]
m = mujoco.MjModel.from_xml_path(str(ROBOT_XML_DICT['unitree_g1'])); d = mujoco.MjData(m); it = m.body('torso_link').id
def chest(q):
    d.qpos[:] = q; mujoco.mj_forward(m, d); x = d.xmat[it].reshape(3, 3)[:, 0]; return float(np.degrees(np.arctan2(x[1], x[0])))
ref = np.load(ROOT / 'step1/shot_a/g1_motion.npz')['qpos']
H0 = float(np.median([chest(q) for q in ref[:10]]))
(ROOT / 'kaggle/shots8b').mkdir(exist_ok=True)
for name, folder in (('pull', 'shot_a'), ('straight', 'straight'), ('cover', 'cover')):
    rolled = ROOT / f'kaggle/shots8b/{name}_roll.npz'               # made by fit8b.py
    Q = np.load(rolled if rolled.exists() else ROOT / f'kaggle/shots8b/{name}_fit.npz')['qpos'].copy()
    h = float(np.median([chest(q) for q in Q[:10]]))
    Z = R.from_euler('z', H0 - h, degrees=True)
    Q[:, :3] -= np.array([Q[0, 0], Q[0, 1], 0]); Q[:, :3] = Z.apply(Q[:, :3])
    Q[:, 3:7] = (Z * R.from_quat(Q[:, [4, 5, 6, 3]])).as_quat()[:, [3, 0, 1, 2]]
    P = np.concatenate([np.repeat(Q[:1], 15, 0), Q, np.repeat(Q[-1:], 15, 0)])
    csv = np.concatenate([P[:, :3], P[:, [4, 5, 6, 3]], P[:, 7:]], 1)
    np.savetxt(ROOT / f'kaggle/shots8b/{name}.csv', csv, delimiter=',', fmt='%.6f')
    print(f'{name}: {len(Q)} frames, stance heading {h:.0f} -> {H0:.0f} deg, root z {Q[:,2].min():.2f}-{Q[:,2].max():.2f}, root travel {np.ptp(Q[:,0]):.2f} x {np.ptp(Q[:,1]):.2f} m')
