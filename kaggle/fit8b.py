"""Fit the arms to the video's bat direction with BOTH hands on the handle and NO body parts inside each other.
Uses the same collision shapes as the training simulation. Run with mjlab's python:
  python fit8b.py            -> shots8b/<shot>_fit.npz (30 fps qpos)
  python fit8b.py roll       -> re-fit with the wrist roll from shots8b/calib.json -> <shot>_roll.npz"""
import sys, json, math, pathlib
import numpy as np, mujoco
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation as Rot

K = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(K))
import calib8b as C
P = C.Player(); m, d, ct = P.m, P.d, P.ct
ROLL = len(sys.argv) > 1 and sys.argv[1] == "roll"
BAT, PALM, GRIP = np.array(ct.BAT_POS), np.array(ct.PALM), np.array(ct.BAT_POS) + [0, 0, ct.GRIP_Z]
ir, il = m.body("robot/right_wrist_yaw_link").id, m.body("robot/left_wrist_yaw_link").id
hinge = [i for i in range(m.njnt) if m.joint(i).name.startswith("robot/") and m.jnt_type[i] == mujoco.mjtJoint.mjJNT_HINGE]
arm = [n for n, i in enumerate(hinge) if any(w in m.joint(i).name for w in ("shoulder", "elbow", "wrist"))]
dof = [m.jnt_dofadr[hinge[n]] for n in arm]; lo, hi = m.jnt_range[[hinge[n] for n in arm]].T
gname = lambda g: m.geom(g).name or ""
armg = {g for g in range(m.ngeom) if gname(g).startswith("robot/") and any(w in gname(g) for w in ("shoulder", "elbow", "wrist", "hand"))}
blade = m.geom("robot/bat_blade").id
m.geom_contype[blade] = m.geom_conaffinity[blade] = 1          # while fitting, the bat must stay out of the body too
MARGIN = 0.012
for g in armg | {blade}:
    m.geom_margin[g] = MARGIN
Qr = P.rq

def forward(qp):
    d.qpos[Qr:Qr + 7] = qp[:7]; d.qpos[P.jq] = qp[7:]; d.qpos[P.bq:P.bq + 7] = [5, 5, 1, 1, 0, 0, 0]
    mujoco.mj_forward(m, d)

def hits():
    """contacts that involve an arm or the bat and another part of the robot"""
    for c in range(d.ncon):
        con = d.contact[c]; g1, g2 = int(con.geom1), int(con.geom2)
        if not (g1 in armg or g2 in armg or blade in (g1, g2)): continue
        if not (gname(g1).startswith("robot/") and gname(g2).startswith("robot/")): continue
        yield con, g1, g2

def solve(qref, start, T, p0, prev, roll_target=None, iters=50):
    qp = qref.copy(); q = start.copy()
    for _ in range(iters):
        qp[7:][arm] = q; forward(qp)
        Rr = d.xmat[ir].reshape(3, 3); pr = d.xpos[ir]; grip = pr + Rr @ GRIP; palm = d.xpos[il] + d.xmat[il].reshape(3, 3) @ PALM
        jg = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jg, None, grip, ir)
        jl = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jl, None, palm, il)
        jp = np.zeros((3, m.nv)); jr = np.zeros((3, m.nv)); mujoco.mj_jac(m, d, jp, jr, pr, ir)
        A = [(jl - jg)[:, dof] / 0.02]; b = [(grip - palm) / 0.02]
        if roll_target is None:                                  # point the bat where it pointed in the video
            z = Rr[:, 2]; ax = np.cross(z, T); s = np.linalg.norm(ax); ang = math.atan2(s, z @ T)
            ax = ax / s if s > 1e-6 else Rr[:, 0]
            A.append((np.eye(3) - np.outer(z, z)) @ jr[:, dof] / 0.20); b.append(ang * ax / 0.20)
            A.append(jp[:, dof] / 0.20); b.append((p0 - pr) / 0.20)
        else:                                                    # keep bat where it is, turn its face
            pt, Rt = roll_target
            A.append(jr[:, dof] / 0.25); b.append(Rot.from_matrix(Rt @ Rr.T).as_rotvec() / 0.25)
            A.append(jp[:, dof] / 0.04); b.append((pt - pr) / 0.04)
        for con, g1, g2 in hits():
            n = con.frame[:3].copy(); j1 = np.zeros((3, m.nv)); j2 = np.zeros((3, m.nv))
            mujoco.mj_jac(m, d, j1, None, con.pos, m.geom_bodyid[g1]); mujoco.mj_jac(m, d, j2, None, con.pos, m.geom_bodyid[g2])
            A.append((n @ (j2 - j1))[None, dof] / 0.008); b.append(np.array([(MARGIN * 0.8 - con.dist) / 0.008]))
        A.append(0.25 * np.eye(len(arm))); b.append(0.25 * (qref[7:][arm] - q))
        if prev is not None:
            A.append(0.8 * np.eye(len(arm))); b.append(0.8 * (prev - q))
        A, b = np.vstack(A), np.concatenate(b)
        q = np.clip(q + np.clip(np.linalg.solve(A.T @ A + 0.5 * np.eye(len(arm)), A.T @ b), -0.12, 0.12), lo, hi)
    qp[7:][arm] = q; forward(qp)
    Rr = d.xmat[ir].reshape(3, 3); pr = d.xpos[ir]
    e_h = np.linalg.norm(pr + Rr @ GRIP - d.xpos[il] - d.xmat[il].reshape(3, 3) @ PALM)
    e_a = math.degrees(math.acos(np.clip(Rr[:, 2] @ T, -1, 1))) if roll_target is None else \
        math.degrees(np.linalg.norm(Rot.from_matrix(roll_target[1] @ Rr.T).as_rotvec()))
    pen = max([0.0] + [-c.dist for c, _, _ in hits()])
    return dict(q=q, h=e_h, a=e_a, pen=pen, cost=e_a / 15 + e_h / 0.02 + pen / 0.01)

def report(name, res, new, fps):
    h, a, p = (100 * np.array([r["h"] for r in res]), np.array([r["a"] for r in res]), 100 * np.array([r["pen"] for r in res]))
    vel = np.abs(np.diff(new[:, 7:][:, arm], axis=0)).max(1) * fps
    print(f"{name}: bat angle off median {np.median(a):.0f} max {a.max():.0f} deg; left hand off handle median {np.median(h):.1f} max {h.max():.1f} cm; "
          f"deepest overlap median {np.median(p):.1f} max {p.max():.1f} cm; arm speed 95th {np.percentile(vel, 95):.0f} max {vel.max():.0f} rad/s", flush=True)

rng = np.random.default_rng(0)
FOLDER = dict(pull="shot_a", straight="straight", cover="cover")
calib = json.load(open(C.SH / "calib.json")) if ROLL else None
for name, folder in FOLDER.items():
    if not ROLL:
        z = np.load(K.parent / f"step1/{folder}/g1_motion.npz"); Q = z["qpos"]; fps = float(z["fps"])
        T = np.load(K.parent / f"step1/{folder}/batdir.npy"); n = min(len(Q), len(T))
        T = gaussian_filter1d(T[:n], 1.0, axis=0); T /= np.linalg.norm(T, axis=1, keepdims=True)
        new = Q[:n].copy(); prev = None; res = []
        for t in range(n):
            forward(Q[t]); p0 = d.xpos[ir].copy(); ref = Q[t][7:][arm]
            if prev is None:
                cands = [solve(Q[t], s, T[t], p0, None, iters=120) for s in [ref] + [rng.uniform(lo, hi) for _ in range(30)]]
                best = min(cands, key=lambda r: r["cost"] + 0.3 * np.abs(r["q"] - ref).mean())
            else:
                best = solve(Q[t], prev, T[t], p0, prev)
                if best["cost"] > 1.5:                           # stuck: try other starts, but pay for jumping
                    cands = [solve(Q[t], s, T[t], p0, None) for s in [ref] + [np.clip(prev + rng.normal(0, .5, len(arm)), lo, hi) for _ in range(5)]]
                    best = min([best] + cands, key=lambda r: r["cost"] + 2.0 * np.abs(r["q"] - prev).max())
            prev = best["q"]; new[t][7:][arm] = prev; res.append(best)
        new[1:-1, 7:][:, arm] = 0.25 * new[:-2, 7:][:, arm] + 0.5 * new[1:-1, 7:][:, arm] + 0.25 * new[2:, 7:][:, arm]
        np.savez(C.SH / f"{name}_fit.npz", qpos=new, fps=z["fps"])
        (C.SH / f"{name}_roll.npz").unlink(missing_ok=True)
        report(name, res, new, fps)
    else:
        roll = calib["shots"][name]["roll"]
        if abs(roll) < math.radians(5): continue
        z = np.load(C.SH / f"{name}_fit.npz"); Q = z["qpos"]; fps = float(z["fps"])
        kf = calib["shots"][name]["k"] / 50 * fps - 15
        new = Q.copy(); prev = None; res = []
        for t in range(len(Q)):
            x = np.clip((abs(t - kf) - 4) / 18, 0, 1); w = 0.5 * (1 + math.cos(math.pi * x))
            if w < 1e-3: prev = None; continue
            forward(Q[t]); Rr = d.xmat[ir].reshape(3, 3).copy(); o = d.xpos[ir] + Rr @ BAT
            Rt = Rr @ Rot.from_euler("z", roll * w).as_matrix()
            ref = Q[t][7:][arm]
            start = ref if prev is None else np.clip(ref + prev - Q[t - 1][7:][arm], lo, hi)
            best = solve(Q[t], start, Rr[:, 2], None, None, roll_target=(o - Rt @ BAT, Rt))
            prev = best["q"]; new[t][7:][arm] = prev
            if abs(t - kf) <= 4: res.append(best)
        np.savez(C.SH / f"{name}_roll.npz", qpos=new, fps=z["fps"])
        print(f"roll {math.degrees(roll):.0f} deg", end="  ")
        report(name, res, new, fps)
