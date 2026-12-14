"""Save the robot's shapes and the recorded motion for Blender. usage: dev/mjlab/.venv/bin/python show/cine/export.py"""
import json, pathlib, numpy as np, mujoco
H = pathlib.Path(__file__).resolve().parents[2]
m = mujoco.MjModel.from_binary_path(str(H / "show/run/model.mjb")); d = mujoco.MjData(m); z = np.load(H / "show/run/traj.npz")
name = lambda t, i: mujoco.mj_id2name(m, t, i) or ""
G = mujoco.mjtObj.mjOBJ_GEOM
geoms, out = [], {}
for g in range(m.ngeom):
    n = name(G, g)
    if not (m.geom_group[g] == 2 or n.endswith(("bat_handle", "bat_blade", "ball_geom"))):
        continue
    mat = m.geom_matid[g]
    info = {"g": g, "name": n, "body": name(mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[g]), "type": int(m.geom_type[g]),
            "size": m.geom_size[g].tolist(), "rgba": (m.mat_rgba[mat] if mat >= 0 else m.geom_rgba[g]).tolist()}
    if info["type"] == mujoco.mjtGeom.mjGEOM_MESH:
        i = m.geom_dataid[g]; a, k, fa, fk = m.mesh_vertadr[i], m.mesh_vertnum[i], m.mesh_faceadr[i], m.mesh_facenum[i]
        out[f"v{g}"], out[f"f{g}"] = m.mesh_vert[a:a + k].copy(), m.mesh_face[fa:fa + fk].copy()
    geoms.append(info)
ids = [i["g"] for i in geoms]
for s in ("pull", "straight", "cover"):
    q = z[s][:-3]                                                   # same trim as the current video
    pos, quat = np.zeros((len(q), len(ids), 3)), np.zeros((len(q), len(ids), 4))
    for t, qt in enumerate(q):
        d.qpos[:] = qt; mujoco.mj_forward(m, d)
        for k, g in enumerate(ids):
            pos[t, k] = d.geom_xpos[g]; mujoco.mju_mat2Quat(quat[t, k], d.geom_xmat[g])
    out[f"{s}_pos"], out[f"{s}_quat"], out[f"{s}_hit"] = pos, quat, z[s + "_hit"]
out["geoms"] = np.array(json.dumps(geoms))
np.savez(H / "show/cine/scene.npz", **out)
ball = [k for k, i in enumerate(geoms) if i["name"].endswith("ball_geom")][0]
for s in ("pull", "straight", "cover"):
    p, hit = out[f"{s}_pos"], int(z[s + "_hit"])
    print(s, "steps", len(p), "hit at", hit, "ball at hit", p[hit, ball].round(2), "in", ((p[hit - 2, ball] - p[hit - 7, ball]) * 10).round(1),
          "out", ((p[min(hit + 9, len(p) - 1), ball] - p[min(hit + 4, len(p) - 1), ball]) * 10).round(1), "robot at", p[0, 0, :2].round(2), "ball end", p[-1, ball].round(2))
print(sorted({(i["body"].split("/")[-1], tuple(np.round(i["rgba"], 2))) for i in geoms}, key=str)[:12])
