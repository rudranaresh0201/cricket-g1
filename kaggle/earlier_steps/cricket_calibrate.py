"""Run the current policy once WITHOUT relying on the ball and record where its bat really goes;
write plan.json (impact frame, ball target, blade yaw) from the policy's own swing.
usage: python cricket_run.py cricket_calibrate <ckpt.pt> <out plan.json>"""
import json, math, os, sys
import numpy as np, torch
from dataclasses import asdict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
import cricket_task as ct

ck, out = sys.argv[1], sys.argv[2]
dev = "cuda:0" if torch.cuda.is_available() else "cpu"
cfg = load_env_cfg("Cricket-Tracking-G1", play=True)
cfg.commands["motion"].motion_file = os.environ["CRICKET_MOTION"]
cfg.scene.num_envs = 2
agent = load_rl_cfg("Cricket-Tracking-G1")
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=dev), clip_actions=agent.clip_actions)
runner = load_runner_cls("Cricket-Tracking-G1")(env, asdict(agent), device=dev)
runner.load(ck, load_cfg={"actor": True}, strict=True, map_location=dev)
pol = runner.get_inference_policy(device=dev)
u = env.unwrapped; rb = u.scene["robot"]; ib = rb.body_names.index("bat"); ip = rb.body_names.index("pelvis")
o = u.scene.env_origins[0]
T = u.command_manager.get_term("motion").motion.time_step_total
BP, BQ, PQ = [], [], []
obs = env.get_observations()
with torch.no_grad():
    for t in range(T):
        # state at the START of reference frame t is what the ball logic sees at ts=t
        BP.append((rb.data.body_link_pos_w[0, ib] - o).cpu().numpy().astype(np.float64))
        BQ.append(rb.data.body_link_quat_w[0, ib].cpu().numpy().astype(np.float64))
        PQ.append(rb.data.body_link_quat_w[0, ip].cpu().numpy().astype(np.float64))
        obs, *_ = env.step(pol(obs))
BP, BQ, PQ = np.array(BP), np.array(BQ), np.array(PQ)
R = ct._quat_to_mat(BQ)
S = BP + np.einsum("tij,j->ti", R, np.array([0, 0, ct.SWEET]))
FPS = ct.FPS
V = np.zeros_like(S); V[2:-2] = (S[4:] - S[:-4]) / (4.0 / FPS)
axis = R[:, :, 2]; elev = np.degrees(np.arcsin(np.clip(axis[:, 2], -1, 1))); speed = np.linalg.norm(V, axis=1)
ok = (np.abs(elev) < 22) & (S[:, 2] > 0.5) & (np.arange(T) > 60) & (np.abs(V[:, 2]) < 0.35 * np.maximum(speed, 1e-6))
k = int(np.where(ok, speed, 0.0).argmax())
fwd = ct._quat_to_mat(PQ[k])[:, 0].copy(); fwd[2] = 0; fwd /= np.linalg.norm(fwd)
a = axis[k]
perp = lambda x: (x - (x @ a) * a) / max(np.linalg.norm(x - (x @ a) * a), 1e-6)
vhat = V[k] / max(np.linalg.norm(V[k]), 1e-6)
n = perp(vhat) + perp(fwd)
if np.linalg.norm(n) < 0.3: n = perp(vhat)
n /= np.linalg.norm(n)
nl = R[k].T @ n
alpha = math.atan2(-nl[0], nl[1])
flight = int(round(ct.BALL_T * FPS))
plan = dict(k=k, tl=k - flight, T=flight / FPS, p_imp=S[k].tolist(), fwd=fwd.tolist(), n=n.tolist(), alpha=alpha,
            bat_speed=float(speed[k]), elev=float(elev[k]), frames=int(T), source="policy rollout")
for kk in range(80, 104, 2):
    print("tbl", kk, "speed", round(float(speed[kk]), 1), "vz_frac", round(float(V[kk, 2] / max(speed[kk], 1e-6)), 2), "elev", round(float(elev[kk])), "sweet", np.round(S[kk], 2).tolist(), flush=True)
json.dump(plan, open(out, "w"))
print("CALIBRATED", {x: (np.round(y, 3).tolist() if isinstance(y, list) else y) for x, y in plan.items()}, flush=True)
print("speed profile", np.round(speed[k - 6:k + 7], 1).tolist(), "sweet z", np.round(S[k - 6:k + 7:3, 2], 2).tolist(), flush=True)
