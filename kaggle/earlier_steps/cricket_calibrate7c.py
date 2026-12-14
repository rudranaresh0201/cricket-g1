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
# 7c: ball from the bowler, contact where the bat sweeps towards the leg side
SRC_H = float(os.environ.get("SRC_HEADING", "113"))   # deg, world: impact point -> bowler
TGT_H = float(os.environ.get("TGT_HEADING", "185"))   # deg, world: where the ball should go (square leg / midwicket)
hv = lambda h, z=0.0: np.array([math.cos(math.radians(h)), math.sin(math.radians(h)), z])
src = hv(SRC_H, 0.1); src /= np.linalg.norm(src)
tgt = hv(TGT_H)
flight_s = ct.BALL_T
vin_h = -src[:2] / np.linalg.norm(src[:2]) * ct.BALL_SPEED
E = float(os.environ.get("EST_E", "0.75"))
best = None
for kk in range(80, 111):
    if not (abs(elev[kk]) < 45 and speed[kk] > 2.5): continue
    a = axis[kk]
    vin = np.array([vin_h[0], vin_h[1], -1.5])                     # arriving, slightly falling
    u1 = np.cross(a, [0, 0, 1.0]); u1 /= np.linalg.norm(u1); u2 = np.cross(a, u1)
    for th in np.linspace(0, 2 * np.pi, 180, endpoint=False):
        n = math.cos(th) * u1 + math.sin(th) * u2                  # face normal, pointing back at the ball
        rel = vin - V[kk]
        if rel @ n > -2.0: continue                               # ball must actually run into this face
        vo = vin - (1 + E) * (rel @ n) * n
        sp = np.linalg.norm(vo); oh = math.degrees(math.atan2(vo[1], vo[0]))
        err = abs((oh - TGT_H + 180) % 360 - 180); up = vo[2] / sp
        score = err + 300 * max(0, up - 0.35) + 300 * max(0, -0.1 - up) + 40 * max(0, -(n @ src)) + 2 * abs(kk - 93)
        if best is None or score < best[0]: best = (score, kk, n, err, up, sp)
_, k, n, perr, pup, psp = best
print("PREDICTED k", k, "dir_err_deg", round(perr), "up", round(float(pup), 2), "exit_speed", round(float(psp), 1), flush=True)
fwd = ct._quat_to_mat(PQ[k])[:, 0].copy(); fwd[2] = 0; fwd /= np.linalg.norm(fwd)
nl = R[k].T @ n
alpha = math.atan2(-nl[0], nl[1])
flight = int(round(ct.BALL_T * FPS))
plan = dict(k=k, tl=k - flight, T=flight / FPS, p_imp=S[k].tolist(), fwd=fwd.tolist(), n=n.tolist(), alpha=alpha,
            bat_speed=float(speed[k]), elev=float(elev[k]), frames=int(T), source="policy rollout", src=src.tolist(), tgt=tgt.tolist())
json.dump(plan, open(out, "w"))
print("CALIBRATED", {x: (np.round(y, 3).tolist() if isinstance(y, list) else y) for x, y in plan.items()}, flush=True)
