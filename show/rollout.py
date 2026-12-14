"""Replay the trained policy and save the motion. usage: python cricket_run8b.py <this module> <ckpt> <out dir>"""
import os, sys, numpy as np, torch, mujoco
from dataclasses import asdict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
import cricket_task8b as ct

ck, out = sys.argv[1], sys.argv[2]; per = 8
S = ct.shots()["shots"]; ns = len(S); N = per * ns
cfg = load_env_cfg("Cricket-Tracking-G1", play=True)
cfg.commands["motion"].motion_file = os.environ["CRICKET_MOTION"]; cfg.commands["motion"].debug_vis = False
cfg.scene.num_envs = N; cfg.seed = 1234
agent = load_rl_cfg("Cricket-Tracking-G1")
base = ManagerBasedRlEnv(cfg=cfg, device="cpu")
env = RslRlVecEnvWrapper(base, clip_actions=agent.clip_actions)
runner = load_runner_cls("Cricket-Tracking-G1")(env, asdict(agent), device="cpu")
runner.load(ck, load_cfg={"actor": True}, strict=True, map_location="cpu")
pol = runner.get_inference_policy(device="cpu")
u = env.unwrapped; cmd = u.command_manager.get_term("motion"); ball = u.scene["ball"]; sens = u.scene["bat_ball"]
obs = env.get_observations(); shot = cmd.clip().clone(); tgt = cmd.c_tgt[shot]
T = int((cmd.c_end - cmd.c_start).max()) - 1
q = []; alive = torch.ones(N, dtype=torch.bool); hit_t = torch.full((N,), -1); err = torch.full((N,), 180.0)
with torch.no_grad():
    for t in range(T):
        obs, _, dones, _ = env.step(pol(obs))
        alive &= ~(dones.bool() & (t < cmd.c_end[shot] - cmd.c_start[shot] - 2))
        h = (torch.norm(sens.data.force_history, dim=-1) > 0.5).any(-1).any(-1)
        hit_t = torch.where(h & (hit_t < 0) & alive, torch.tensor(t), hit_t)
        v = ball.data.root_link_lin_vel_w
        now = (hit_t >= 0) & (t == hit_t + 4)
        cos = (v[:, :2] * tgt).sum(-1) / v[:, :2].norm(dim=-1).clamp(min=1e-6)
        err = torch.where(now, torch.rad2deg(torch.arccos(cos.clamp(-1, 1))), err)
        q.append(u.sim.data.qpos.clone().numpy())
q = np.stack(q); os.makedirs(out, exist_ok=True)
mujoco.mj_saveModel(u.sim.mj_model, f"{out}/model.mjb")
save = {}
for i, s in enumerate(S):
    ids = [e for e in range(N) if int(shot[e]) == i]
    e = sorted(ids, key=lambda e: (not bool(alive[e]), int(hit_t[e]) < 0, abs(float(err[e]) - float(torch.median(err[ids])))))[0]   # a typical run, not the best
    length = int(cmd.c_end[i] - cmd.c_start[i]) - 1
    save[s["name"]] = q[:length, e]; save[s["name"] + "_hit"] = int(hit_t[e])
    print(f"{s['name']}: {sum(int(hit_t[x]) >= 0 for x in ids)}/{len(ids)} hit, shown run aim error {float(err[e]):.0f} deg (median {float(torch.median(err[ids])):.0f}), {length} steps")
np.savez(f"{out}/traj.npz", **save)
env.close()
