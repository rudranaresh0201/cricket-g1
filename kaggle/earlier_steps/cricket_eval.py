"""Measure what the policy does with the ball. usage: python cricket_run.py cricket_eval <ckpt.pt> [num_envs] [steps]"""
import os, sys
import torch
from dataclasses import asdict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

ck = sys.argv[1]; N = int(sys.argv[2]) if len(sys.argv) > 2 else 16; STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else 150
dev = "cuda:0" if torch.cuda.is_available() else "cpu"
cfg = load_env_cfg("Cricket-Tracking-G1", play=True)
cfg.commands["motion"].motion_file = os.environ["CRICKET_MOTION"]
cfg.scene.num_envs = N
agent = load_rl_cfg("Cricket-Tracking-G1")
env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=dev), clip_actions=agent.clip_actions)
runner = (load_runner_cls("Cricket-Tracking-G1"))(env, asdict(agent), device=dev)
runner.load(ck, load_cfg={"actor": True}, strict=True, map_location=dev)
policy = runner.get_inference_policy(device=dev)
u = env.unwrapped
cmd = u.command_manager.get_term("motion")
ball = u.scene["ball"]; sens = u.scene["bat_ball"]
hit = torch.zeros(N, dtype=torch.bool, device=dev); fell = torch.zeros(N, dtype=torch.bool, device=dev)
maxsp = torch.zeros(N, device=dev); mind = torch.full((N,), 9.0, device=dev); out_sp = torch.zeros(N, device=dev)
obs = env.get_observations()
with torch.no_grad():
    for t in range(STEPS):
        obs, _, dones, _ = env.step(policy(obs))
        fell |= dones.bool()
        d = sens.data
        h = (torch.norm(d.force_history, dim=-1) > 0.5).any(-1).any(-1) if d.force_history is not None else d.found.squeeze(-1) > 0
        newhit = h & ~hit
        hit |= h
        sp = torch.norm(ball.data.root_link_lin_vel_w, dim=-1)
        out_sp = torch.where(newhit, sp, out_sp)
        maxsp = torch.maximum(maxsp, torch.where(hit, sp, torch.zeros_like(sp)))
        bl = u.scene["robot"].data.body_link_pos_w[:, u.scene["robot"].body_names.index("bat")] if "bat" in u.scene["robot"].body_names else None
        if bl is not None:
            mind = torch.minimum(mind, torch.norm(ball.data.root_link_pos_w - bl, dim=-1))
print(f"RESULT envs={N} steps={STEPS} hit={int(hit.sum())}/{N} fell={int(fell.sum())}/{N} "
      f"max_ball_speed_after_hit={maxsp.max():.1f} mean_exit_speed={(out_sp[hit].mean() if hit.any() else 0.0):.1f} "
      f"closest_ball_to_bat_origin={mind.mean():.2f}m", flush=True)
