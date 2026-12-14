"""Writes step3_smoketest.ipynb (motion embedded): short mjlab tracking run to measure speed on a T4."""
import json, pathlib, io, numpy as np
ROOT = pathlib.Path(__file__).resolve().parents[1]
d = np.load(ROOT / "step1/shot_a/g1_motion.npz")
q, fps = d["qpos"], int(d["fps"])
assert q.shape[1] == 36
q = np.concatenate([np.repeat(q[:1], 15, 0), q, np.repeat(q[-1:], 15, 0)])      # hold 0.5 s at both ends
rows = np.concatenate([q[:, :3], q[:, [4, 5, 6, 3]], q[:, 7:]], axis=1)          # quat wxyz -> xyzw
buf = io.StringIO(); np.savetxt(buf, rows, delimiter=",", fmt="%.6f"); CSV = buf.getvalue()
(ROOT / "step1/shot_a/g1_motion.csv").write_text(CSV)

cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "source": s, "outputs": [], "execution_count": None})
md("""# Step 3: does humanoid training fit a Kaggle T4?
**Accelerator = GPU T4, Internet = on.** No dataset needed: your motion is inside cell 1.
This is a short test run, not real training: the robot will still fall at the end of it.""")
code("MOTION = '''" + CSV + "'''\nopen('/kaggle/working/shot_a.csv','w').write(MOTION)\nprint(len(MOTION.splitlines()), 'frames')\n!nvidia-smi -L")
code("""# 2. install mjlab (humanoid RL on GPU) -- about 5 min
%cd /kaggle/working
!git clone -q https://github.com/mujocolab/mjlab
!pip install -q uv
%cd /kaggle/working/mjlab
!uv sync -q --extra cu126
!uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available()); print((torch.ones(8,device='cuda')*2).sum())" """)
code("""# 3. motion -> training format. A W&B message or error at the END is fine if the file gets copied.
import os
os.environ.update(WANDB_MODE="offline", MUJOCO_GL="egl")
%cd /kaggle/working/mjlab
!uv run python -m mjlab.scripts.csv_to_npz --input-file /kaggle/working/shot_a.csv --output-name shot_a --input-fps 30
!cp /tmp/motion.npz /kaggle/working/shot_a.npz && ls -l /kaggle/working/shot_a.npz""")
code("""# 4. short training run: 150 iterations, timed
import time
t = time.time()
!uv run train Mjlab-Tracking-Flat-Unitree-G1 --env.commands.motion.motion-file /kaggle/working/shot_a.npz --env.scene.num-envs 2048 --agent.max-iterations 150 --agent.logger tensorboard --video True --video-interval 1200 > /kaggle/working/train.log 2>&1
print(f"took {(time.time()-t)/60:.1f} min")
!tail -45 /kaggle/working/train.log
!nvidia-smi --query-gpu=memory.used,memory.total --format=csv""")
code("""# 5. pack: download step3_out.zip from the Output tab
%cd /kaggle/working
!zip -q -r step3_out.zip train.log shot_a.npz mjlab/logs -i 'train.log' 'shot_a.npz' '*.mp4' '*/model_*.pt' '*.yaml' '*tfevents*'
!ls -lh step3_out.zip""")
nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 4}
(ROOT / "kaggle/step3_smoketest.ipynb").write_text(json.dumps(nb, indent=1))
print(len(rows), "frames,", rows.shape[1], "columns")
