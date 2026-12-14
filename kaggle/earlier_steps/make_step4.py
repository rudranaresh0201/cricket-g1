"""Writes step4_train.ipynb: the full motion-tracking run, made for Kaggle 'Save & Run All'."""
import json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
CSV = (ROOT / "step1/shot_a/g1_motion.csv").read_text()
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "source": s, "outputs": [], "execution_count": None})
md("""# Step 4: teach the G1 the shot, with physics
**GPU T4, Internet on.** Do not run cells by hand: press **Save Version -> Save & Run All (Commit)**.
It then runs on Kaggle's side with your laptop closed. Expect several hours.""")
code("MOTION = '''" + CSV + "'''\nopen('/kaggle/working/shot_a.csv','w').write(MOTION)")
code("""# install outside /kaggle/working so the saved output stays small
!git clone -q https://github.com/mujocolab/mjlab /tmp/mjlab
!pip install -q uv
%cd /tmp/mjlab
!uv sync -q --extra cu126""")
code("""import os, shutil, subprocess
os.environ.update(WANDB_MODE="offline", MUJOCO_GL="egl")
os.chdir("/tmp/mjlab")
# the wandb upload at the end of this script fails offline AFTER the file is written
subprocess.run("uv run python -m mjlab.scripts.csv_to_npz --input-file /kaggle/working/shot_a.csv --output-name shot_a --input-fps 30 > /tmp/convert.log 2>&1", shell=True)
shutil.copy("/tmp/motion.npz", "/kaggle/working/shot_a.npz")""")
code("""import time, glob
ITERS = 8000
def train(envs):
    cmd = ("uv run train Mjlab-Tracking-Flat-Unitree-G1 --env.commands.motion.motion-file /kaggle/working/shot_a.npz "
           f"--env.scene.num-envs {envs} --agent.max-iterations {ITERS} --agent.logger tensorboard "
           "--agent.save-interval 500 --video True --video-interval 24000 > /kaggle/working/train.log 2>&1")
    t = time.time()
    code = subprocess.run(cmd, shell=True).returncode
    print(f"envs={envs} exit={code} after {(time.time()-t)/60:.0f} min")
    return code, time.time() - t
code_, secs = train(4096)
if code_ != 0 and secs < 900:          # failed at start (e.g. out of memory): try smaller
    !tail -20 /kaggle/working/train.log
    code_, secs = train(2048)
!tail -45 /kaggle/working/train.log""")
code("""run = sorted(glob.glob("/tmp/mjlab/logs/rsl_rl/g1_tracking/*"))[-1]
os.makedirs("/kaggle/working/result/videos", exist_ok=True)
ckpts = sorted(glob.glob(f"{run}/model_*.pt"), key=lambda p: int(p.split("_")[-1][:-3]))
shutil.copy(ckpts[-1], "/kaggle/working/result/")
for f in glob.glob(f"{run}/videos/train/*.mp4") : shutil.copy(f, "/kaggle/working/result/videos/")
for f in glob.glob(f"{run}/events.*") + glob.glob(f"{run}/params/*"): shutil.copy(f, "/kaggle/working/result/")
shutil.copy("/kaggle/working/shot_a.npz", "/kaggle/working/result/")
!grep -E "Mean episode length" /kaggle/working/train.log | awk 'NR%500==0' > /kaggle/working/result/trend.txt
!tail -c 20000 /kaggle/working/train.log > /kaggle/working/result/train_tail.log
%cd /kaggle/working
!zip -q -r step4_out.zip result && ls -lh step4_out.zip""")
nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 4}
(ROOT / "kaggle/step4_train.ipynb").write_text(json.dumps(nb, indent=1))
for c in cells:
    if c["cell_type"] == "code":
        compile("\n".join(l for l in c["source"].splitlines() if not l.lstrip().startswith(("!", "%"))), "cell", "exec")
print("ok")
