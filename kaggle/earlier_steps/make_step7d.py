"""Writes step7d_ball.ipynb: bat + ball. Resumes from the step-6 policy (input widened for the ball), trains with the ball, evaluates before/after."""
import base64, json, pathlib
ROOT = pathlib.Path(__file__).resolve().parents[1]
K = ROOT / "kaggle"
b64 = lambda name: base64.b64encode((K / name).read_bytes()).decode()
FILES = {n: b64(n) for n in ("cricket_task.py", "cricket_run.py", "cricket_eval.py", "cricket_eval2.py", "plan_pull7d.json")}
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "source": s, "outputs": [], "execution_count": None})
md("""# Step 7d: aim the pull without losing the swing
Ball comes from the bowler's side, contact later in the swing, ball rewards only for a real swing, both hands tracked. Starts from the step-7b policy.
GPU T4, Internet ON, private dataset `cricket-g1-step7b-policy`. Save Version -> Save & Run All. About 2.5 hours.""")
code("""import base64, glob, os, shutil, subprocess, time
find = lambda n: glob.glob(f"/kaggle/input/**/{n}", recursive=True)[0]
CK, MO = find("model_ball_init.pt"), find("shot_a.npz")
!git clone -q https://github.com/mujocolab/mjlab /tmp/mjlab
!pip install -q uv
%cd /tmp/mjlab
!uv sync -q --extra cu126
FILES = """ + json.dumps(FILES) + """
for n, d in FILES.items():
    open("/tmp/mjlab/" + n, "wb").write(base64.b64decode(d))
RUN = "/tmp/mjlab/logs/rsl_rl/g1_tracking/2026-12-12_00-00-00"
os.makedirs(RUN, exist_ok=True); shutil.copy(CK, RUN + "/model_ball_init.pt")
os.environ.update(MUJOCO_GL="egl", CRICKET_MOTION=MO, CRICKET_PLAN="/tmp/mjlab/plan_pull7d.json", WANDB_MODE="disabled")
os.makedirs("/kaggle/working/result/videos", exist_ok=True)
print("ok", CK, MO)""")
code("""# BEFORE training: how often does the step-6 robot hit the ball (same swing, no ball training yet)?
!uv run python cricket_run.py cricket_eval2 {RUN}/model_ball_init.pt 256 150 2>&1 | grep -E "CRICKET|RESULT|Error|Traceback" | tee /kaggle/working/result/eval_before.txt""")
code("""cmd = (f"timeout 9000 uv run python cricket_run.py mjlab.scripts.train Cricket-Tracking-G1 --env.commands.motion.motion-file {MO} "
       "--env.scene.num-envs 4096 --agent.max-iterations 2000 --agent.logger tensorboard --agent.save-interval 250 "
       "--agent.resume True --agent.load-run 2026-12-12_00-00-00 --agent.load-checkpoint model_ball_init.pt "
       "--video True --video-interval 24000 > /kaggle/working/train.log 2>&1")
t = time.time(); rc = subprocess.run(cmd, shell=True).returncode
print("exit", rc, f"{(time.time()-t)/60:.0f} min")
!grep -c "CRICKET TASK REGISTERED" /kaggle/working/train.log
!tail -25 /kaggle/working/train.log""")
code("""runs = sorted(glob.glob("/tmp/mjlab/logs/rsl_rl/g1_tracking/*"))
new = [r for r in runs if "2026-12-12_00-00-00" not in r][-1]
ck = sorted(glob.glob(new + "/model_*.pt"), key=lambda p: int(p.split("_")[-1][:-3]))[-1]
shutil.copy(ck, "/kaggle/working/result/")
for f in glob.glob(new + "/videos/train/*.mp4"): shutil.copy(f, "/kaggle/working/result/videos/")
!grep -E "Mean reward:|Mean episode length" /kaggle/working/train.log | paste - - | awk 'NR<=3 || NR%100==0' > /kaggle/working/result/trend.txt
!grep "Episode_Reward/ball_contact" /kaggle/working/train.log | awk 'NR<=3 || NR%100==0' >> /kaggle/working/result/trend.txt
!grep "Episode_Reward/ball_exit_speed" /kaggle/working/train.log | awk 'NR<=3 || NR%100==0' >> /kaggle/working/result/trend.txt
!cat /kaggle/working/result/trend.txt
!grep "Episode_Reward/ball_direction" /kaggle/working/train.log | awk 'NR<=3 || NR%100==0' >> /kaggle/working/result/trend.txt
!grep "Episode_Reward/hands_track" /kaggle/working/train.log | awk 'NR<=3 || NR%100==0' >> /kaggle/working/result/trend.txt
!tail -c 20000 /kaggle/working/train.log > /kaggle/working/result/train_tail.log
shutil.copy(ck, "/tmp/ck_ball.pt"); print(ck)""")
code("""# AFTER training: hit rate and ball exit speed
!uv run python cricket_run.py cricket_eval2 /tmp/ck_ball.pt 256 150 2>&1 | grep -E "RESULT|Error|Traceback" | tee /kaggle/working/result/eval_after.txt""")
code("""# one robot, big video. 'timeout' because the viewer would otherwise run forever
!timeout 300 uv run python cricket_run.py mjlab.scripts.play Cricket-Tracking-G1 --checkpoint-file /tmp/ck_ball.pt --motion-file {MO} --num-envs 1 --video True --video-length 220 --video-height 720 --video-width 960 --viewer viser 2>&1 | tail -5
for f in glob.glob("/tmp/**/videos/play/*.mp4", recursive=True): shutil.copy(f, "/kaggle/working/result/ball_play.mp4")
%cd /kaggle/working
!zip -q -r step7d_out.zip result && ls -lh step7d_out.zip""")
nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 4}
(K / "step7d_ball.ipynb").write_text(json.dumps(nb, indent=1))
for c in cells:
    if c["cell_type"] == "code":
        src = "\n".join(l for l in c["source"].splitlines() if not l.lstrip().startswith(("!", "%")))
        compile(src, "cell", "exec")
print("ok", (K / "step7d_ball.ipynb").stat().st_size)
