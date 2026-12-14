"""Writes push8b/step8b_shots.ipynb + its metadata, and dataset8b/ (start policy, motions, shot plans)."""
import base64, json, os, pathlib, shutil
USER = os.environ.get("KAGGLE_USERNAME", "your-kaggle-name")
ROOT = pathlib.Path(__file__).resolve().parents[1]
K = ROOT / "kaggle"
MJLAB = "447b0edb93844cc6ea25ff1a0aab8dd8ee173730"          # the version tested on the laptop
data = K / "dataset8b"; data.mkdir(exist_ok=True)
for src in (ROOT / "test8b/start8b.pt", K / "shots8b/multi.npz", K / "shots8b/shots.json"):
    shutil.copy(src, data / src.name)
(data / "dataset-metadata.json").write_text(json.dumps({"title": "cricket-g1-step8b", "id": f"{USER}/cricket-g1-step8b", "licenses": [{"name": "other"}]}))
FILES = {n: base64.b64encode((K / n).read_bytes()).decode() for n in ("cricket_task8b.py", "cricket_run8b.py", "eval8b.py", "train8b.py")}
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "source": s, "outputs": [], "execution_count": None})
md("""# Step 8b: one policy, three shots (pull, straight drive, cover drive)
Starts from the step-7d policy. Both hands on the bat. Scores for each shot are printed before training and after every block of 1000 iterations (about an hour each).
It stops by itself if a shot still mostly falls after block 2, or as soon as all three pass.

Needs: GPU T4, Internet ON, private dataset `cricket-g1-step8b`. **Save Version -> Save & Run All.** At most about 7 hours.

Pass marks, fixed before training: for each shot hit >= 90%, aim error <= 25 deg, body error <= 6 cm, bat >= 2.5 m/s, hand gap <= 3 cm, falls <= 5%.""")
code("""import base64, glob, json, os, shutil, subprocess, sys, time
find = lambda n: glob.glob(f"/kaggle/input/**/{n}", recursive=True)[0]
CK, MO, SH = find("start8b.pt"), find("multi.npz"), find("shots.json")
!git clone -q https://github.com/mujocolab/mjlab /tmp/mjlab
%cd /tmp/mjlab
!git checkout -q """ + MJLAB + """
!pip install -q uv
!uv sync -q --extra cu126
FILES = """ + json.dumps(FILES) + """
for n, d in FILES.items():
    open("/tmp/mjlab/" + n, "wb").write(base64.b64decode(d))
os.environ.update(MUJOCO_GL="egl", CRICKET_MOTION=MO, CRICKET_SHOTS=SH, WANDB_MODE="disabled")
os.makedirs("/kaggle/working/result", exist_ok=True)
shutil.copy(SH, "/kaggle/working/result/")
print("ok", CK, MO, SH)""")
code("""# 5-minute rehearsal of the whole loop with tiny settings. If this fails, nothing long is started.
r = subprocess.run("uv run python train8b.py --start " + CK + " --out /tmp/rehearsal --blocks 1 --iters 2 --envs 256 --per 8", shell=True)
assert r.returncode == 0, "rehearsal failed"
shutil.rmtree("/tmp/mjlab/logs", ignore_errors=True)
print("REHEARSAL OK")""")
code("""# the long run
r = subprocess.run("uv run python -u train8b.py --start " + CK + " --out /kaggle/working/result "
                   "--blocks 6 --iters 1000 --envs 4096 --per 128 --save 250 --hours 8 --gate 2", shell=True)
print("exit", r.returncode)""")
code("""%cd /kaggle/working
!cat result/scores.txt
!zip -q -r step8b_out.zip result && ls -lh step8b_out.zip""")
nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}}, "nbformat": 4, "nbformat_minor": 4}
P = K / "push8b"; P.mkdir(exist_ok=True)
(P / "step8b_shots.ipynb").write_text(json.dumps(nb, indent=1))
(P / "kernel-metadata.json").write_text(json.dumps({"id": f"{USER}/cricket-step8b-shots", "title": "cricket-step8b-shots", "code_file": "step8b_shots.ipynb",
    "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_internet": True,
    "dataset_sources": [f"{USER}/cricket-g1-step8b"], "competition_sources": [], "kernel_sources": []}))
for c in cells:
    if c["cell_type"] == "code":
        compile("\n".join(l for l in c["source"].splitlines() if not l.lstrip().startswith(("!", "%"))), "cell", "exec")
print("notebook", (P / "step8b_shots.ipynb").stat().st_size, "bytes; dataset", {f.name: f.stat().st_size for f in data.iterdir()})
