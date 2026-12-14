"""Writes step1_gvhmr.ipynb: video -> 3D human motion with GVHMR on a Kaggle GPU."""
import json
cells = []
def md(s): cells.append({"cell_type": "markdown", "metadata": {}, "source": s})
def code(s): cells.append({"cell_type": "code", "metadata": {}, "source": s, "outputs": [], "execution_count": None})

md("""# Step 1: video -> your body in 3D (GVHMR)
Before running: **Accelerator = GPU T4**, **Internet = on**, and add your **private** dataset with `cricket_inputs.zip`.
Run cells one at a time. If one fails, copy the last ~30 lines of the error to Claude.""")

code("""# 1. inputs are there?
import glob, os
def find(name):
    hits = glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    assert hits, f"{name} not found in /kaggle/input: add the dataset"
    return hits[0]
SMPLX, SMPL, VIDEO = find("SMPLX_NEUTRAL.npz"), find("SMPL_NEUTRAL.pkl"), find("shot_a.mp4")
print(SMPLX, SMPL, VIDEO, sep="\\n")
!nvidia-smi -L""")

code("""# 2. code + a Python 3.10 environment (GVHMR needs 3.10) -- about 5-10 min
%cd /kaggle/working
!git clone -q https://github.com/zju3dv/GVHMR
!pip install -q uv gdown
!uv venv -q --seed -p 3.10 /kaggle/working/py310
PY = "/kaggle/working/py310/bin/python"
!{PY} -m pip install -q "setuptools<70" wheel numpy==1.23.5
!{PY} -m pip install -q --no-build-isolation chumpy
%cd /kaggle/working/GVHMR
!{PY} -m pip install -q -r requirements.txt
!{PY} -m pip install -q --no-deps -e .
!{PY} -c "import torch, pytorch3d; print(torch.__version__, torch.cuda.is_available(), pytorch3d.__version__)" """)

code("""# 3. model weights from the authors' Google Drive folder (several GB, on Kaggle's internet)
%cd /kaggle/working/GVHMR
!mkdir -p inputs/checkpoints/body_models/smplx inputs/checkpoints/body_models/smpl
!gdown -q --folder "https://drive.google.com/drive/folders/1eebJ13FUEXrKBawHpJroW0sNSxLjh9xD" -O /kaggle/working/ckpt_dl
import shutil
want = {"gvhmr_siga24_release.ckpt": "gvhmr", "epoch=10-step=25000.ckpt": "hmr2",
        "vitpose-h-multi-coco.pth": "vitpose", "yolov8x.pt": "yolo"}
for name, sub in want.items():
    hits = glob.glob(f"/kaggle/working/ckpt_dl/**/{name}", recursive=True)
    assert hits, f"missing {name}: Google Drive may have refused the download"
    os.makedirs(f"inputs/checkpoints/{sub}", exist_ok=True)
    shutil.move(hits[0], f"inputs/checkpoints/{sub}/{name}")
shutil.copy(SMPLX, "inputs/checkpoints/body_models/smplx/")
shutil.copy(SMPL, "inputs/checkpoints/body_models/smpl/")
!find inputs/checkpoints -type f -exec ls -lh {} +""")

code("""# 4. run it (-s = the camera did not move)
%cd /kaggle/working/GVHMR
!{PY} tools/demo/demo.py --video="{VIDEO}" -s""")

code("""# 5. pack the result -- download step1_out.zip from the Output tab and put it in Downloads
%cd /kaggle/working/GVHMR/outputs/demo
!ls -lh shot_a
!zip -q /kaggle/working/step1_out.zip shot_a/hmr4d_results.pt shot_a/*.mp4
!ls -lh /kaggle/working/step1_out.zip""")

nb = {"cells": cells, "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"}},
      "nbformat": 4, "nbformat_minor": 4}
json.dump(nb, open("step1_gvhmr.ipynb", "w"), indent=1)
