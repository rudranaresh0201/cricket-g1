"""Edit only the arms in a motion file so both hands are on the bat handle.
Left palm goes to the handle; the right wrist may move a little but the bat keeps pointing the same way."""
import numpy as np, mujoco, sys
sys.path.insert(0,'dev/mjlab/src')
from mjlab.asset_zoo.robots.unitree_g1 import g1_constants as g1c
BAT=np.array([0.10,0,0]); PALM=np.array([0.10,0,0])
GRIP_Z=float(sys.argv[1]) if len(sys.argv)>1 else -0.05     # along the handle from the right hand; - = top hand
W_RP=float(sys.argv[2]) if len(sys.argv)>2 else 0.15; W_RR=float(sys.argv[3]) if len(sys.argv)>3 else 0.15
m=g1c.get_spec().compile(); D=mujoco.MjData(m)
d=np.load('kaggle_upload5/shot_a.npz')
bid=lambda n: mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,n)
ip,ir,il=bid('pelvis'),bid('right_wrist_yaw_link'),bid('left_wrist_yaw_link')
J=[mujoco.mj_id2name(m,mujoco.mjtObj.mjOBJ_JOINT,j) for j in range(1,m.njnt)]
arm=[i for i,n in enumerate(J) if any(k in n for k in ('shoulder','elbow','wrist'))]
dof=[m.jnt_dofadr[i+1] for i in arm]; lo,hi=m.jnt_range[[i+1 for i in arm]].T
def set_frame(k,q):
    D.qpos[:3]=d['body_pos_w'][k,ip-1]; D.qpos[3:7]=d['body_quat_w'][k,ip-1]; D.qpos[7:]=q; mujoco.mj_forward(m,D)
N=len(d['joint_pos']); ref=d['joint_pos'].astype(float); new=ref.copy()
err=[];rpos=[];rrot=[];prev=None
for k in range(N):
    set_frame(k,ref[k]); p0=D.xpos[ir].copy(); R0=D.xmat[ir].reshape(3,3).copy()
    q=ref[k].copy()
    if prev is not None: q[arm]=prev
    for it in range(120):
        set_frame(k,q); Rr=D.xmat[ir].reshape(3,3); grip=D.xpos[ir]+Rr@(BAT+[0,0,GRIP_Z])
        pl=D.xpos[il]+D.xmat[il].reshape(3,3)@PALM
        jg=np.zeros((3,m.nv)); mujoco.mj_jac(m,D,jg,None,grip,ir)
        jl=np.zeros((3,m.nv)); mujoco.mj_jac(m,D,jl,None,pl,il)
        jp=np.zeros((3,m.nv)); jr=np.zeros((3,m.nv)); mujoco.mj_jac(m,D,jp,jr,D.xpos[ir],ir)
        rot=0.5*sum(np.cross(Rr[:,i],R0[:,i]) for i in range(3))
        A=np.vstack([(jl-jg)[:,dof], W_RP*jp[:,dof], W_RR*jr[:,dof], 0.02*np.eye(len(arm))])
        b=np.concatenate([grip-pl, W_RP*(p0-D.xpos[ir]), W_RR*rot, 0.02*(ref[k][arm]-q[arm])])
        dq=np.linalg.solve(A.T@A+1e-4*np.eye(len(arm)),A.T@b)
        q[arm]=np.clip(q[arm]+np.clip(dq,-0.12,0.12),lo,hi)
    set_frame(k,q); Rr=D.xmat[ir].reshape(3,3)
    err.append(np.linalg.norm(D.xpos[ir]+Rr@(BAT+[0,0,GRIP_Z])-D.xpos[il]-D.xmat[il].reshape(3,3)@PALM))
    rpos.append(np.linalg.norm(D.xpos[ir]-p0)); rrot.append(np.degrees(np.arccos(np.clip(Rr[:,2]@R0[:,2],-1,1))))
    new[k]=q; prev=q[arm]
err=np.array(err)*100; rpos=np.array(rpos)*100; rrot=np.array(rrot)
jump=np.abs(np.diff(new[:,arm],axis=0)).max()*50; jr0=np.abs(np.diff(ref[:,arm],axis=0)).max()*50
print(f'grip {GRIP_Z} wp {W_RP} wr {W_RR}: left palm off cm med {np.median(err):.1f} max {err.max():.1f}, within 2cm {int((err<2).sum())}/{N}; right hand moved cm med {np.median(rpos):.1f} max {rpos.max():.1f}; bat turned deg med {np.median(rrot):.0f} max {rrot.max():.0f}; at hit f93 hand {rpos[93]:.1f}cm bat {rrot[93]:.0f}deg; arm speed {jump:.1f} (was {jr0:.1f}) rad/s')
np.save('/tmp/claude-1000/s/771157394566/scratchpad/q2h.npy',new)
