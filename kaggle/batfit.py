"""Re-solve only the arms: bat points where it did in the video, left palm on the handle. usage: batfit.py straight cover shot_a"""
import numpy as np, mujoco, sys, math, cv2, imageio.v2 as imageio
from general_motion_retargeting import ROBOT_XML_DICT
BAT=np.array([0.10,0,0]); PALM=np.array([0.10,0,0]); GRIP=np.array([0.10,0,-0.05]); G='step1'
def build():
    s=mujoco.MjSpec.from_file(str(ROBOT_XML_DICT['unitree_g1'])); b=s.body('right_wrist_yaw_link').add_body(name='bat',pos=BAT.tolist())
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_CYLINDER,size=[0.017,0.13,0],pos=[0,0,0.03],contype=0,conaffinity=0,mass=0,rgba=[.1,.1,.1,1])
    b.add_geom(type=mujoco.mjtGeom.mjGEOM_BOX,size=[0.055,0.025,0.23],pos=[0,0,0.39],contype=0,conaffinity=0,mass=0,rgba=[1,.65,.1,1])
    return s.compile()
m=build(); D=mujoco.MjData(m)
ir,il=m.body('right_wrist_yaw_link').id,m.body('left_wrist_yaw_link').id
jn=[m.joint(i).name for i in range(1,m.njnt)]
arm=[i for i,x in enumerate(jn) if any(k in x for k in ('shoulder','elbow','wrist'))]
dof=[m.jnt_dofadr[i+1] for i in arm]; lo,hi=m.jnt_range[[i+1 for i in arm]].T
def state(qp):
    D.qpos[:]=qp; mujoco.mj_forward(m,D); Rr=D.xmat[ir].reshape(3,3)
    return Rr, D.xpos[ir]+Rr@GRIP, D.xpos[il]+D.xmat[il].reshape(3,3)@PALM
def solve(qref,start,t,p0,iters=60):
    qp=qref.copy(); q=start.copy()
    for it in range(iters):
        qp[7:][arm]=q; Rr,grip,pl=state(qp); z=Rr[:,2]
        ax=np.cross(z,t); s=np.linalg.norm(ax); ang=math.atan2(s,z@t); ax=ax/s if s>1e-6 else Rr[:,0]
        jg=np.zeros((3,m.nv)); mujoco.mj_jac(m,D,jg,None,grip,ir)
        jl=np.zeros((3,m.nv)); mujoco.mj_jac(m,D,jl,None,pl,il)
        jp=np.zeros((3,m.nv)); jr=np.zeros((3,m.nv)); mujoco.mj_jac(m,D,jp,jr,D.xpos[ir],ir)
        P=np.eye(3)-np.outer(z,z)
        A=np.vstack([(jl-jg)[:,dof], 0.5*(P@jr)[:,dof], 0.12*jp[:,dof], 0.03*np.eye(len(arm))])
        b=np.concatenate([grip-pl, 0.5*ang*ax, 0.12*(p0-D.xpos[ir]), 0.03*(qref[7:][arm]-q)])
        dq=np.linalg.solve(A.T@A+2e-3*np.eye(len(arm)),A.T@b); q=np.clip(q+np.clip(dq,-0.15,0.15),lo,hi)
    qp[7:][arm]=q; Rr,grip,pl=state(qp)
    e_ang=math.degrees(math.acos(np.clip(Rr[:,2]@t,-1,1))); e_h=np.linalg.norm(grip-pl)
    return q, e_ang, e_h, e_ang/15+e_h/0.03
rng=np.random.default_rng(0)
for name in sys.argv[1:]:
    d=np.load(f'{G}/{name}/g1_motion.npz'); Q=d['qpos']; T=np.load(f'{G}/{name}/batdir.npy'); n=min(len(Q),len(T))
    new=Q[:n].copy(); prev=None; ea=[];eh=[]
    for k in range(n):
        state(Q[k]); p0=D.xpos[ir].copy(); ref=Q[k][7:][arm]
        if prev is None:
            c=[solve(Q[k],s,T[k],p0,150) for s in [ref]+[rng.uniform(lo,hi) for _ in range(20)]]
            best=min(c,key=lambda r:r[3]+0.3*np.abs(r[0]-ref).mean())
        else:
            best=solve(Q[k],prev,T[k],p0)
            if best[3]>0.8:                                   # stuck: try fresh starts, but pay for jumping
                c=[solve(Q[k],s,T[k],p0,80) for s in [ref]+[np.clip(prev+rng.normal(0,.7,len(arm)),lo,hi) for _ in range(5)]]
                best=min([best]+c,key=lambda r:r[3]+1.2*np.abs(r[0]-prev).max())
        prev=best[0]; new[k][7:][arm]=best[0]; ea.append(best[1]); eh.append(best[2]*100)
    ea,eh=np.array(ea),np.array(eh); vel=np.abs(np.diff(new[:,7:][:,arm],axis=0)).max(1)*float(d['fps'])
    np.savez(f'{G}/{name}/g1_motion_bat.npz',qpos=new,fps=d['fps'])
    print(f'{name}: bat angle off (deg) median {np.median(ea):.0f}, 90th pct {np.percentile(ea,90):.0f}, max {ea.max():.0f}; left palm off handle (cm) median {np.median(eh):.1f}, max {eh.max():.1f}; arm speed rad/s 95th pct {np.percentile(vel,95):.0f}, max {vel.max():.0f}')
    r=mujoco.Renderer(m,480,480); cam=mujoco.MjvCamera(); cam.distance=3.0; cam.elevation=-8
    import torch; from scipy.spatial.transform import Rotation as R
    p=torch.load(f'{G}/{name}/hmr4d_results.pt'); up=np.array([[1,0,0],[0,0,-1],[0,1,0]])
    Rg=R.from_rotvec(p['smpl_params_global']['global_orient'][0].numpy()).as_matrix(); Rc=R.from_rotvec(p['smpl_params_incam']['global_orient'][0].numpy()).as_matrix()
    fwd=up@Rg@Rc.T@np.array([0.,0.,1.]); cam.azimuth=float(np.degrees(np.arctan2(fwd[1],fwd[0])))
    cap=cv2.VideoCapture(f'{G}/{name}/0_input_video.mp4'); vid=[]
    for qp in new:
        D.qpos[:]=qp; mujoco.mj_forward(m,D); cam.lookat[:]=[new[:,0].mean(),new[:,1].mean(),0.75]
        r.update_scene(D,cam); im=r.render(); ok,f=cap.read()
        if not ok: break
        f=cv2.cvtColor(f,cv2.COLOR_BGR2RGB); f=cv2.resize(f,(int(f.shape[1]*480/f.shape[0])//2*2,480)); vid.append(np.concatenate([f,im],axis=1))
    imageio.mimsave(f'{G}/{name}/bat_side_by_side.mp4',vid,fps=30,macro_block_size=2)
    S='/tmp/claude-1000/s/771157394566/scratchpad/'
    idx=np.linspace(0,len(vid)-1,16).astype(int)
    imageio.imwrite(S+f'fit_{name}.png',np.vstack([np.hstack([vid[i] for i in idx[k:k+4]]) for k in (0,4,8,12)]))
