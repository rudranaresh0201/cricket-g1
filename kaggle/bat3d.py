"""2D bat + 3D hands -> bat direction in the robot's world, one unit vector per frame."""
import numpy as np, torch, smplx, json, sys
for name in sys.argv[1:]:
    p=torch.load(f'step1/{name}/hmr4d_results.pt'); ic=p['smpl_params_incam']; gl=p['smpl_params_global']; n=len(ic['transl'])
    bm=smplx.create('GMR/assets/body_models','smplx',gender='neutral',use_pca=False)
    z=lambda k:torch.zeros(n,k)
    J=bm(betas=torch.nn.functional.pad(ic['betas'][:1].float(),(0,6)),global_orient=ic['global_orient'].float(),body_pose=ic['body_pose'].float(),transl=ic['transl'].float(),
         left_hand_pose=z(45),right_hand_pose=z(45),jaw_pose=z(3),leye_pose=z(3),reye_pose=z(3)).joints.detach().numpy()
    lh,rh=(J[:,20]+J[:,28])/2,(J[:,21]+J[:,43])/2; G=(lh+rh)/2
    K=p['K_fullimg'][0].numpy(); f=K[0,0]; proj=lambda X:(X@K.T)[...,:2]/(X@K.T)[...,2:]
    B=json.load(open(f'step1/{name}/bat2d.json'))
    obs={}
    for i,b in enumerate(B):
        if b is None or b['elong']<2: continue
        g=proj(G[i]); tip=max((np.array(b['e0']),np.array(b['e1'])),key=lambda e:np.linalg.norm(e-g))
        v=tip-g; l=np.linalg.norm(v)
        if l<30: continue
        obs[i]=(v/l,l,bool(3<tip[0]<474 and 3<tip[1]<846))
    L=float(np.percentile([l*G[i,2]/f for i,(u,l,full) in obs.items()],92))
    N=900; k=np.arange(N)+.5; phi=np.arccos(1-2*k/N); th=np.pi*(1+5**.5)*k
    D=np.c_[np.cos(th)*np.sin(phi),np.sin(th)*np.sin(phi),np.cos(phi)]
    def cost(i):
        c=np.zeros(N)
        hand=rh[i]-lh[i]; h=np.linalg.norm(hand)
        if h>0.04: c+=0.35*np.arccos(np.clip(D@(hand/h),-1,1))**2          # blade points from top hand to bottom hand
        if i in obs:
            u,l,full=obs[i]; v=proj(G[i]+L*D)-proj(G[i]); pl=np.linalg.norm(v,axis=1)+1e-9
            ang=np.arccos(np.clip((v/pl[:,None])@u,-1,1)); c+=(ang/0.12)**2
            ex=(pl-l)/(0.15*L*f/G[i,2])
            c+=ex**2 if full else np.minimum(ex,0)**2                      # clipped at the border: only "too short" is wrong
        return c
    step=np.arccos(np.clip(D@D.T,-1,1)); trans=(step/0.3)**2
    acc=cost(0); back=[]
    for i in range(1,n):
        tot=acc[:,None]+trans; j=tot.argmin(0); back.append(j); acc=tot[j,np.arange(N)]+cost(i)
    s=[int(acc.argmin())]
    for j in back[::-1]: s.append(int(j[s[-1]]))
    d=D[s[::-1]]
    for _ in range(2): d=np.array([d[max(0,i-1):i+2].mean(0) for i in range(n)]); d/=np.linalg.norm(d,axis=1,keepdims=True)
    from scipy.spatial.transform import Rotation as R
    Rg=R.from_rotvec(gl['global_orient'].numpy()).as_matrix(); Rc=R.from_rotvec(ic['global_orient'].numpy()).as_matrix()
    up=np.array([[1,0,0],[0,0,-1],[0,1,0]])
    W=np.einsum('ij,tjk,tlk,tl->ti',up,Rg,Rc,d)
    np.save(f'step1/{name}/batdir.npy',W)
    errs=[np.degrees(np.arccos(np.clip((lambda v:v/np.linalg.norm(v))(proj(G[i]+L*d[i])-proj(G[i]))@obs[i][0],-1,1))) for i in obs]
    print(f'{name}: bat length {L:.2f} m, seen in {len(obs)}/{n} frames, on-screen angle error median {np.median(errs):.0f} deg, 90th pct {np.percentile(errs,90):.0f} deg; vertical part (z) min {W[:,2].min():.2f}')
