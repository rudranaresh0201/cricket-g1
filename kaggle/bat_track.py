"""Find the yellow bat in each video frame. usage: bat_track.py straight cover shot_a"""
import cv2, numpy as np, sys, json
S='/tmp/claude-1000/s/771157394566/scratchpad/'
for name in sys.argv[1:]:
    v=cv2.VideoCapture(f'step1/{name}/0_input_video.mp4'); out=[]; D=[]
    while True:
        ok,f=v.read()
        if not ok: break
        h=cv2.cvtColor(f,cv2.COLOR_BGR2HSV)
        m=cv2.inRange(h,(10,110,90),(34,255,255))
        m=cv2.morphologyEx(m,cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))
        n,lab,st,cen=cv2.connectedComponentsWithStats(m)
        area=f.shape[0]*f.shape[1]
        cs=[k for k in range(1,n) if st[k,4]>area*0.0004]
        r=None
        if cs:
            k=max(cs,key=lambda k:st[k,4]); ys,xs=np.nonzero(lab==k); P=np.c_[xs,ys].astype(float); c=P.mean(0)
            u,s,vt=np.linalg.svd(P-c,full_matrices=False); a=vt[0]; t=(P-c)@a
            r=dict(e0=(c+a*np.percentile(t,1)).tolist(), e1=(c+a*np.percentile(t,99)).tolist(), area=int(st[k,4]), elong=float(s[0]/max(s[1],1)))
            cv2.line(f,tuple(map(int,r['e0'])),tuple(map(int,r['e1'])),(255,0,255),3)
        out.append(r); cv2.putText(f,str(len(out)-1),(8,30),0,1,(0,0,255),2); D.append(f)
    json.dump(out,open(f'step1/{name}/bat2d.json','w'))
    idx=np.linspace(0,len(D)-1,18).astype(int); w=300; hh=int(D[0].shape[0]*w/D[0].shape[1])
    cv2.imwrite(S+f'bat_{name}.jpg',np.vstack([np.hstack([cv2.resize(D[i],(w,hh)) for i in idx[k:k+6]]) for k in (0,6,12)]))
    print(name,'frames',len(out),'bat found',sum(x is not None for x in out),'size',D[0].shape)
