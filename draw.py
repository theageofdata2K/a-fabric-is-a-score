"""draw.py: draws the cloth as interwoven line blocks. KEY = camera and cuts, INV = inverted passages (in beats).
python3 draw.py sheet     contact sheet
python3 draw.py 0 210     frames 0 to 209 as p0.mp4"""
import numpy as np,cv2,pickle,sys
D=pickle.load(open('loom.pkl','rb')); T=.35; R,C=30,16; K,H,B,S,G,U=range(6); lay=np.arange(R)%6; gen=np.arange(R)//6
IN,OUT=D['IN'],D['OUT']; DIR=np.where((np.arange(R)//2)%2,1,-1); TR=.9; st=D['stems']; sr=44100
SS=2; WW,HH=1080*SS,1920*SS; BL=(255,40,0); WH=(255,255,255); BK=(0,0,0)
ss=lambda x: np.clip(x,0,1)**2*(3-2*np.clip(x,0,1))
def path(ts,vs,b,e=.45):
    v=vs[0]
    for t,x,y in zip(ts[1:],vs[:-1],vs[1:]):
        if b>=t: v=x+(y-x)*(1-np.exp(-(b-t)/e*3))
    return v
KEY=[(0,0,0,1.02,0,0,0),(1,14,24,1.18,0,0,0),(2,30,40,1.05,0,0,0),(3,62,52,1.6,2,-3,0),(5,128,60,1.2,0,0,0),(6.5,150,64,2.1,-2,3,0),(7,215,58,1.35,0,0,0),
(8,250,68,1.05,0,0,1),(9,300,56,1.3,0,0,0),(9.5,120,34,2.7,2,2,1),(10,150,66,1.15,0,0,1),(11,20,20,1.9,-1,-3,1),(11.5,70,62,1.4,0,0,0),(12,-60,64,1.0,0,0,1),(13,-150,70,2.0,1,1,0),
(13.5,45,45,2.9,0,-2,1),(14,100,66,1.1,0,0,1),(15,170,58,1.5,0,2,0),(16,225,60,1.0,0,0,0),(17,290,44,1.35,0,0,0),(18,330,24,1.1,0,0,0),(19,360,0,1.02,0,0,0)]
def cam(b):
    v=np.array(KEY[0][1:6],float)
    for k0,k1 in zip(KEY,KEY[1:]+[(99,)]):
        if b<k0[0]: break
        tgt=np.array(k0[1:6],float); src=tgt if k0[6] else v; bb=min(b,k1[0])-k0[0]
        v=src+(tgt-src)*(1-np.exp(-bb*3.4))
        if 0<k0[0]<19: v[0]+=9*bb; v[2]*=1+.05*bb
    if b>19: v[0]=360+(v[0]-360)*(1-ss((b-19)/.8))
    return v
rs_=np.random.default_rng(5); BRK=[(e[0],e[1],e[3],rs_.integers(-2,3,(6,4))+rs_.integers(-1,2,(6,4))*.5) for e in D['ev'] if e[1] in(K,S)]
INV=[(8,9.5),(11,11.5),(12.5,13.5),(14.5,15)]
fl={}
for b,r,c,v in D['flips']: fl.setdefault((r,c),[]).append((b,v))
def frame(f):
    b=(f+.5)/30/T; view=cam(b)
    for b0,ln,n in ((9.5,.125,4),(13,.25,2),(13.5,.0625,8)):
        if b0<=b<b0+ln*n: b=b0+(b-b0)%ln
    tt=b*T; az,ti,z0,px,py=view; A=np.radians(az); Ti=np.radians(ti); sh=np.zeros(2)
    for e in D['ev']:
        dt=b-e[0]
        if e[1] in(K,S) and 0<=dt<1.5: z0*=1+(.11 if e[1]==K else -.07)*np.exp(-dt*6)*(b>.9); 
        if e[1]==S and 0<=dt<.6: sh+=np.array([np.sin(dt*70+e[2]),np.cos(dt*57)])*26*SS*np.exp(-dt*9)*(4<b<18.5)
    P=67.5*SS*z0
    over=np.zeros((R,C))
    for (r,c),l in fl.items():
        v=l[0][1]
        for bb,x in l[1:]:
            if b>=bb: v+= (x-v)*ss((b-bb)/.3)
        over[r,c]=v*2-1
    hit=np.zeros((R,C)); cc=np.arange(C)
    for e in D['ev']:
        dt=b-e[0]
        if 0<=dt<3:
            k={K:4.2,S:5.6,H:2.0,G:3.0,B:2.6,U:2.4}[e[1]]*(.4+.6*e[3]); rs=np.where(lay==e[1])[0]; dist=abs(cc-e[2])
            w=np.exp(-dt*2.0)*np.exp(-(dist/1.1)**2)+.33*np.exp(-dt*2)*np.exp(-((dist-dt*6)/1.2)**2)
            for r in rs: hit[r]+=k*w*(1-.09*gen[r])
    sep=ss((b-9.5)/4)*(1-ss((b-16.5)/2.6)); zl=np.array([-1.6,2.6,-3.6,.9,1.8,-2.6])[lay]*sep*1.5
    zf=.2*over+np.where(over>0,hit,-.35*hit)+zl[:,None]
    # warp: opposite side, bent by the real bass waveform
    i=int(tt*sr); seg=np.array([st[B,max(0,i-int(r*28))]+st[U,max(0,i-int(r*28))] for r in range(R)]); lvl=np.sqrt((st[[B,U],max(0,i-1500):i+1]**2).sum(0).mean()+1e-9)
    zw=-.2*over+.0; zw+=np.where(over<0,hit*.25,-hit*.12); zw+=(seg[:,None]*.9*np.cos(cc*.8)[None])
    bx=seg*.75
    lo=max(0,i-6000); lv=np.sqrt((st[[B,U],lo:i+1].sum(0)**2).mean()+1e-12)
    rr=np.arange(R)[:,None]; g=ss((b-3.5)/2)*(1-ss((b-17)/1.5)); ter=g*lv*7*(np.sin(cc*.62+rr*.33-b*2.4)+.6*np.sin(rr*.5-cc*.28+b*3.1))
    for bb,l,v,Q in BRK:
        dt=b-bb
        if 0<=dt<3: ter=ter+np.kron(Q,np.ones((5,4)))*(1.25 if l==S else .6)*g*(1-np.exp(-dt*30))*np.exp(-dt*1.9)
    zf=zf+ter; zw=zw+ter
    hw=.41; th=.13
    ca,sa,ct,stt=np.cos(A),np.sin(A),np.cos(Ti),np.sin(Ti)
    def pr(p):
        x=p[...,0]-7.5-px; y=p[...,1]-14.5-py; z=p[...,2]
        return sh+np.stack([WW/2+P*(x*ca-y*sa),HH/2+P*((x*sa+y*ca)*ct-z*stt)],-1)
    img=np.zeros((HH,WW,3),np.uint8)
    cells=[]
    def slab(p0,p1,z0,z1,ax,style):   # ribbon piece from p0 to p1 along axis ax, half width hw
        n,wd,fg,bg,side=style; o=np.array([hw,0]) if ax else np.array([0,hw])
        e=np.concatenate([np.linspace(-1,1,2)]); 
        q=np.array([[*(p0-o),z0],[*(p1-o),z1],[*(p1+o),z1],[*(p0+o),z0]])
        u=(np.arange(n)+.5)/n*2-1; w=wd/n; ed=np.stack([u-w,u+w],1)
        L=np.zeros((n,4,3))
        for k,(j,pp,zz) in enumerate(((0,p0,z0),(0,p1,z1),(1,p1,z1),(1,p0,z0))):
            L[:,k,:2]=pp+ed[:,j,None]*o; L[:,k,2]=zz
        sg=(1 if sa>0 else -1) if ax else (1 if ca>0 else -1)
        s1=p0+sg*o; s2=p1+sg*o
        sd=np.array([[*s1,z0],[*s2,z1],[*s2,z1-th],[*s1,z0-th]])
        V=(pr(np.concatenate([q,sd,L.reshape(-1,3)]))*8).round().astype(np.int32)
        cv2.fillPoly(img,[V[4:8]],side,cv2.LINE_8,3); cv2.fillPoly(img,[V[:4]],bg,cv2.LINE_8,3); cv2.fillPoly(img,list(V[8:].reshape(n,4,2)),fg,cv2.LINE_8,3)
    lw=.62+1.0*min(lvl,.35)
    ws=(4,.55+.6*min(lvl,.4),BK,WH,(120,120,120))
    fs={K:(2,.62,WH,BK,WH),S:(3,.6,WH,BK,WH),H:(7,.5,WH,BK,WH),G:(5,.5,WH,BK,WH),B:(4,.45,WH,BL,BL),U:(1,.35,BK,BL,BL)}
    sp=[]
    for r in range(R):
        h=np.clip((b-IN[r])/TR,0,1)*18-1; t=np.clip((b-OUT[r])/TR,0,1)*18-1; sp.append((t,h) if DIR[r]>0 else (15-h,15-t))
    X=lambda r,c: np.array([c+bx[min(max(int(r),0),R-1)]*np.cos(c*.5),r],float)
    jj=range(-1,2*R) ; ii=range(-1,2*C)
    if ca<0: jj=reversed(jj)
    jj=list(jj); ii=list(ii)
    if sa<0: ii.reverse()
    e=.5-hw
    for j in jj:
        r=j//2
        for i2 in ii:
            c=i2//2; jo=j%2; io=i2%2
            if jo and io: continue
            if not jo and not io:      # crossing
                L=[]
                L.append((zw[r,c],1))
                a,z=sp[r]
                if a<c+.4 and z>c-.4: L.append((zf[r,c],0))
                for zz,k in sorted(L):
                    if k: slab(X(r,c)-[0,hw],X(r,c)+[0,hw],zz,zz,1,ws)
                    else: slab(X(r,c)-[hw,0],X(r,c)+[hw,0],zz,zz,0,fs[lay[r]])
            elif jo:                   # warp connector r -> r+1
                za=zw[r,c] if r>=0 else 0; zb=zw[r+1,c] if r+1<R else 0
                pa=X(r,c)+[0,hw] ; pb=X(r+1,c)-[0,hw]
                if r<0: pa=pb-[0,14]
                if r+1>=R: pb=pa+[0,14]
                if (r<0 or r+1>=R): za=zb=(zb if r<0 else za)
                slab(pa,pb,za,zb,1,ws)
            else:                      # weft connector c -> c+1
                a,z=sp[r]
                if not(a<c+.6 and z>c+.4): continue
                za=zf[r,c] if c>=0 else zl[r]; zb=zf[r,c+1] if c+1<C else zl[r]
                pa=X(r,c)+[hw,0]; pb=X(r,c+1)-[hw,0]
                if c<0: pa=pb-[14,0]; za=zb
                if c+1>=C: pb=pa+[14,0]; zb=za
                slab(pa,pb,za,zb,0,fs[lay[r]])
    if any(x<=(f+.5)/30/T<y for x,y in INV):
        m=img[...,0]==img[...,2]; img[m]=255-img[m]
    return cv2.resize(img,(1080,1920),interpolation=cv2.INTER_AREA)
if __name__=='__main__':
    if sys.argv[1]=='sheet':
        import time; t=time.time(); o=[]
        for f in range(4,210,9): o.append(cv2.resize(frame(f),(324,576),interpolation=cv2.INTER_AREA))
        print(time.time()-t); cv2.imwrite('sheet.png',np.vstack([np.hstack(o[:8]),np.hstack(o[8:16]),np.hstack(o[15:23])]))
    else:
        import subprocess; a,z=int(sys.argv[1]),int(sys.argv[2])
        p=subprocess.Popen(f'ffmpeg -y -v error -f rawvideo -pix_fmt bgr24 -s 1080x1920 -r 30 -i - -vf scale=out_color_matrix=bt709:out_range=tv -c:v libx264 -preset medium -crf 14 -maxrate 25M -bufsize 30M -pix_fmt yuv420p -colorspace bt709 -color_primaries bt709 -color_trc bt709 p{a}.mp4'.split(),stdin=subprocess.PIPE)
        for f in range(a,z): p.stdin.write(frame(f).tobytes())
        p.stdin.close(); p.wait()
