"""loom.py: the cloth and the music, computed together, one 16th note at a time.
READ   threads on top of warp thread s are the hits of step s
PLAY   the hits are synthesized (sine, saw, noise)
MEASURE the spectrum of what was just played
WRITE  loud bands flip crossings half a bar ahead
Writes a.wav (sound) and loom.pkl (every hit and every flip, for draw.py)."""
import numpy as np,pickle
from scipy.io import wavfile
from scipy.signal import butter,sosfilt,lfilter
sr=44100; T=.35; ST=T/4; N=sr*7; rng=np.random.default_rng(174)
K,H,B,S,G,U=range(6)                       # kick hat reese snare ghost sub
R=30; C=16; lay=np.arange(R)%6; gen=np.arange(R)//6
t_in={K:-9,S:-9,H:-.4,G:1.6,B:3,U:4.4}; t_out={H:15,G:16,U:16.4,B:16.8,K:99,S:99}
IN=np.array([t_in[l]+g*.25 for l,g in zip(lay,gen)]); OUT=np.array([t_out[l]+g*.25 for l,g in zip(lay,gen)])
DIR=np.where((np.arange(R)//2)%2,1,-1); TR=.9
def span(r,b):   # visible part of thread r at beat b, in column units
    h=np.clip((b-IN[r])/TR,0,1)*18-1; t=np.clip((b-OUT[r])/TR,0,1)*18-1
    return (t,h) if DIR[r]>0 else (15-h,15-t)
def here(r,c,b): a,e=span(r,b); return a-.01<=c<=e+.01 and e>a
base=np.zeros((6,16),int)
for l,p in {K:[0,10],S:[4,12],H:[0,2,4,6,8,10,12,14],G:[7,9,15],B:[0,3,6,10,11,14],U:[0,1,2,6,7,10,11,12]}.items(): base[l,p]=1
W=np.zeros((R,C),int)
for r in range(R):
    W[r]=base[lay[r]]
    if gen[r]>2: W[r]^=((np.arange(C)+r)%2*(np.arange(C)%4!=0)*(np.arange(C)%5>1)).astype(int)
W0=W.copy(); ev=[]; flips=[(-9,r,c,W[r,c]) for r in range(R) for c in range(C)]
stems=np.zeros((6,N+sr))
def add(l,i,x,g=1): stems[l,i:i+len(x)]+=x*g
def env(n,k): return np.exp(-np.arange(n)/sr*k)
def bp(x,a,b): return sosfilt(butter(2,[a,b],'bp',fs=sr,output='sos'),x)
ph=[0,0,0]; sub=0; scale=[0,0,3,5,7,10,12]; meas=[]
def play(l,i,v,s):
    n=int(sr*.3); t=np.arange(n)/sr
    if l==K: x=np.sin(2*np.pi*(52*t+4.6*(1-np.exp(-t*38))))*env(n,13)+.25*rng.normal(size=n)*env(n,500); add(l,i,np.tanh(x*2.2)*.8,v)
    if l==S:
        x=(np.sin(2*np.pi*(188*t+.9*(1-np.exp(-t*60))))*env(n,24)*.8+bp(rng.normal(size=n),900,9500)*env(n,17)*1.1); add(l,i,np.tanh(x*1.9)*.68,v)
    if l==H: x=sosfilt(butter(4,7500,'hp',fs=sr,output='sos'),rng.normal(size=n))*env(n,55 if s%4 else 26); add(l,i,x*.34,v)
    if l==G: x=(bp(rng.normal(size=n),700,6000)*env(n,42)+.4*np.sin(2*np.pi*230*t)*env(n,50)); add(l,i,x*.5,v)
F=[(30,140),(140,900),(900,5000),(5000,16000)]
nst=80
for q in range(nst):
    b=q/4; s=q%16; i=int(round(q*ST*sr)); vel=np.zeros(6)
    for l in range(6):                      # READ: the threads that lie on top are the hits
        rs=[r for r in range(R) if lay[r]==l]; v=sum(W[r,s] and here(r,s,b) for r in rs)/5
        vel[l]=v
        if v<{K:.45,S:.45,H:.4,G:.4,B:.35,U:.4}[l]: v=0; vel[l]=0
        if v<.2: continue
        dens=W[:,s].mean(); rat=1
        if l not in(B,U):
            if b>=4 and l in(G,S,H) and (dens>.47 or (11<=b<12 and l==S) or (15<=b<16 and l!=K)): rat=2+int(dens>.55)
            if b>=17 and l==S: rat=4
            for k in range(rat): play(l,i+int(k*ST*sr/rat),(.35+.65*v)*(1-.16*k),s); ev.append((b+k/4/rat,l,s,v*(1-.12*k)))
        else: ev.append((b,l,s,v))
    # bass: notes and filter also come out of the fabric
    n=int(round((q+1)*ST*sr))-i; col=int(W[:,s].sum()); note=33+scale[(col//2+q//16)%7]; f0=440*2**((note-69)/12)
    vb=vel[B]; vu=vel[U]; t=np.arange(n)/sr
    if vb>0:
        x=0
        for j,dt in enumerate((-.35,0,.42)):
            p=ph[j]+f0*2*2**(dt/12)*t; x=x+(p%1-.5); ph[j]=(p[-1]+f0*2/sr)%1
        mean=W.mean(); fc=np.clip(180*2**(mean*8+2.6*np.sin(2*np.pi*(t/ST*[.5,1,1.5,2][col%4]+q/2))),120,9000)
        y=np.zeros(n); lp=[0,0]; k=1-np.exp(-2*np.pi*fc/sr)
        for a in range(n): lp[0]+=k[a]*(x[a]-lp[0]); lp[1]+=k[a]*(lp[0]-lp[1]); y[a]=lp[1]
        e=np.minimum(1,np.minimum(t/.003,(t[-1]-t)/.004)); add(B,i,np.tanh(np.sin(y*(5+4*mean*(b>8)))*2.2)*e*.36,.4+.6*vb)
    if vu>0:
        p=sub+f0*t; sub=(p[-1]+f0/sr)%1; e=np.minimum(1,np.minimum(t/.004,(t[-1]-t)/.006)); add(U,i,np.sin(2*np.pi*p)*e*.5,.4+.6*vu)
    # MEASURE the sound that was really made in this step
    seg=stems[:,i:i+n].sum(0); sp=abs(np.fft.rfft(seg*np.hanning(n)))/n; fr=np.fft.rfftfreq(n,1/sr)
    en=np.array([np.sqrt((sp[(fr>=a)&(fr<z)]**2).sum()) for a,z in F]); meas.append(en)
    # WRITE: loudest bands re weave the column half a bar ahead
    c2=(s+8)%16
    if b<18:
        for r in range(R):
            l=lay[r]; band={K:0,S:2,H:3,G:1,B:1,U:0}[l]
            if l in(K,S) and gen[r]<(3 if b<7 else 1): continue
            if gen[r]==0 and b<7: continue
            z=en[band]*(1e3)*(1+gen[r]*.7)+r*.37+q*.11
            if int(z)%3==0: W[r,c2]^=1; flips.append((b,r,c2,W[r,c2]))
    else:
        for r in range(R):
            if W[r,c2]!=W0[r,c2] : W[r,c2]=W0[r,c2]; flips.append((b,r,c2,W0[r,c2]))
            if W[r,s]!=W0[r,s]: W[r,s]=W0[r,s]; flips.append((b,r,s,W0[r,s]))
for r in range(R):
    for c in range(C):
        if W[r,c]!=W0[r,c]: flips.append((19.7,r,c,W0[r,c]))
stems=stems[:,:N]
# mix: sidechain, stereo
kd=np.ones(N)
for b,l,s,v in ev:
    if l in(K,S): i=int(b*T*sr); x=1-.75*np.exp(-np.arange(int(.2*sr))/sr*18); j=min(N,i+len(x)); kd[i:j]=np.minimum(kd[i:j],x[:j-i])
stems[B]*=kd; stems[U]*=kd
L=stems.sum(0); RR=L.copy(); dl=int(.011*sr)
for l,g in((H,.5),(G,.45),(B,.35)): x=np.roll(stems[l],dl)*g; L+=x; RR-=x
a=np.stack([L,RR],1); a=sosfilt(butter(2,28,'hp',fs=sr,output='sos'),a,0); 
# tape: three stutters, cut from the finished mix
def stut(b0,ln,n):
    i=int(b0*T*sr); k=int(ln*T*sr); g=a[i:i+k].copy(); f=np.minimum(1,np.minimum(np.arange(k)/60,(k-np.arange(k))/60))[:,None]
    for j in range(1,n): a[i+j*k:i+(j+1)*k]=g*f*(1-.05*j)
stut(9.5,.125,4); stut(13,.25,2); stut(13.5,.0625,8)
a=np.tanh(a*1.35); a[-500:]*=np.linspace(1,0,500)[:,None]
wavfile.write('a.wav',sr,(a/abs(a).max()*.75*32767).astype(np.int16))
pickle.dump(dict(ev=ev,flips=flips,meas=meas,stems=stems.astype(np.float32),IN=IN,OUT=OUT),open('loom.pkl','wb'))
print(len(ev),'hits',len(flips)-R*C,'reweaves'); 
for l,nm in enumerate(['kick','hat','reese','snare','ghost','sub']):
    print(nm.ljust(6),''.join('x' if any(e[1]==l and int(e[0]*4+.5)==q for e in ev) else '.' for q in range(80)))
