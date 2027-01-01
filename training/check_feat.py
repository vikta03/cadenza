"""feat2 must give every position the same set of inputs as the original feature code (order may differ)."""
import ctypes,glob,sys,time,numpy as np
D=sys.argv[1]; R=np.concatenate([np.fromfile(f,np.uint8).reshape(-1,32) for f in sorted(glob.glob(D+'/s*.bin'))]); print(len(R),'positions available'); H=__import__('os').path.dirname(__import__('os').path.abspath(__file__))+'/'
A=ctypes.CDLL(H+'libc6feat.so').c6_batch; B=ctypes.CDLL(H+'libfeat2.so').c6_batch2; F=24576+59808+4560; P=lambda a:ctypes.c_void_p(a.ctypes.data)
def go(f,o,th,pp,back=True):
    n=len(o); cap=n*2*330; f.restype=ctypes.c_int64; x=dict(crow=np.zeros(2*n+1,np.int32),cols=np.zeros(cap,np.int32),q=np.zeros(n,np.float32),d=np.zeros(n,np.float32),r=np.zeros(n,np.uint8),pc=np.zeros(n,np.uint8),st=np.zeros(n,np.uint8),tr=np.zeros(F+1,np.int32),tc=np.zeros(cap,np.int32))
    t=time.time(); z=f(P(R),P(o),ctypes.c_int64(n),th,pp,ctypes.c_int64(cap),*[P(x[k]) for k in('crow','cols','q','d','r','pc','st')],P(x['tr']) if back else None,P(x['tc']) if back else None,ctypes.c_int64(F)); x['s']=time.time()-t; assert z>0; x['cols']=x['cols'][:z]; x['tc']=x['tc'][:z]; return x
g=np.random.default_rng(int(time.time())); tot=0
for th,pp in((1,1),(1,0),(0,1),(0,0),(1,1),(1,1)):
    o=g.choice(len(R),min(200000,len(R)),False).astype(np.int64); a,b=go(A,o,th,pp),go(B,o,th,pp); row=np.repeat(np.arange(2*len(o)),np.diff(a['crow']))
    srt=lambda x:x['cols'][np.lexsort((x['cols'],np.repeat(np.arange(2*len(o)),np.diff(x['crow']))))]
    assert (a['crow']==b['crow']).all() and (srt(a)==srt(b)).all() and all((a[k]==b[k]).all() for k in('q','d','r','pc','st','tr')); 
    tr=lambda x:x['tc'][np.lexsort((x['tc'],np.repeat(np.arange(F),np.diff(x['tr']))))]; assert (tr(a)==tr(b)).all(); tot+=len(o); print('threats',th,'pawn pairs',pp,'identical | old %.2fM/s new %.2fM/s'%(len(o)/a['s']/1e6,len(o)/b['s']/1e6),'inputs per side %.1f, most %d'%(np.diff(a['crow']).mean(),np.diff(a['crow']).max()))
print('all',tot,'positions identical'); c=b['cols'].copy(); c[5]+=1; print('a planted fault is noticed:',not (np.sort(c)==np.sort(a['cols'])).all())
