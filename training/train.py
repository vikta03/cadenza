"""Matched small-network pilots for Cadenza 6. Every arm sees the same positions in the same order."""
import argparse,ctypes,glob,json,math,os,queue,struct,threading,time,warnings
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
warnings.filterwarnings('ignore')
D=os.environ.get('C6_DATA','data/'); KA,TH,PP=24576,59808,4560
lib=ctypes.CDLL(__file__.rsplit('/',1)[0]+'/libc6feat.so' if '/' in __file__ else './libc6feat.so'); lib.c6_batch.restype=ctypes.c_int64
ptr=lambda a:ctypes.c_void_p(a.ctypes.data if isinstance(a,np.ndarray) else a.data_ptr())

def make(R,o,th,pp,nf,back=True):
    n=len(o); cap=n*2*(32+(80 if th else 0)+(60 if pp else 0)); pin=lambda s,t:torch.empty(s,dtype=t,pin_memory=True)
    crow=pin(2*n+1,torch.int32); cols=pin(cap,torch.int32); q,d=pin(n,torch.float32),pin(n,torch.float32); r,pc,st=(pin(n,torch.uint8) for _ in range(3))
    tr=pin(nf+1,torch.int32) if back else None; tc=pin(cap,torch.int32) if back else None
    z=lib.c6_batch(ptr(R),ptr(o),ctypes.c_int64(n),int(th),int(pp),ctypes.c_int64(cap),ptr(crow),ptr(cols),ptr(q),ptr(d),ptr(r),ptr(pc),ptr(st),ptr(tr) if back else None,ptr(tc) if back else None,ctypes.c_int64(nf)); assert z>0,z
    return dict(crow=crow,cols=cols[:z],q=q,d=d,r=r,pc=pc,st=st,tr=tr,tc=tc[:z] if back else None)
def dev(b): return {k:(v.cuda(non_blocking=True) if v is not None else None) for k,v in b.items()}

class Sum(torch.autograd.Function):
    @staticmethod
    def forward(c,W,b,n):
        one=torch.ones(len(b['cols']),device='cuda'); c.b,c.n,c.F,c.one=b,n,W.shape[0],one
        return torch.sparse_csr_tensor(b['crow'],b['cols'],one,(2*n,W.shape[0]))@W
    @staticmethod
    def backward(c,g): return torch.sparse_csr_tensor(c.b['tr'],c.b['tc'],c.one,(c.F,2*c.n))@g.contiguous(),None,None

class Net(nn.Module):
    def __init__(s,a):
        super().__init__(); s.a=a; L=a.l1; s.nf=KA+(TH if a.threats else 0)+(PP if a.pp else 0); s.nb=192 if a.buckets=='struct' else 16
        s.ka=nn.Parameter(torch.randn(KA,L)*.025); s.fac=nn.Parameter(torch.randn(768,L)*.04); s.rest=nn.Parameter(torch.zeros(s.nf-KA,L)) if s.nf>KA else None; s.b=nn.Parameter(torch.zeros(L))
        nb=s.nb; s.sw=nn.Parameter(torch.randn(1,L)/L**.5); s.w=nn.Parameter(torch.zeros(nb,L)); s.wb=nn.Parameter(torch.zeros(nb))
        if a.head!='flat':
            H=a.l2; s.l2s=nn.Parameter(torch.randn(1,H,L)*(1/L**.5)); s.l2=nn.Parameter(torch.zeros(nb,H,L)); s.l2b=nn.Parameter(torch.zeros(nb,H)+.1)
            if a.head=='deep':
                s.l3s=nn.Parameter(torch.randn(1,H,2*H)*.12); s.l3=nn.Parameter(torch.zeros(nb,H,2*H)); s.l3b=nn.Parameter(torch.zeros(nb,H)); s.o=nn.Parameter(torch.zeros(nb,4*H))
            if a.head=='loop':  # one shared step, applied again and again; the board summary is re-read at every step
                s.l3s=nn.Parameter(torch.randn(1,H,4*H)*.09); s.l3=nn.Parameter(torch.zeros(nb,H,4*H)); s.l3b=nn.Parameter(torch.zeros(nb,H)); s.o=nn.Parameter(torch.zeros(nb,2*H))
    def table(s):
        k=(s.ka.view(32,768,-1)+s.fac).view(KA,-1); return torch.cat([k,s.rest]) if s.rest is not None else k
    def forward(s,b,W=None):
        n=len(b['q']); L=s.a.l1; acc=(Sum.apply(s.table() if W is None else W,b,n)+s.b).clamp(0,1); h=acc[:,:L//2]*acc[:,L//2:]; h=torch.cat([h[:n],h[n:]],1)
        k=b['st'].long() if s.a.buckets=='struct' else ((b['pc'].long()-2)//2).clamp(0,15)
        flat=(h*(s.sw+s.w)[k]).sum(1)+s.wb[k]
        if s.a.head=='flat': return [flat]
        H=s.a.l2; pick=lambda x,w,bias:torch.einsum('bi,bhi->bh',x,w[k])+bias[k] if s.nb*w.shape[1]>1024 else (x@w.reshape(-1,w.shape[2]).T).view(n,s.nb,-1)[torch.arange(n,device='cuda'),k]+bias[k]
        act=lambda x:torch.cat([x.clamp(0,1),x.clamp(-1,1)**2],1)
        x=(h@(s.l2s[0]).T)+((h@s.l2.reshape(-1,L).T).view(n,s.nb,H)[torch.arange(n,device='cuda'),k])+s.l2b[k]; e=act(x)
        step=lambda z:z@s.l3s[0].T+(z@s.l3.reshape(-1,z.shape[1]).T).view(n,s.nb,H)[torch.arange(n,device='cuda'),k]+s.l3b[k]
        if s.a.head=='deep': y=act(step(e)); return [flat+(torch.cat([e,y],1)*s.o[k]).sum(1)]
        out=[]; z=x
        for _ in range(s.a.loops): z=z+.5*step(torch.cat([act(z),e],1)); out.append(flat+(act(z)*s.o[k]).sum(1))
        return out
    def save(s,path):
        g=lambda t:t.detach().float().cpu().numpy().astype('<f4').tobytes(); a=s.a; nb=s.nb
        with open(path,'wb') as f:
            f.write(struct.pack('<8s8I',b'C6PILOT1',a.l1,int(a.threats),int(a.pp),{'flat':0,'deep':1,'loop':2}[a.head],a.l2,nb,a.loops,int(a.buckets=='struct')))
            f.write(g(s.table())); f.write(g(s.b)); f.write(g(s.sw+s.w)); f.write(g(s.wb))
            if a.head!='flat': f.write(g(s.l2s+s.l2)); f.write(g(s.l2b)); f.write(g(s.l3s+s.l3)); f.write(g(s.l3b)); f.write(g(s.o))

def target(b):
    lam=torch.where(b['pc']<=10,.6,.85); return lam*(b['q']+1)/2+(1-lam)*b['r'].float()/2
def loss_fn(out,t):
    w=[1.] if len(out)==1 else [i+1. for i in range(len(out))]; return sum(x*((torch.sigmoid(o)-t).abs()+1e-9).pow(2.5).mean() for x,o in zip(w,out))/sum(w)

@torch.no_grad()
def validate(net,V,a,n=1<<20):
    o=np.random.default_rng(5).choice(len(V),n,False).astype(np.int64); W=net.table(); tot={}; m=0
    for i in range(0,n,32768):
        b=dev(make(V,o[i:i+32768],a.threats,a.pp,net.nf,False)); out=net(b,W); t=(b['q']+1)/2; w=b['r'].float()/2
        for j,x in enumerate(out):
            p=torch.sigmoid(x); e=p-t; r=dict(q_mse=(e*e).sum(),q_mae=e.abs().sum(),pow25=((p-target(b)).abs()**2.5).sum(),result_mse=((p-w)**2).sum(),end_mse=((e*e)*(b['pc']<=10)).sum()/max(1,1),mid_mse=((e*e)*(b['pc']>10)).sum(),big_miss=(e.abs()>.15).float().sum())
            for k,v in r.items(): tot[(j,k)]=tot.get((j,k),0)+v.item()
        m+=len(t)
    L=1+max(j for j,_ in tot); return [{k:tot[(j,k)]/m for jj,k in tot if jj==j} for j in range(L)]

def main():
    p=argparse.ArgumentParser(); p.add_argument('--name',required=True); p.add_argument('--l1',type=int,default=256); p.add_argument('--threats',action='store_true'); p.add_argument('--pp',action='store_true')
    p.add_argument('--head',default='flat'); p.add_argument('--l2',type=int,default=32); p.add_argument('--loops',type=int,default=1); p.add_argument('--buckets',default='pc16'); p.add_argument('--positions',type=float,default=332e6)
    p.add_argument('--batch',type=int,default=16384); p.add_argument('--lr',type=float,default=1.5e-3); p.add_argument('--seed',type=int,default=1); p.add_argument('--bench',type=int,default=0); a=p.parse_args()
    torch.manual_seed(a.seed); net=Net(a).cuda(); opt=torch.optim.Adam(net.parameters(),lr=a.lr,betas=(.9,.999),fused=True); steps=a.bench or int(a.positions//a.batch)
    Q=queue.Queue(4); stop=False
    def load():
        rng=np.random.default_rng(1000+a.seed); done=0
        while done<steps:
            for g in np.array_split(rng.permutation(16),4):   # four files (41M positions) mixed in memory at a time
                R=np.concatenate([np.fromfile(D+f'train_{i:02d}.bin',np.uint8).reshape(-1,32) for i in (g[:1] if a.bench else g)]); o=rng.permutation(len(R))
                for i in range(0,len(o)-a.batch+1,a.batch):
                    if done>=steps or stop: return
                    Q.put(make(R,o[i:i+a.batch],a.threats,a.pp,net.nf)); done+=1
                del R
    threading.Thread(target=load,daemon=True).start(); V=np.fromfile(D+'val.bin',np.uint8).reshape(-1,32); t0=None; log=[]; run=0.
    for i in range(steps):
        b=dev(Q.get()); 
        if t0 is None or i==20: torch.cuda.synchronize(); t0=time.time(); i0=i
        lr=a.lr*min(1,(i+1)/500)*(.01+.99*.5*(1+math.cos(math.pi*i/steps)))
        for g in opt.param_groups: g['lr']=lr
        l=loss_fn(net(b),target(b)); opt.zero_grad(set_to_none=True); l.backward(); opt.step(); run+=l.detach()
        if (i+1)%2000==0 or i+1==steps:
            v=run.item(); r=dict(step=i+1,train=v/2000,pos_s=round((i-i0)*a.batch/max(time.time()-t0,1e-6))); run=0.
            if (i+1)%(steps//4 or 1)<2000 and not a.bench: r['val']=validate(net,V,a)[-1]
            log.append(r); print(json.dumps(r),flush=True)
    if not a.bench: 
        r=validate(net,V,a); net.save(f'nets/{a.name}.c6p'); torch.save(net.state_dict(),f'nets/{a.name}.pt'); json.dump(dict(args=vars(a),params=sum(x.numel() for x in net.parameters()),final=r,log=log),open(f'nets/{a.name}.json','w'),indent=1); print('FINAL',a.name,json.dumps(r[-1]))
    print('peak MB',torch.cuda.max_memory_allocated()>>20)
if __name__=='__main__': main()
