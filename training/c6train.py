"""Cadenza 6 trainer: several networks on one stream of fresh positions.
  c6train.py --data DIR --out DIR --total 25e9 --stop 5e9 --finish 0.6e9 "512:l1=512" "512deep:l1=512,head=deep" "768:l1=768"
Every shard is used once and then deleted (--keep: not). --total sets the learning-rate curve, --stop ends this session earlier;
the next session continues from OUT/state.pt. --finish N: when stopping early, a COPY of every network gets a short final decay
over N positions, so networks can be compared as if finished, while the main training continues untouched later."""
import argparse,copy,ctypes,glob,json,math,os,queue,signal,sys,threading,time,types
import numpy as np,torch
H=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,H); import train as T
lib=ctypes.CDLL(os.path.join(H,'libfeat2.so')); lib.c6_batch2.restype=ctypes.c_int64; ptr=T.ptr; NF=T.KA+T.TH+T.PP
def make(R,o):
    n=len(o); cap=n*2*(32+160+128)//2; pin=lambda s,t:torch.empty(s,dtype=t,pin_memory=True); crow=pin(2*n+1,torch.int32); cols=pin(cap,torch.int32); q,d=pin(n,torch.float32),pin(n,torch.float32); r,pc,st=(pin(n,torch.uint8) for _ in range(3))
    z=lib.c6_batch2(ptr(R),ptr(o),ctypes.c_int64(n),1,1,ctypes.c_int64(cap),ptr(crow),ptr(cols),ptr(q),ptr(d),ptr(r),ptr(pc),ptr(st),None,None,ctypes.c_int64(NF)); assert z>0,z
    return dict(crow=crow,cols=cols[:z],q=q,d=d,r=r,pc=pc,st=st)
def dev(b):
    b={k:v.cuda(non_blocking=True) for k,v in b.items()}; c,p=torch.sort(b['cols'],stable=True); w=(b['crow'][1:]-b['crow'][:-1]).long()   # the backward pass needs the table the other way round
    b['tc']=torch.repeat_interleave(torch.arange(len(w),device='cuda',dtype=torch.int32),w,output_size=len(c))[p]; b['tr']=torch.searchsorted(c,torch.arange(NF+1,device='cuda',dtype=torch.int32),out_int32=True); return b
class Look(torch.autograd.Function):
    """Board summaries from the weight table (king part + shared king part, then threats and pairs), without copying the table through autograd."""
    @staticmethod
    def forward(c,ka,fac,rest,b,buf):
        L=ka.shape[1]; torch.add(ka.view(32,768,L),fac,out=buf[:T.KA].view(32,768,L)); buf[T.KA:].copy_(rest); c.b=b; c.one=torch.ones(len(b['cols']),device='cuda'); c.F=len(buf); c.n=len(b['crow'])-1
        return torch.sparse_csr_tensor(b['crow'],b['cols'],c.one,(c.n,c.F),check_invariants=False)@buf
    @staticmethod
    def backward(c,g):
        G=torch.sparse_csr_tensor(c.b['tr'],c.b['tc'],c.one,(c.F,c.n),check_invariants=False)@g.contiguous(); k=G[:T.KA]; return k,k.view(32,768,-1).sum(0),G[T.KA:],None,None
class Net(T.Net):
    """Same network and same numbers as T.Net, faster: the output section is picked after a small matrix product instead of building one weight row per position."""
    def forward(s,b,W=None):
        a=s.a
        if W is not None or s.rest is None or a.buckets!='pc16' or a.head=='loop' or not torch.is_grad_enabled(): return super().forward(b,W)
        n=len(b['q']); L=a.l1
        if getattr(s,'buf',None) is None: s.buf=torch.empty(s.nf,L,device='cuda')
        acc=(Look.apply(s.ka,s.fac,s.rest,b,s.buf)+s.b).clamp(0,1); h=acc[:,:L//2]*acc[:,L//2:]; h=torch.cat([h[:n],h[n:]],1); k=((b['pc'].long()-2)//2).clamp(0,15)[:,None]
        flat=(h@(s.sw+s.w).T+s.wb).gather(1,k)[:,0]
        if a.head=='flat': return [flat]
        H=a.l2; kk=k[:,:,None].expand(n,1,H); act=lambda x:torch.cat([x.clamp(0,1),x.clamp(-1,1)**2],1); lay=lambda z,w,v:(z@w.reshape(-1,z.shape[1]).T+v.reshape(-1)).view(n,s.nb,H).gather(1,kk)[:,0]
        e=act(lay(h,s.l2s+s.l2,s.l2b)); y=act(lay(e,s.l3s+s.l3,s.l3b)); return [flat+(torch.cat([e,y],1)@s.o.T).gather(1,k)[:,0]]
class Stream:
    """mixes `window` shards at a time; waits when no new ones are there; ends at DIR/END or when stopped"""
    def __init__(s,d,B,window,workers,seed,keep):
        from concurrent.futures import ThreadPoolExecutor
        s.d,s.B,s.w,s.keep=d,B,window,keep; s.rng=np.random.default_rng(seed); s.Q=queue.Queue(2*workers+2); s.ex=ThreadPoolExecutor(workers); s.stop=False; s.used=set(); s.wait=0.; s.shards=0; s.err=None; s.pre=queue.Queue(1); [threading.Thread(target=t,daemon=True).start() for t in(s.load,s.run)]
    def ready(s): return sorted(f for f in glob.glob(s.d+'/s*.bin') if f not in s.used)
    def load(s):
        """reads and shuffles the next group of shards while the current one is being used; torch does the shuffling because it lets other threads run"""
        try:
            rest=None; g=torch.Generator().manual_seed(int(s.rng.integers(1<<62)))
            while not s.stop:
                f=s.ready(); end=os.path.exists(s.d+'/END')
                while len(f)<s.w and not end and not s.stop: time.sleep(.2); f=s.ready(); end=os.path.exists(s.d+'/END')
                f=f[:s.w]
                if not f: break
                R=np.concatenate(([rest] if rest is not None else [])+[np.fromfile(x,np.uint8).reshape(-1,32) for x in f])
                for x in f: s.used.add(x); s.shards+=1; s.keep or os.remove(x)
                o=torch.randperm(len(R),generator=g).numpy(); m=len(o)//s.B*s.B; rest=R[o[m:]].copy(); s.put((R,o,m),s.pre); del R,o
            s.put(None,s.pre)
        except BaseException as e: s.err=e; s.put(None,s.pre)
    def run(s):
        while not s.stop:
            try: x=s.pre.get(timeout=.5)
            except queue.Empty: continue
            if x is None: s.put(None); return
            R,o,m=x
            for i in range(0,m,s.B): s.put(s.ex.submit(make,R,o[i:i+s.B]))
            del x,R,o
    def put(s,x,q=None):
        while not s.stop:
            try: return (q or s.Q).put(x,timeout=.5)
            except queue.Full: pass
    def next(s):
        t=time.time(); x=s.Q.get(); h=x.result() if x is not None else None; s.wait+=time.time()-t   # time without a batch to train on
        if x is None:
            if s.err: raise s.err
            return None
        return dev(h)
def spec(x):
    n,_,kv=x.partition(':'); a=dict(name=n,l1=512,threats=True,pp=True,head='flat',l2=32,loops=1,buckets='pc16',lr=1.5e-3,seed=1)
    for y in filter(None,kv.split(',')): k,_,v=y.partition('='); assert k in a,k; a[k]=type(a[k])(v)
    return types.SimpleNamespace(**a)
@torch.no_grad()
def fit(n):
    """Keep every weight inside what the engine's 8-bit storage can hold (scales in src/c6_eval.cpp), so nothing has to be cut off after training."""
    if n.rest is not None: n.rest.clamp_(-127/181,127/181)
    for shared,own in (('l2s','l2'),('l3s','l3')):
        if hasattr(n,own): w,g=getattr(n,own),getattr(n,shared); w.copy_((w+g).clamp_(-127/64,127/64)-g)
def step(nets,opts,arms,b,f):
    tg=T.target(b); L=[]
    for a,n,o in zip(arms,nets,opts):
        for g in o.param_groups: g['lr']=a.lr*f
        l=T.loss_fn(n(b),tg); o.zero_grad(set_to_none=True); l.backward(); o.step(); fit(n); L.append(l.detach())
    return torch.stack(L)
def main():
    p=argparse.ArgumentParser(); A=p.add_argument; A('arms',nargs='+'); A('--data',required=True); A('--out',required=True); A('--total',type=float,required=True); A('--stop',type=float,default=0); A('--finish',type=float,default=0); A('--batch',type=int,default=16384); A('--window',type=int,default=4); A('--workers',type=int,default=3)
    A('--keep',action='store_true'); A('--save-min',type=float,default=10); A('--max-hours',type=float,default=0); A('--seed',type=int,default=1); A('--val',default=''); A('--report',type=int,default=1000); a=p.parse_args(); x=H+'/total.txt'; a.total=float(open(x).read()) if a.total==25e9 and os.path.exists(x) else a.total; os.makedirs(a.out,exist_ok=True)   # total.txt: a longer full run, decided while the pod script was already running; torch.set_float32_matmul_precision('high')
    arms=[spec(x) for x in a.arms]; nets=[];opts=[]
    for x in arms: torch.manual_seed(x.seed); nets.append(Net(x).cuda()); opts.append(torch.optim.Adam(nets[-1].parameters(),lr=x.lr,fused=True))
    say=lambda **k:(print(json.dumps(k),flush=True),open(a.out+'/log.jsonl','a').write(json.dumps(k)+'\n')); sp=a.out+'/state.pt'; done=0
    if os.path.exists(sp):
        S=torch.load(sp,map_location='cpu',weights_only=True); assert S['batch']==a.batch and S['total']==a.total,'state.pt belongs to a run with another batch size or total'
        for x,n,o in zip(arms,nets,opts): assert x.name in S['nets'],f'{x.name} is not in state.pt'; assert S['spec'][x.name]==vars(x),f'{x.name} was started with other settings'; n.load_state_dict(S['nets'][x.name]); 'opts' in S and o.load_state_dict(S['opts'][x.name])   # a light checkpoint has no optimizer memory
        done=S['done']; del S; say(resumed_at=done)
    def save():
        torch.save(dict(done=done,batch=a.batch,total=a.total,nets={x.name:n.state_dict() for x,n in zip(arms,nets)},opts={x.name:o.state_dict() for x,o in zip(arms,opts)},spec={x.name:vars(x) for x in arms}),sp+'.tmp'); os.replace(sp+'.tmp',sp)
    halt=[False]; [signal.signal(s,lambda *_:halt.__setitem__(0,True)) for s in(signal.SIGTERM,signal.SIGINT)]
    B=a.batch; steps=int(a.total//B); last=min(steps,int((a.stop or a.total)//B)); i=done//B; i0=i; S=Stream(a.data,B,a.window,a.workers,a.seed+i,a.keep); curve=lambda i:min(1,(i+1)/500)*(.01+.99*.5*(1+math.cos(math.pi*min(1,i/steps)))); run=torch.zeros(len(arms),device='cuda'); c=0; t0=tl=ts=time.time()
    while i<last and not halt[0]:
        b=S.next()
        if b is None: say(note='the data ended early',positions=i*B); break
        run+=step(nets,opts,arms,b,curve(i)); i+=1; c+=1; done=i*B
        if c==a.report or i==last:
            v=run.tolist(); n=time.time(); assert all(math.isfinite(x) for x in v),'training diverged'; say(positions=done,millions_s=round(c*B/(n-tl)/1e6,3),waiting='%.0f%%'%(100*S.wait/(n-tl)),shards=S.shards,lr=round(curve(i),4),**{x.name:round(y/c,6) for x,y in zip(arms,v)}); run.zero_(); c=0; tl=n; S.wait=0.
        if time.time()-ts>60*a.save_min: save(); ts=time.time()
        if a.max_hours and time.time()-t0>3600*a.max_hours: say(note='time limit'); break
    save(); V=np.fromfile(a.val or a.data+'/val.bin',np.uint8).reshape(-1,32) if os.path.exists(a.val or a.data+'/val.bin') else None
    fin=not halt[0] and i<steps and a.finish>0
    if fin:   # finishing copy: the decay starts from the current rate; state.pt is not touched again
        m=int(a.finish//B); f0=curve(i)
        for k in range(m):
            b=S.next()
            if b is None or halt[0]: break
            step(nets,opts,arms,b,f0*(.01+.99*.5*(1+math.cos(math.pi*k/m))))
    S.stop=True
    if not halt[0] and (fin or i>=steps):
        for x,n in zip(arms,nets):
            tag=f"{x.name}-{done/1e9:.4g}B"; n.save(f'{a.out}/{tag}.c6p.tmp'); os.replace(f'{a.out}/{tag}.c6p.tmp',f'{a.out}/{tag}.c6p'); say(finished=tag,val=T.validate(n,V,x,min(1<<20,len(V)))[-1] if V is not None else None)
    say(stopped_at=done,hours=round((time.time()-t0)/3600,3))
if __name__=='__main__': main()
