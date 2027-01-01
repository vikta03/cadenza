"""Download binpack datasets as random pieces, so training sees every collection mixed from the start.
  fetch.py list                          show the catalogue
  fetch.py SPOOL [--piece MB --jobs N --max-waiting N --pieces N --seed N --sets a,b]
Every chunk belongs to exactly one piece (the one its header starts in): nothing is lost or fetched twice.
SPOOL/state.json remembers finished pieces, so a restart continues. Writes SPOOL/DONE at the end."""
import argparse,concurrent.futures as cf,json,os,random,re,sys,threading,time,urllib.request
H='https://huggingface.co'; UA={'User-Agent':'dataset-fetch/1.0'}
# games never overlap between these sets: the BT6 set covers 2023-04 to 2024-02, "hist" the later months
SETS={'bt6':('xushawn/train-binpacks-bt6',lambda n:'.q.' in n),
      'hist':('xushawn/test80-bt4-relabel',lambda n:'histfix.q.' in n and re.search('2024-0[3-9]',n)),
      'uho':('vondele/master-binpacks_relabel',lambda n:'nodes5000pv2_UHO' in n and '.q.' in n),
      'dfrc':('vondele/master-binpacks_relabel',lambda n:'dfrc' in n and '.q.' in n),
      'fish':('vondele/master-binpacks_relabel',lambda n:'fishpack32' in n and '.q.' in n),
      'wrong':('vondele/master-binpacks_relabel',lambda n:'wrongIsRight' in n and '.q.' in n),
      'multi':('vondele/master-binpacks_relabel',lambda n:'multinet' in n and '.q.' in n)}
MAX=64<<20
def catalogue(names):
    out=[]
    for s in names:
        repo,ok=SETS[s]; url=f'{H}/api/datasets/{repo}/tree/main?recursive=true&limit=1000'; files=[]
        while url:
            r=urllib.request.urlopen(urllib.request.Request(url,headers=UA),timeout=30); files+=json.loads(r.read()); m=re.search(r'<([^>]+)>;\s*rel="next"',r.headers.get('Link') or ''); url=m[1] if m else None
        n=sorted((x['path'],x['size']) for x in files if x['type']=='file' and x['path'].endswith('.binpack') and ok(x['path']))
        whole={p for p,_ in n if '.part_' not in p}   # some files exist both whole and in parts
        out+=[(s,f'{H}/datasets/{repo}/resolve/main/{p}',z) for p,z in n if not ('.part_' in p and re.sub(r'\.part_\d+','',p) in whole)]
    return out
def get(url,a,b,tries=6):
    for t in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url,headers={**UA,'Range':f'bytes={a}-{b-1}'}),timeout=60) as r:
                if r.status!=206: raise IOError(f'status {r.status}, wanted a part of the file')
                d=r.read()
            if len(d)==b-a: return d
            raise IOError(f'got {len(d)} of {b-a} bytes')
        except Exception as e:
            err=e; time.sleep(min(30,2**t))
    raise err
size=lambda d,i:int.from_bytes(d[i+4:i+8],'little')
def first(d,i=0,end=None):
    """offset of the first real chunk header at or after i: its size must lead to another header (or the end of the file)"""
    while (i:=d.find(b'BINP',i))>=0:
        j=i; good=0
        while j+8<=len(d) and d[j:j+4]==b'BINP' and 34<=size(d,j)<MAX: j+=8+size(d,j); good+=1
        if good>=2 or (good and (j==end or j>=len(d))): return i
        i+=1
    return -1
def piece(url,z,a,b):
    """all chunks whose header starts in [a,b)"""
    extra=4<<20; d=get(url,a,min(z,b+extra)); eof=z-a; i=first(d,0,eof) if a else 0
    if i<0 or a+i>=b: return b''
    assert d[i:i+4]==b'BINP',url; j=i
    while a+j<b and j+8<=len(d):
        assert d[j:j+4]==b'BINP',f'broken chain at {a+j} in {url}'; n=j+8+size(d,j)
        if n>len(d):
            if a+n>z: break                    # the file itself ends in the middle of a chunk
            d+=get(url,a+len(d),a+n)
        j=n
    return d[i:j]
def main():
    p=argparse.ArgumentParser(); A=p.add_argument; A('spool'); A('--piece',type=float,default=128); A('--jobs',type=int,default=12); A('--max-waiting',type=int,default=24); A('--pieces',type=int,default=0); A('--seed',type=int,default=1); A('--sets',default='bt6,hist'); A('--epochs',type=int,default=1); a=p.parse_args()
    if a.spool=='list':
        c=catalogue(SETS); 
        for s in SETS: f=[x for x in c if x[0]==s]; print(f'{s:6s} {len(f):3d} files {sum(x[2] for x in f)/1e9:7.1f} GB  '+', '.join(sorted({m[0] for x in f if (m:=re.search(r"20\d\d-\d\d",x[1]))})))
        return
    os.makedirs(a.spool,exist_ok=True); st=os.path.join(a.spool,'state.json'); P=int(a.piece*(1<<20)); c=catalogue(a.sets.split(',')); key=dict(piece=P,seed=a.seed,sets=a.sets,files=[(u,z) for _,u,z in c]); done=set()
    if os.path.exists(st):
        o=json.load(open(st)); assert json.loads(json.dumps(key))==o['key'],'SPOOL belongs to a run with other settings'; done=set(o['done'])
    todo=[]
    for e in range(a.epochs): t=[(i,s) for i,(_,_,z) in enumerate(c) for s in range(0,z,P)]; random.Random(a.seed+e).shuffle(t); todo+=t   # a later round filters differently: other random decisions
    todo=todo[:a.pieces or None]; lock=threading.Lock(); t0=time.time(); got=[0]; stop=threading.Event()
    print(f'{len(c)} files, {sum(z for _,_,z in c)/1e9:.0f} GB, {len(todo)} pieces, {len(done)} already done',flush=True)
    def one(k):
        i,s=todo[k]; 
        if k in done or stop.is_set(): return
        while sum(n.endswith('.binpack') for n in os.listdir(a.spool))>=a.max_waiting:
            if stop.wait(.3): return
        d=piece(c[i][1],c[i][2],s,min(c[i][2],s+P)); f=os.path.join(a.spool,f'p{k:06d}')
        if d:
            with open(f+'.part','wb') as h: h.write(d)
            os.rename(f+'.part',f+'.binpack')
        with lock:
            done.add(k); got[0]+=len(d); json.dump(dict(key=key,done=sorted(done)),open(st+'.new','w')); os.replace(st+'.new',st)
            if len(done)%20==0: print(f'{len(done)}/{len(todo)} pieces, {got[0]/1e9:.1f} GB, {got[0]/1e6/(time.time()-t0):.0f} MB/s',flush=True)
    bad=0
    with cf.ThreadPoolExecutor(a.jobs) as ex:
        fs={ex.submit(one,k):k for k in range(len(todo))}
        for f in cf.as_completed(fs):
            if f.exception():
                bad+=1; print(f'piece {fs[f]} given up: {f.exception()!r}',flush=True)
                if bad>max(5,len(todo)//50): stop.set(); print('too many failures, stopping',flush=True); break
    if stop.is_set(): sys.exit(1)
    open(os.path.join(a.spool,'DONE'),'w').close(); print(f'finished: {got[0]/1e9:.2f} GB in {time.time()-t0:.0f} s, {bad} pieces given up',flush=True)
if __name__=='__main__': main()
