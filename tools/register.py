"""register.py VERSION FOLDER: adds or updates "Cadenza VERSION" in Cute Chess (512 MB hash, no tablebases); every other entry stays as it is."""
import json,os,shutil,sys,time
from pathlib import Path
ver,d=sys.argv[1:3]; f=Path.home()/'.config/cutechess/engines.json'; E=json.loads(f.read_text()) if f.exists() else []; old=json.loads(json.dumps(E)); name=f'Cadenza {ver}'
if f.exists(): shutil.copy2(f,f.with_name(f'{f.name}.bak_{time.strftime("%Y%m%d_%H%M%S")}_cadenza{ver}'))
spin=lambda n,v,a,b,x:dict(alias='',default=v,max=b,min=a,name=n,type='spin',value=x); check=lambda n,v:dict(alias='',default=v,name=n,type='check',value=v); text=lambda n,t,v:dict(alias='',default=v,name=n,type=t,value=v)
e=dict(command=f'{d}/cadenza-{ver}',name=name,options=[spin('Hash',64,1,32768,512),spin('Threads',1,1,256,1),spin('Move Overhead',30,0,5000,30),spin('MultiPV',1,1,256,1),check('Ponder',False),check('AdaptiveTime',True),spin('Contempt',0,-100,100,0),check('UCI_Chess960',False),
  text('SyzygyPath','folder','<empty>'),spin('SyzygyProbeDepth',1,1,100,1),spin('SyzygyProbeLimit',7,0,7,7),check('Syzygy50MoveRule',True),text('EvalFile','file','<embedded>'),text('NetPath','file','<embedded>')],protocol='uci',stderrFile='',timeoutScaleFactor=1,variants=['standard','fischerandom'],workingDirectory=d)
at=[i for i,x in enumerate(E) if x.get('name')==name]
if at: E[at[0]]=e
else: E.insert(next((i for i,x in enumerate(E) if x.get('name','').startswith('Cadenza ')),len(E)),e)
t=f.with_name(f'{f.name}.{os.getpid()}.tmp'); t.write_text(json.dumps(E,indent=4,ensure_ascii=False)+'\n'); t.replace(f); new=json.loads(f.read_text())
assert [x for x in new if x['name']!=name]==[x for x in old if x['name']!=name],'another entry changed'; print(f'PASS: {name} is in Cute Chess ({len(old)} -> {len(new)} entries, the others unchanged)')
