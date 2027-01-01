"""smoke.py ENGINE NAME: UCI checks a release must pass, run from another folder."""
import subprocess,sys,time
p=subprocess.Popen([sys.argv[1]],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,cwd='/',bufsize=1); bad=[]
def say(x): p.stdin.write(x+'\n'); p.stdin.flush()
def until(k):
    out=[]
    for l in p.stdout:
        out.append(l.strip())
        if l.startswith(k): return out
    raise SystemExit(f'engine ended (code {p.wait()}) before "{k}"')
def need(ok,what): print('PASS:' if ok else 'FAIL:',what); ok or bad.append(what)
def best(cmd,lo,hi,what):
    t=time.time(); say(cmd); o=until('bestmove'); d=time.time()-t; m=o[-1].split()[1]; need(len(m) in(4,5) and m!='0000' and lo<=d<=hi,f'{what}: {m} after {d:.2f} s'); return o
say('uci'); o=until('uciok'); need(f'id name {sys.argv[2]}' in o,'name is '+sys.argv[2]); opts={l.split(' name ')[1].split(' type ')[0] for l in o if l.startswith('option')}
need({'Hash','Threads','SyzygyPath','EvalFile','Move Overhead','MultiPV','Ponder','UCI_Chess960'}<=opts and not any('Pilot' in x or 'C6' in x for x in opts),f'{len(opts)} options, no experimental ones')
say('setoption name Hash value 64'); say('setoption name SyzygyPath value <empty>'); say('isready'); until('readyok'); say('position startpos moves e2e4')
best('go wtime 60000 btime -1000 winc 1000 binc 1000',0,1,'own clock below zero'); best('go wtime -1000 btime 60000 winc 0 binc 0',0,8,"opponent's clock below zero"); best('go btime 200 wtime 200',0,.2,'0.2 s left'); best('go movetime 300',.1,.45,'0.3 s per move')
say('go ponder wtime 60000 btime 60000'); time.sleep(.4); need(p.poll() is None,'still thinking while pondering'); best('stop',0,.3,'stopped pondering'); say('go ponder wtime 3000 btime 3000'); time.sleep(.3); best('ponderhit',0,2,'ponderhit')
say('setoption name EvalFile value /does/not/exist'); o=best('go nodes 20000',0,3,'a wrong EvalFile keeps the old net'); need(any('error' in l for l in o),'a wrong EvalFile is reported')
say('setoption name EvalFile value <embedded>'); say('setoption name Threads value 4'); say('isready'); until('readyok'); best('go movetime 500',.3,.8,'four threads'); say('setoption name UCI_Chess960 value true'); say('position fen bqnb1rkr/pp3ppp/3ppn2/2p5/5P2/P2P4/NPP1P1PP/BQ1BNRKR w HFhf - 2 9'); best('go nodes 50000',0,3,'Chess960')
say('position fen 7k/5Q2/6K1/8/8/8/8/8 b - - 0 1'); say('go depth 5'); need(until('bestmove')[-1].split()[1]=='0000','stalemate gives no move'); say('quit'); need(p.wait(5)==0,'clean exit'); sys.exit(bool(bad))
