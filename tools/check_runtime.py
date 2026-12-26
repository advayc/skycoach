"""Check recurrent execution and benchmark the split decision and placement paths."""
from app.policy import Policy,initial
from app import ROOT
import numpy as np,time
def main():
    o=dict(np.load(ROOT/'.cache/policy.npz'))
    for threads in (1,2,3):
        p=Policy(threads=threads)
        for b in [1,4,8]:
            hist=initial(b)
            log=[]
            for j in range(55):
                t=time.perf_counter()
                r=p.decide([o]*b,hist)
                hist=r.history
                t2=time.perf_counter()
                place=p.positions(r,[r.best(i) for i in range(b)])
                t3=time.perf_counter()
                log.append([(t2-t)*1e3/b,(t3-t2)*1e3/b])
            print(threads,b,'ms',np.percentile(log[5:],[50,95],axis=0).round(3),'scores',r.scores[0].round(4),'tile',place[0].argmax(),flush=True)
if __name__=='__main__':main()
