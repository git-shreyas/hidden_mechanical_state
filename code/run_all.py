"""usage: run_all.py first last job [job ...]; 8 processes, one thread each"""
import subprocess as sp, sys, os
from concurrent.futures import ThreadPoolExecutor as T
a,b=int(sys.argv[1]),int(sys.argv[2]); env=dict(os.environ,OMP_NUM_THREADS='1',VECLIB_MAXIMUM_THREADS='1')
def go(q): r=sp.run([sys.executable,'exp_id.py',q[0],str(q[1])],env=env,capture_output=True,text=True); print(*q,'ok' if r.returncode==0 else 'FAILED '+r.stderr[-400:],flush=True)
list(T(8).map(go,[(j,s) for j in sys.argv[3:] for s in range(a,b+1)]))
