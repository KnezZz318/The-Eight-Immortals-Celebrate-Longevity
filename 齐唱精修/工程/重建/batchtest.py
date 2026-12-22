from pathlib import Path
import subprocess as sp,sys
d=Path(__file__).resolve().parent
print('READY',flush=True)
for test in ['takes','guard','listen','plots','pagecheck']:
 sp.run([sys.executable,'-B','-u',str(d/(test+'.py'))],check=True,cwd=d)
 print(test,'ok',flush=True)
print('FINISHED',flush=True)
