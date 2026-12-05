"""Check archived additional experiments and their paired numerical audits."""
from pathlib import Path
import subprocess,sys
import pandas as pd
root=Path(__file__).resolve().parents[1]/'additional_experiments'
for i,n in enumerate([840,2160,5400,6720,3840,8640,17280],5):
    d=pd.read_csv(root/f'Revision_E{i:02}'/'runs.csv'); assert len(d)==n; print(f'PASS {i:02}: {len(d)} records',flush=True)
x=pd.read_csv(root/'Revision_Audit/E05_extended.csv'); assert len(x)==3360; assert x.objective_fail.eq(0).all(); assert x[x.solver=='lex'].assignment.eq(0).all(); assert x[x.solver=='hungarian'].assignment.sum()==34926
for name in ['Revision_Audit','Audit_E10_E11']:
    subprocess.run([sys.executable,str(root/name/'audit.py')],check=True)
