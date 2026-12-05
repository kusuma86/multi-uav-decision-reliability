"""Rerun additional simulations in a separate output tree; never overwrite archives."""
import argparse,os,shutil,subprocess,sys
import pandas as pd
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=Path('generated/additional_experiments'));p.add_argument('--experiments',nargs='+',type=int,choices=range(5,12),default=list(range(5,12)));a=p.parse_args()
root=Path(__file__).resolve().parents[1];src=root/'additional_experiments';out=a.output.resolve()
if out.exists() or src in out.parents:raise SystemExit('Choose a new output directory outside the archived source tree')
shutil.copytree(src,out)
env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',MPLBACKEND='Agg')
names={5:'05_score_attribution.py',6:'06_temporal_correlation.py',7:'07_symmetric_bias.py',8:'08_resource_sensitivity.py',9:'09_spatial_robustness.py',10:'10_temporal_resource.py',11:'11_scalability.py'}
def compare(rel):
    a=pd.read_csv(src/rel);b=pd.read_csv(out/rel)
    pd.testing.assert_frame_equal(a,b,check_exact=False,atol=1e-10,rtol=1e-10)
    print('MATCH',rel,flush=True)
for i in a.experiments:
    folder=Path(f'Revision_E{i:02}')
    outputs=['runs.csv','summary.csv','bootstrap.csv' if i==5 else 'paired.csv']
    for n in outputs+(['timing.csv','timing_summary.csv'] if i==11 else []): (out/folder/n).unlink(missing_ok=True)
    subprocess.run([sys.executable,str(out/folder/names[i])],cwd=out,env=env,check=True)
    for n in outputs:compare(folder/n)
    if i==5:
        rel=Path('Revision_Audit/E05_extended.csv');(out/rel).unlink(missing_ok=True)
        subprocess.run([sys.executable,str(out/'Revision_Audit/e05_extended.py')],cwd=out,env=env,check=True);compare(rel)
    if i==11:
        assert len(pd.read_csv(out/folder/'timing.csv'))==14400
        print('Timing regenerated; absolute timing is machine-dependent and not compared numerically.')
print('Generated results:',out)
