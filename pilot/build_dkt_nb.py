"""Builds dendro_killtest.ipynb: pre-registered kill test of learned tree-ring dating (Kaggle, GPU T4 x2)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', 'src')  # repository layout: code in src/


def src(text):
    return text.splitlines(keepends=True)


def code(text):
    return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=src(text))


files = {n: open(os.path.join(SRC if n == 'dhc.py' else HERE, n)).read() for n in ['dhc.py', 'dkt.py']}

md = """# Pre-registered kill test: learned tree-ring dating vs classical crossdating
ITRDB raw ring widths (Europe, USA, Canada, Mexico). 5-degree regional blocks split 60/20/20 into train / validation /
test. Task: date a 50-ring piece of a tree from an unseen region against the 20 nearest same-genus site chronologies.
Baselines: 16 classical variants (TBP, Hollstein, spline + AR, fused; max, mean, Stouffer, regional master) and a
no-learning distance-weighted pooling (lambda chosen on validation). Model: learned matcher (classical statistics +
learned CNN correlation features + learned reference pooling), 3 seeds, epoch chosen on validation.
PASS: model >= best classical + 5 points and >= pooling + 2 points (site-bootstrap CI lower bounds > 0);
PARTIAL: only the first; KILL: otherwise."""

launch = r'''import os, subprocess, time
os.chdir('/kaggle/working/dhc')
procs = {}
for g, seeds in {0: '0,2', 1: '1'}.items():
    env = dict(os.environ, DKT_GPU=str(g), DKT_SEEDS=seeds, PYTHONWARNINGS='ignore', OMP_NUM_THREADS='1')
    procs[g] = subprocess.Popen(f'python -u dkt.py train > /kaggle/working/dkt/train_gpu{g}.log 2>&1', shell=True, env=env)
env = dict(os.environ, DHC_WORKERS='2', PYTHONWARNINGS='ignore', OMP_NUM_THREADS='1')
rc = subprocess.call('python -u dkt.py baselines > /kaggle/working/dkt/baselines_log.txt 2>&1', shell=True, env=env)
print('baselines exit code', rc)
print(open('/kaggle/working/dkt/baselines_log.txt').read()[-600:], flush=True)
seen = {0: 0, 1: 0}
while True:
    for g in procs:
        lines = open(f'/kaggle/working/dkt/train_gpu{g}.log').read().splitlines()
        for ln in lines[seen[g]:]:
            print(f'[gpu{g}] {ln}', flush=True)
        seen[g] = len(lines)
    if all(p.poll() is not None for p in procs.values()):
        break
    time.sleep(30)
print('training exit codes', {g: p.returncode for g, p in procs.items()})
'''

cells = [
    dict(cell_type='markdown', metadata={}, source=src(md)),
    code('!pkill -f "dkt.py trai[n]"; mkdir -p /kaggle/working/dhc /kaggle/working/dkt && nvidia-smi -L && nproc && '
         'free -g | head -n 2 && python -c "import torch, numpy, scipy, pandas; print(torch.__version__, '
         'torch.cuda.device_count(), numpy.__version__, scipy.__version__, pandas.__version__)"\n'),
    code('%%writefile /kaggle/working/dhc/dhc.py\n' + files['dhc.py']),
    code('%%writefile /kaggle/working/dhc/dkt.py\n' + files['dkt.py']),
    code('!cd /kaggle/working/dhc && python -u dhc.py download 2>&1 | tail -n 6\n'),
    code('!cd /kaggle/working/dhc && python -u -W ignore dkt.py prep 2>&1 | tee /kaggle/working/dkt/prep_log.txt\n'),
    code(launch),
    code('!cd /kaggle/working/dhc && python -u -W ignore dkt.py analyse 2>&1 | tee /kaggle/working/dkt/analyse_log.txt\n'),
]
nb = dict(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                 'language_info': {'name': 'python'}}, nbformat=4, nbformat_minor=5)
with open(os.path.join(HERE, 'dendro_killtest.ipynb'), 'w') as f:
    json.dump(nb, f, indent=1)
print('written', sum(len(''.join(c['source'])) for c in cells), 'characters')
