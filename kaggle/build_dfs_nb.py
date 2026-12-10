"""Builds the Kaggle notebooks for the full study (GPU T4 x2):
dendro_fullstudy_smoke.ipynb (tiny settings, every 40th query) and dendro_fullstudy.ipynb (the real run)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', 'src')  # repository layout: code in src/
CODE = '/kaggle/working/dfs/code'


def src(text):
    return text.splitlines(keepends=True)


def code(text):
    return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=src(text))


files = {n: open(os.path.join(SRC, n)).read() for n in ['dhc.py', 'dfs.py', 'dfs_analyse.py']}

MD = """# Learned tree-ring dating: full benchmark study{tag}
ITRDB raw ring widths. Track A: unseen 5-degree regions of Europe and North America (same split and queries as the
kill test). Track B: unseen continents (Asia, South America, Africa, Oceania), zero-shot. Track C: dating with a prior
(101- and 41-year windows). Methods: 16 classical variants, distance-weighted pooling, GBM-Rank (LightGBM), Siamese-CNN,
DendroMatch (5 seeds each where learned); ablations and sensitivity (3 seeds, short schedule); robustness to noise,
missing and false rings and to the number of references; leakage audit; efficiency; failure analysis; extreme-value
theory test. Protocol: results/dendro_fullstudy/protocol.md."""

LAUNCH = r'''import os, subprocess, time
os.chdir('{code}')
env = dict(os.environ, PYTHONWARNINGS='ignore', OMP_NUM_THREADS='1')
logs = {{k: f'/kaggle/working/dfs/log_{{k}}.txt' for k in ['gpu0', 'gpu1', 'cpu']}}
procs = {{'gpu0': subprocess.Popen(f'python -u dfs.py gpu 0 > {{logs["gpu0"]}} 2>&1', shell=True, env=env),
         'gpu1': subprocess.Popen(f'python -u dfs.py gpu 1 > {{logs["gpu1"]}} 2>&1', shell=True, env=env),
         'cpu': subprocess.Popen(f'python -u dfs.py cpu > {{logs["cpu"]}} 2>&1', shell=True, env=env)}}
seen = {{k: 0 for k in procs}}
t0 = time.time()
while True:
    for k in procs:
        try:
            lines = open(logs[k]).read().splitlines()
        except FileNotFoundError:
            lines = []
        for ln in lines[seen[k]:]:
            print(f'[{{k}}] {{ln}}', flush=True)
        seen[k] = len(lines)
    if all(p.poll() is not None for p in procs.values()):
        break
    time.sleep({poll})
print('exit codes', {{k: p.returncode for k, p in procs.items()}}, f'{{(time.time() - t0) / 60:.1f}} min', flush=True)
'''


def build(quick, stride, name, poll):
    tag = ' (smoke test: tiny settings)' if quick else ''
    setup = (f"import os\nos.environ['DFS_QUICK'] = '{1 if quick else 0}'\nos.environ['DFS_QSTRIDE'] = '{stride}'\n"
             "os.environ['DFS_OUT'] = '/kaggle/working/dfs'\nos.environ['DFS_DATA'] = '/tmp/dfs_data'\n"
             "os.environ['DFS_PREP_WORKERS'] = '4'\nos.environ['DFS_CPU_WORKERS'] = '2'\n"
             f"os.makedirs('{CODE}', exist_ok=True)\nos.makedirs('/tmp/dfs_data', exist_ok=True)\n"
             '!pkill -f "dfs.py gp[u]"; pkill -f "dfs.py cp[u]"; nvidia-smi -L; nproc; free -g | head -n 2; '
             'python -c "import torch, lightgbm, numpy, scipy, pandas; print(torch.__version__, torch.cuda.device_count(), '
             'lightgbm.__version__, numpy.__version__, scipy.__version__, pandas.__version__)"\n')
    cells = [dict(cell_type='markdown', metadata={}, source=src(MD.format(tag=tag))), code(setup)]
    for n in ['dhc.py', 'dfs.py', 'dfs_analyse.py']:
        cells.append(code(f'%%writefile {CODE}/{n}\n' + files[n]))
    cells.append(code(f'!cd {CODE} && python -u dfs.py download 2>&1 | tail -n 12 && '
                      f'python -u -W ignore dfs.py prep 2>&1 | tail -n 4\n'))
    cells.append(code(LAUNCH.format(code=CODE, poll=poll)))
    cells.append(code(f'!cd {CODE} && python -u -W ignore dfs.py analyse 2>&1 | tee /kaggle/working/dfs/analyse_log.txt\n'))
    nb = dict(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                     'language_info': {'name': 'python'}}, nbformat=4, nbformat_minor=5)
    with open(os.path.join(HERE, name), 'w') as f:
        json.dump(nb, f, indent=1)
    print(name, 'written', sum(len(''.join(c['source'])) for c in cells), 'characters')


build(True, 40, 'dendro_fullstudy_smoke.ipynb', 10)
build(False, 1, 'dendro_fullstudy.ipynb', 60)
