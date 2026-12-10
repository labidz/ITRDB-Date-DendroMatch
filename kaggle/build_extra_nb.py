"""Builds dendro_extras.ipynb: one CPU-only Kaggle run with the full study's output attached as input
(leakage subsets for Tracks A and B, benchmark description, snapshot reproducibility, site table for the map)."""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', 'src')  # repository layout: code in src/
CODE = '/kaggle/working/extra_code'


def src(text):
    return text.splitlines(keepends=True)


def code(text):
    return dict(cell_type='code', metadata={}, execution_count=None, outputs=[], source=src(text))


MD = """# Learned tree-ring dating: extra checks for the paper
Runs on CPU with the output of the full-study notebook attached as input. (A) primary comparisons on queries with no
near-copy in the reference sites (Track A and Track B); (B) benchmark description; (C) re-download of the ITRDB files,
checksum comparison with the frozen snapshot, re-run of prep and comparison of the regenerated queries; (D) site table
for the benchmark map."""

setup = (f"import os, glob\nos.makedirs('{CODE}', exist_ok=True)\nos.makedirs('/kaggle/working/extra', exist_ok=True)\n"
         "print(sorted(glob.glob('/kaggle/input/**/all_queries.csv.gz', recursive=True)))\n"
         "print(sorted(glob.glob('/kaggle/input/**/code/*.py', recursive=True)))\n"
         "!nproc; free -g | head -n 2\n")
cells = [dict(cell_type='markdown', metadata={}, source=src(MD)), code(setup)]
for n in ['dfs_extra.py', 'dhc.py', 'dfs.py', 'dfs_analyse.py']:
    cells.append(code(f'%%writefile {CODE}/{n}\n' + open(os.path.join(SRC, n)).read()))
cells.append(code(f'!cd {CODE} && DFS_PREP_WORKERS=4 python -u -W ignore dfs_extra.py 2>&1 | '
                  f'tee /kaggle/working/extra/extra_log.txt\n'))
nb = dict(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                                 'language_info': {'name': 'python'}}, nbformat=4, nbformat_minor=5)
with open(os.path.join(HERE, 'dendro_extras.ipynb'), 'w') as f:
    json.dump(nb, f, indent=1)
print('dendro_extras.ipynb written', sum(len(''.join(c['source'])) for c in cells), 'characters')
