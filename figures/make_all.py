"""Draws every figure of the paper into figures/output/. Usage: python figures/make_all.py"""
import pathlib
import runpy

HERE = pathlib.Path(__file__).resolve().parent
for name in ['fig1_problem', 'fig2_skeleton_co021', 'fig3_benchmark', 'fig4_method', 'fig5_main_results',
             'fig6_references_ablations', 'fig7_robustness', 'fig8_theory']:
    print('--', name, flush=True)
    runpy.run_path(str(HERE / f'{name}.py'), run_name='__main__')
