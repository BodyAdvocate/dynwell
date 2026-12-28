"""Собрать отчёт из figures/ и results/: reports/DynWell_report.md, .docx, .html.

  python scripts/build_report.py
"""
import os
import sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from dynwell import report

if __name__ == '__main__':
    files, how = report.build(ROOT)
    print('report:', *[os.path.relpath(f, ROOT) for f in files], f'(html: {how})', sep='\n  ')
