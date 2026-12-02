"""Compila o relatório final com pdfLaTeX, latexmk ou Tectonic.

Uso: python relatorio/compilar.py
As figuras já estão incluídas; este script não executa treinamento.
"""
from pathlib import Path
import argparse
import shutil
import subprocess

base = Path(__file__).resolve().parent
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--engine', choices=('auto', 'pdflatex', 'latexmk', 'tectonic'), default='auto')
args = parser.parse_args()
engines = {name: shutil.which(name) for name in ('pdflatex', 'latexmk', 'tectonic')}
engine = next((name for name, executable in engines.items() if executable), None) if args.engine == 'auto' else args.engine
if not engine or not engines[engine]:
    raise SystemExit("Instale Tectonic ou uma distribuição LaTeX, ou abra os arquivos no Overleaf.")

source = 'relatorio.tex'
if engine == 'tectonic':
    commands = [[engines[engine], '--keep-logs', source]]
elif engine == 'latexmk':
    commands = [[engines[engine], '-pdf', '-interaction=nonstopmode', '-halt-on-error', source]]
else:
    commands = [[engines[engine], '-interaction=nonstopmode', '-halt-on-error', source]] * 3
for command in commands:
    subprocess.run(command, cwd=base, check=True)
# The former compact entry now uses the same final six-page content.
shutil.copyfile(base / 'relatorio.pdf', base / 'relatorio_compacto.pdf')
print('Gerado:', base / 'relatorio.pdf')
