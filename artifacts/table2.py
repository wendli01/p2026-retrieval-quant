"""Table 2 of the short paper: the check with DL-fitted thresholds -> paper_short/tables/transfer.tex.

Reads results/transfer.json (pipeline/transfer.py).

usage: python artifacts/table2.py [--transfer results/transfer.json] [--out paper_short/tables/transfer.tex]
"""
import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROWS = ("DL calibration", "DL unseen", "TREC-COVID", "50-query", "BEIR top-30", "NeuCLIR", "MIRACL-de")
HEAD = r"""\begin{table}[t]
\caption{The check with DL-fitted thresholds: right calls (wrong of all safe calls) against each set's own verdicts (BEIR: DL's); 50-query: DL verdicts on 50 queries, mean of 200 draws.}
\label{tab:transfer}
\begin{tabular}{@{}lrll@{}}
\toprule
set & configs & top-10 overlap & score error \\
\midrule
"""
FOOT = r"""\bottomrule
\end{tabular}
\end{table}
"""


def num(x):
    return str(x) if isinstance(x, int) else f"{x:.0f}" if x >= 1 else f"{x:.1f}"


def cell(r):
    return "--" if r is None else f"{100 * r['right']:.0f}\\% ({num(r['wrong_safe_calls'])}/{num(r['safe_calls'])})"


def table(T):
    lines = [f"{chr(92) + 'quad ' if k == '50-query' else ''}{k} & {T[k]['configurations']} & {cell(T[k].get('ov10'))} & "
             f"{cell(T[k].get('err'))} \\\\\n" for k in ROWS]
    return HEAD + "".join(lines) + FOOT


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--transfer", type=Path, default=REPO / "results/transfer.json")
    ap.add_argument("--out", type=Path, default=REPO / "paper_short/tables/transfer.tex")
    a = ap.parse_args()
    a.out.write_text(table(json.loads(a.transfer.read_text())["rows"]))
    print("table transfer ->", a.out)


if __name__ == "__main__":
    main()
