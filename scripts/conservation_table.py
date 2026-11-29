"""LaTeX table of the entropy-conservation test (EN and FR) from the results of
scripts/conservation_null.py, stored in paper/tables/conservation/.

    python -m scripts.conservation_table
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

SRC = Path('paper/tables/conservation')
OUT = Path('paper/jfec/tables')

ROWS = [  # (group, label EN, label FR, variant, statistic)
    ('A', r'Slope of $\Delta\JJ$ on $\Delta$scale, all episodes',
     r'Pente de $\Delta\JJ$ sur $\Delta$échelle, tous les épisodes', 'base', 'slope'),
    ('B', 'base 0 days before the episode', 'base 0 jour avant l\'épisode', 'base', 'slope_pre0'),
    ('B', 'base 21 days before', 'base 21 jours avant', 'base', 'slope_pre21'),
    ('B', 'base 42 days before', 'base 42 jours avant', 'base', 'slope_pre42'),
    ('B', 'EWMA half-life 30 days', 'demi-vie EWMA 30 jours', 'hl30', 'slope'),
    ('B', 'EWMA half-life 120 days', 'demi-vie EWMA 120 jours', 'hl120', 'slope'),
    ('C', r'$\Delta\JJ/\Delta$scale, five largest episodes',
     r'$\Delta\JJ/\Delta$échelle, cinq plus grands épisodes', 'base', 'top5_ratio'),
    ('C', r'$\Delta\JJ/\Delta$scale, stress minus calm',
     r'$\Delta\JJ/\Delta$échelle, stress moins calme', 'base', 'gap_ratio'),
    ('C', r'Mean $\Delta h(p)$ per episode (nats)',
     r'$\Delta h(p)$ moyen par épisode (nats)', 'base', 'mean_dh'),
]
GROUPS = {
    'A': ('Main statistic (999 draws per null)', 'Statistique principale (999 tirages par témoin)'),
    'B': ('Sensitivity of the slope (999 draws; half-lives: 199)',
          'Sensibilité de la pente (999 tirages ; demi-vies : 199)'),
    'C': ('Other statistics (999 draws)', 'Autres statistiques (999 tirages)'),
}
PANEL = {'sp500': ('S\\&P', 'S\\&P'), 'ff49': ('FF49', 'FF49')}


def num(x: float, fr: bool, d: int = 2) -> str:
    s = f'{x:.{d}f}'
    s = s.replace('.', '{,}') if fr else s
    return s.replace('-', '$-$')


def pv(x: float, fr: bool) -> str:
    return num(x, fr, 3)


def build(fr: bool) -> str:
    s = pd.read_csv(SRC / 'summary.csv')
    k = 1 if fr else 0
    head = (r'\begin{table}[p]\centering\small' '\n'
            + (r'\caption{Conservation de l\'entropie dans les épisodes de crise}'
               if fr else r'\caption{Entropy conservation in crisis episodes}')
            + r'\label{tab:conservation}' '\n'
            r'\resizebox{\linewidth}{!}{%' '\n'
            r'\begin{tabular}{@{}llrrrrr@{}}\toprule' '\n'
            + (r'& & Observé & \multicolumn{2}{c}{Témoin i.i.d.} & \multicolumn{2}{c}{Témoin CCC-FHS} \\'
               if fr else
               r'& & Observed & \multicolumn{2}{c}{i.i.d.\ null} & \multicolumn{2}{c}{CCC-FHS null} \\')
            + '\n' r'\cmidrule(lr){4-5}\cmidrule(lr){6-7}' '\n'
            + (r'& Panel & & moyenne [5\,\%, 95\,\%] & $p$ & moyenne [5\,\%, 95\,\%] & $p$ \\'
               if fr else r'& Panel & & mean [5\%, 95\%] & $p$ & mean [5\%, 95\%] & $p$ \\')
            + r'\midrule' '\n')
    body, last = '', None
    for g, len_, lfr, var, stat in ROWS:
        if g != last:
            if last is not None:
                body += r'\addlinespace' '\n'
            body += r'\multicolumn{7}{@{}l}{\emph{' + GROUPS[g][k] + r'}} \\' '\n'
            last = g
        lab = lfr if fr else len_
        for i, panel in enumerate(('sp500', 'ff49')):
            row = s[(s.panel == panel) & (s.variant == var) & (s.statistic == stat)]
            iid = row[row.null == 'iid'].iloc[0]
            fhs = row[row.null == 'ccc_fhs'].iloc[0]
            # one-sided p in the direction of "between the two nulls": below the
            # i.i.d. null and above the GARCH null for ratios; reversed for dh(p)
            p_iid, p_fhs = ((iid.p_greater, fhs.p_less) if stat == 'mean_dh'
                            else (iid.p_less, fhs.p_greater))
            cells = [lab if i == 0 else '', PANEL[panel][k], num(iid.observed, fr),
                     f'{num(iid.null_mean, fr)} [{num(iid.null_q05, fr)}, {num(iid.null_q95, fr)}]',
                     pv(p_iid, fr),
                     f'{num(fhs.null_mean, fr)} [{num(fhs.null_q05, fr)}, {num(fhs.null_q95, fr)}]',
                     pv(p_fhs, fr)]
            body += ' & '.join(cells) + r' \\' '\n'
    note_en = (r'\par\smallskip\parbox{\linewidth}{\footnotesize By Proposition~\ref{prop:three}, '
               r'$\Delta\sum_i\log\sigma_i-\Delta\JJ=\Delta h(p)$: a slope or ratio of one means '
               r'that the true entropy of returns is unchanged. Episodes as in Figure~\ref{fig:scale} '
               r'(65 on stocks, 61 on industries); slope through the origin over all episodes. '
               r'$p$: one-sided, in the direction of a value between the two nulls (below the i.i.d.\ '
               r'null and above the CCC-FHS null for slopes and ratios, the reverse for $\Delta h$); '
               r'minimum $0.001$ with 999 draws, $0.005$ with 199.}')
    note_fr = (r'\par\smallskip\parbox{\linewidth}{\footnotesize Par la proposition~\ref{prop:three}, '
               r'$\Delta\sum_i\log\sigma_i-\Delta\JJ=\Delta h(p)$ : une pente ou un rapport de un signifie '
               r'que l\'entropie vraie des rendements est inchangée. Épisodes comme dans la '
               r'figure~\ref{fig:scale} (65 sur les actions, 61 sur les secteurs) ; pente par l\'origine '
               r'sur tous les épisodes. $p$ : unilatérale, dans le sens d\'une valeur comprise entre les '
               r'deux témoins (sous le témoin i.i.d.\ et au-dessus du témoin CCC-FHS pour les pentes et '
               r'rapports, l\'inverse pour $\Delta h$) ; minimum $0{,}001$ avec 999 tirages, $0{,}005$ '
               r'avec 199.}')
    tail = (r'\bottomrule' '\n' r'\end{tabular}}' '\n' + (note_fr if fr else note_en)
            + '\n' r'\end{table}' '\n')
    out = head + body + tail
    # raw strings above write apostrophes as \' ; in LaTeX that is an accent
    return out.replace("\\'", "'")


def main() -> None:
    (OUT / 'tab_conservation.tex').write_text(build(False))
    (OUT / 'tab_conservation_fr.tex').write_text(build(True))
    print((OUT / 'tab_conservation.tex').read_text())


if __name__ == '__main__':
    main()
