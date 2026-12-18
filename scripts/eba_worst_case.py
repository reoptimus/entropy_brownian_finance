"""Breuer--Summer exercise on the market leg of the EBA 2025 adverse scenario.

Breuer and Summer (2020, JBF 118, 105886) price the credit leg of the EBA 2016
scenario in nats against the EBA baseline, then search for the worst scenario
*at the same relative entropy* and find a much larger expected loss. This
script does the same for the market leg of the EBA 2025 adverse scenario that
section 7 of the paper prices at about 10.5 nats.

Setting (identical to scripts/eba_nats.py)
-----------------------------------------
Variables: five equity indices (log price changes), two ten-year euro-area
yields (percentage points) and four euro exchange rates (log changes), over
one year. Reference law N(0, S), S the annualised covariance of daily changes
2004-09-06 to 2024-12-31. The EBA scenario fixes equities (-50 %) and rates
(+110 bp DE, +168 bp EU); the exchange rates are left free and completed by
their conditional mean, so the full implied shift is
    d = (d_S, S_FS S_SS^-1 d_S)   and   eta = 1/2 d_S' S_SS^-1 d_S.

Books
-----
A book is an exposure vector x on the variables, with P&L = x' r (linear in
log price changes and in yield changes). Equity exposure: weight per index.
Bond exposure: a ten-year bond of modified duration D (default 8.5), so a
weight b on a yield gives x = -b D / 100 per percentage point.
Books reported: equities (equal weights), bonds (half AAA, half all-ratings),
mixed 30/70, and the "implied book" x* proportional to -S^-1 d, the only book
(up to scale) for which the EBA scenario is itself the worst case.

Worst case at the scenario's own plausibility
---------------------------------------------
Over *all* laws Q with KL(Q || N(0,S)) <= eta, the worst expected P&L of a
linear book is attained by the exponential tilt of the Gaussian (Breuer and
Csiszar 2013), which is N(m, S) with m = -sqrt(2 eta) S x / s, s^2 = x' S x.
Hence
    worst expected loss       L_wc  = sqrt(2 eta) * s
    EBA expected loss         L_eba = -x' d
    loss ratio                L_wc / L_eba  >= 1   (Cauchy--Schwarz)
    efficiency (paper, step 2) = (L_eba / s)^2 / (2 eta) = (L_eba / L_wc)^2
    minimal cost of EBA's loss eta_min = L_eba^2 / (2 s^2)
The ratio equals 1 only for the implied book x*.

Usage (from the repository root, on the machine holding the euro panel):
    python -m scripts.eba_worst_case <unzipped euro panel folder>
Writes paper/tables/eba_worst_case.csv, paper/jfec/eba_worst_case_numbers.tex and
paper/jfec/francais/eba_worst_case_numbers_fr.tex (LaTeX macros read by the EN
and FR papers). Runtime: a few seconds.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.eba_nats import EQ, FX, RT, SHOCK, cov_daily, load_levels

VARS = EQ + RT + FX


# --------------------------------------------------------------------------
# pure functions (tested in tests/test_eba_worst_case.py)
# --------------------------------------------------------------------------
def completed_shift(d_spec: np.ndarray, S: np.ndarray, spec: np.ndarray) -> np.ndarray:
    """Least-improbable completion of a shift given on the index set `spec`."""
    n = S.shape[0]
    free = np.setdiff1d(np.arange(n), spec)
    d = np.zeros(n)
    d[spec] = d_spec
    if free.size:
        d[free] = S[np.ix_(free, spec)] @ np.linalg.solve(S[np.ix_(spec, spec)], d_spec)
    return d


def cost(d: np.ndarray, S: np.ndarray) -> float:
    """Divergence in nats of a mean shift d under N(0, S)."""
    return 0.5 * float(d @ np.linalg.solve(S, d))


def worst_case(x: np.ndarray, d: np.ndarray, S: np.ndarray) -> dict:
    """Breuer--Csiszar worst case of book x at the plausibility of scenario d."""
    eta = cost(d, S)
    s = float(np.sqrt(x @ S @ x))
    l_eba = -float(x @ d)
    l_wc = np.sqrt(2 * eta) * s
    m = -np.sqrt(2 * eta) * (S @ x) / s
    out = dict(eta=eta, sd_book=s, loss_eba=l_eba, loss_wc=l_wc,
               ratio=l_wc / l_eba if l_eba > 0 else np.inf,
               efficiency=(l_eba / l_wc) ** 2 if l_eba > 0 else 0.0,
               eta_min=l_eba ** 2 / (2 * s * s) if l_eba > 0 else 0.0,
               k_sd_eba=l_eba / s)
    return out, m


def implied_book(d: np.ndarray, S: np.ndarray) -> np.ndarray:
    """Book for which d is the worst case: x* proportional to -S^-1 d."""
    return -np.linalg.solve(S, d)


# --------------------------------------------------------------------------
def make_books(duration: float) -> dict[str, np.ndarray]:
    idx = {k: i for i, k in enumerate(VARS)}

    def book(eq_w: float, bond_w: float) -> np.ndarray:
        x = np.zeros(len(VARS))
        for k in EQ:
            x[idx[k]] = eq_w / len(EQ)
        for k in RT:
            x[idx[k]] = -(bond_w / len(RT)) * duration / 100.0
        return x

    return {'equities': book(1.0, 0.0), 'bonds': book(0.0, 1.0),
            'mixed_30_70': book(0.3, 0.7)}


def describe_implied(x: np.ndarray, duration: float) -> dict:
    """Implied book as positions: equity weights and bond weights, gross 1."""
    idx = {k: i for i, k in enumerate(VARS)}
    pos = {k: x[idx[k]] for k in EQ}
    pos.update({k: -x[idx[k]] * 100.0 / duration for k in RT})
    pos.update({k: x[idx[k]] for k in FX})
    gross = sum(abs(v) for v in pos.values())
    return {k: v / gross for k, v in pos.items()}


def run(lv: pd.DataFrame, duration: float, start='2004-09-06', end='2024-12-31'):
    S = cov_daily(lv, start, end).loc[VARS, VARS].values
    spec = np.array([VARS.index(k) for k in EQ + RT])
    d_spec = pd.Series(SHOCK)[EQ + RT].values
    d = completed_shift(d_spec, S, spec)
    rows, shifts = [], {}
    books = make_books(duration)
    xs = implied_book(d, S)
    books['implied'] = xs / np.abs(xs).sum()
    for name, x in books.items():
        r, m = worst_case(x, d, S)
        rows.append(dict(book=name, **r))
        shifts[name] = m
    return pd.DataFrame(rows), shifts, d, describe_implied(xs, duration)


def fmt(v, nd=1):
    return f'{v:.{nd}f}'


def write_macros(path: Path, main: pd.DataFrame, crisis: pd.DataFrame,
                 shifts: dict, d: np.ndarray, implied: dict):
    g = main.set_index('book')
    c = crisis.set_index('book')
    eq_idx = [VARS.index(k) for k in EQ]
    rt_idx = [VARS.index(k) for k in RT]

    def eq_pct(m):  # average equity move, simple-return percent
        return 100 * (np.exp(np.mean(m[eq_idx])) - 1)

    def rt_bp(m):
        return 100 * np.mean(m[rt_idx])

    eq_share = sum(abs(implied[k]) for k in EQ)
    mac = {
        'ebaWcEta': fmt(g.loc['equities', 'eta']),
        'ebaWcEqRatio': fmt(g.loc['equities', 'ratio'], 2),
        'ebaWcBdRatio': fmt(g.loc['bonds', 'ratio'], 2),
        'ebaWcMxRatio': fmt(g.loc['mixed_30_70', 'ratio'], 2),
        'ebaWcEqEff': fmt(g.loc['equities', 'efficiency'], 2),
        'ebaWcBdEff': fmt(g.loc['bonds', 'efficiency'], 2),
        'ebaWcMxEff': fmt(g.loc['mixed_30_70', 'efficiency'], 2),
        'ebaWcEqLossEba': fmt(100 * g.loc['equities', 'loss_eba']),
        'ebaWcEqLossWc': fmt(100 * g.loc['equities', 'loss_wc']),
        'ebaWcBdLossEba': fmt(100 * g.loc['bonds', 'loss_eba']),
        'ebaWcBdLossWc': fmt(100 * g.loc['bonds', 'loss_wc']),
        'ebaWcMxLossEba': fmt(100 * g.loc['mixed_30_70', 'loss_eba']),
        'ebaWcMxLossWc': fmt(100 * g.loc['mixed_30_70', 'loss_wc']),
        'ebaWcBdEqMove': fmt(eq_pct(shifts['bonds'])),
        'ebaWcBdRtMove': fmt(rt_bp(shifts['bonds']), 0),
        'ebaWcMxEqMove': fmt(eq_pct(shifts['mixed_30_70'])),
        'ebaWcMxRtMove': fmt(rt_bp(shifts['mixed_30_70']), 0),
        'ebaWcImpliedEqShare': fmt(100 * eq_share, 0),
        'ebaWcCrisisEta': fmt(c.loc['equities', 'eta']),
        'ebaWcCrisisMxRatio': fmt(c.loc['mixed_30_70', 'ratio'], 2),
        'ebaWcCrisisBdRatio': fmt(c.loc['bonds', 'ratio'], 2),
    }
    head = ['% generated by scripts/eba_worst_case.py -- do not edit']
    en = head + [f'\\newcommand{{\\{k}}}{{{v}}}' for k, v in mac.items()]
    path.write_text('\n'.join(en) + '\n')
    # French copy: decimal comma, same macro names
    fr = head + [f'\\newcommand{{\\{k}}}{{{v.replace(".", "{,}")}}}' for k, v in mac.items()]
    fr_path = path.parent / 'francais' / (path.stem + '_fr.tex')
    fr_path.parent.mkdir(parents=True, exist_ok=True)
    fr_path.write_text('\n'.join(fr) + '\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('folder', help='unzipped euro panel (actions.csv, obligataire.csv, change.csv)')
    p.add_argument('--duration', type=float, default=8.5)
    p.add_argument('--out', default='paper/tables/eba_worst_case.csv')
    p.add_argument('--macros', default='paper/jfec/eba_worst_case_numbers.tex')
    a = p.parse_args()
    lv = load_levels(Path(a.folder))
    main_tab, shifts, d, implied = run(lv, a.duration)
    crisis_tab, _, _, _ = run(lv, a.duration, '2008-01-01', '2012-12-31')
    main_tab.insert(0, 'sigma', 'daily_2004_2024')
    crisis_tab.insert(0, 'sigma', 'daily_stress_2008_2012')
    rows = [main_tab, crisis_tab]
    for name, m in shifts.items():
        rows.append(pd.DataFrame([dict(sigma='daily_2004_2024', book=f'wc_shift_{name}',
                                       **{f'm_{k}': v for k, v in zip(VARS, m)})]))
    rows.append(pd.DataFrame([dict(sigma='daily_2004_2024', book='eba_completed_shift',
                                   **{f'm_{k}': v for k, v in zip(VARS, d)})]))
    rows.append(pd.DataFrame([dict(sigma='daily_2004_2024', book='implied_book_positions',
                                   **{f'm_{k}': v for k, v in implied.items()})]))
    out = pd.concat(rows, ignore_index=True)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(a.out, index=False)
    Path(a.macros).parent.mkdir(parents=True, exist_ok=True)
    write_macros(Path(a.macros), main_tab, crisis_tab, shifts, d, implied)
    with pd.option_context('display.max_rows', 200, 'display.width', 160):
        print(out.round(4).to_string(index=False))
    print('\nmacros written to', a.macros)
    print('sample', lv.index.min().date(), lv.index.max().date(), len(lv))


if __name__ == '__main__':
    main()
