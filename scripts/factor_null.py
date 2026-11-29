"""Does the dJ-dscale link in crisis episodes come from the market factor?

The market factor is removed from every asset's return with trailing
estimates only (window t-252..t-1, no look-ahead), then the episode slope of
dJ on d(sum log sigma) is recomputed on the residuals, at the base and peak
dates of the raw episodes. The same is done on every null draw (i.i.d. and
CCC-FHS, same seeds as the paper's 999-draw run).

    python -m scripts.factor_null --test   # ~2 min, checks the install
    python -m scripts.factor_null          # everything (resumable)

The paper reports a 20-draw pilot only (paper/tables/factor_pilot/), run with
the same functions: python -m scripts.factor_null --n-rep 20 --stage main,
plus the pc1 variant on the same 20 draws.

Stages:
    main    leave-one-out equal-weight market, trailing betas: observed + 999 draws per null
    robust  trailing first principal component instead: observed + 199 draws per null

Stop and restart at will.
"""
from __future__ import annotations

import os

for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
           'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_v, '1')

import argparse
import hashlib
import json
import platform
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent  # repository root
os.chdir(HERE)
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RESULTS = HERE / 'paper' / 'tables' / 'factor_run'
PANELS = ('sp500', 'ff49')
NULLS = ('iid', 'ccc_fhs')
W = 252
EXPECTED = {('sp500', 'loo'): 0.521, ('ff49', 'loo'): 0.491}


def residualise(X: pd.DataFrame, mode: str) -> pd.DataFrame:
    """Remove the market factor using only the previous W days."""
    A = X.to_numpy()
    T, N = A.shape
    out = np.full_like(A, np.nan)
    if mode == 'loo':  # market excluding asset i, trailing OLS beta
        S = A.sum(1)
        M = (S[:, None] - A) / (N - 1)
        for t in range(W, T):
            a, m = A[t - W:t], M[t - W:t]
            mc, ac = m - m.mean(0), a - a.mean(0)
            b = (mc * ac).sum(0) / (mc * mc).sum(0)
            out[t] = A[t] - b * M[t]
    elif mode == 'pc1':  # trailing first principal component
        for t in range(W, T):
            _, V = np.linalg.eigh(np.cov(A[t - W:t].T))
            v = V[:, -1]
            out[t] = A[t] - v * (v @ A[t])
    else:
        raise ValueError(mode)
    return pd.DataFrame(out, index=X.index, columns=X.columns).iloc[W:]


def _slopes(r: pd.DataFrame, tag: str) -> dict:
    if len(r) <= 3:
        return {}
    t = r.nlargest(5, 'dJ')
    return {f'slope_{tag}': float((r.ds @ r.dJ) / (r.ds @ r.ds)),
            f'slopeC_{tag}': float((r.ds @ r.dC) / (r.ds @ r.ds)),
            f'top5_{tag}': float(t.dJ.sum() / t.ds.sum()),
            f'n_{tag}': float(len(r))}


def task(args) -> dict:
    panel, null, rep, mode = args
    from scripts.conservation_null import episode_table
    from scripts.full_null import _load, _settings, resample
    from src.empirical import rolling_measures
    t0 = time.time()
    data = _load(panel)[0] if null == 'observed' else resample(panel, null, rep)
    s = _settings(panel)
    raw = rolling_measures(data.iloc[W:], **s['kw'])
    r_raw = episode_table(raw, s['threshold'], s['scale_window'])
    res = rolling_measures(residualise(data, mode), **s['kw'])
    rows = []
    for b, p in zip(r_raw.base_date, r_raw.peak_date):
        if b in res.index and p in res.index and not pd.isna(res.loc[b, 'J']):
            x, y = res.loc[p], res.loc[b]
            rows.append({'ds': x.h_vol_ew - y.h_vol_ew, 'dJ': x.J - y.J,
                         'dC': -x.h_dep_ew + y.h_dep_ew})
    out = {'panel': panel, 'null': null, 'rep': rep, 'mode': mode}
    out.update(_slopes(r_raw, 'raw'))
    out.update(_slopes(pd.DataFrame(rows), 'same'))
    out.update(_slopes(episode_table(res, s['threshold'], s['scale_window']), 'own'))
    out['seconds'] = round(time.time() - t0, 1)
    return out


def load(ck: Path) -> list:
    if not ck.exists():
        return []
    out = []
    for line in ck.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass
    return out


def run_tasks(tasks, ck, jobs, label):
    done = {(d['panel'], d['null'], d['rep'], d['mode']) for d in load(ck)}
    todo = [t for t in tasks if t not in done]
    print(f'[{label}] {len(tasks) - len(todo)} of {len(tasks)} done, {len(todo)} to go on {jobs} processes.')
    if not todo:
        return
    t0, n = time.time(), 0
    with ProcessPoolExecutor(jobs) as ex:
        for f in as_completed([ex.submit(task, t) for t in todo]):
            with open(ck, 'a') as fh:
                fh.write(json.dumps(f.result()) + '\n')
            n += 1
            if n % 10 == 0 or n == len(todo):
                el = time.time() - t0
                print(f'[{label}] {n}/{len(todo)}  elapsed {el/60:.0f} min, '
                      f'about {el/n*(len(todo)-n)/60:.0f} min left', flush=True)


def summarise(rows):
    d = pd.DataFrame(rows)
    stats = [c for c in d.columns if c not in ('panel', 'null', 'rep', 'mode', 'seconds')]
    out = []
    for (panel, mode), g in d.groupby(['panel', 'mode']):
        o = g[g.null == 'observed']
        if o.empty:
            continue
        o = o.iloc[0]
        for null in NULLS:
            x = g[g.null == null]
            for s in stats:
                v = x[s].dropna()
                if v.empty or pd.isna(o[s]):
                    continue
                out.append({'panel': panel, 'mode': mode, 'null': null, 'statistic': s,
                            'observed': o[s], 'null_mean': v.mean(), 'null_sd': v.std(),
                            'null_q05': v.quantile(.05), 'null_q95': v.quantile(.95),
                            'p_greater': (1 + (v >= o[s]).sum()) / (1 + len(v)),
                            'p_less': (1 + (v <= o[s]).sum()) / (1 + len(v)),
                            'n_rep': len(v)})
    return pd.DataFrame(out)


def sha256(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for c in iter(lambda: f.read(1 << 20), b''):
            h.update(c)
    return h.hexdigest()


def package():
    rows = []
    for f in RESULTS.glob('runs_*.jsonl'):
        rows += load(f)
    if rows:
        summarise(rows).to_csv(RESULTS / 'summary.csv', index=False)
    info = {'when': time.strftime('%Y-%m-%d %H:%M:%S'), 'python': sys.version.split()[0],
            'platform': platform.platform(), 'numpy': np.__version__, 'pandas': pd.__version__,
            'code_commit': (HERE / 'COMMIT').read_text().strip(),
            'data_sha256': {p.name: sha256(p) for p in
                            [HERE / 'calcul_local/data/sp500_prices.csv',
                             HERE / 'data/49_Industry_Portfolios_daily_CSV.zip']},
            'n_runs': {f.name: len(load(f)) for f in RESULTS.glob('runs_*.jsonl')}}
    (RESULTS / 'run_info.json').write_text(json.dumps(info, indent=2))
    z = RESULTS / 'factor_results.zip'
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in RESULTS.iterdir():
            if f.suffix in ('.jsonl', '.csv', '.json'):
                zf.write(f, f.name)
    return z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', action='store_true')
    ap.add_argument('--stage', default='all', choices=['all', 'main', 'robust'])
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--n-rep', type=int, default=999)
    ap.add_argument('--n-rep-robust', type=int, default=199)
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)
    if a.test:
        print('Install check: observed residual slopes on both panels, 1 draw per null on S&P 500.')
        tasks = [(p, 'observed', 0, 'loo') for p in PANELS] + [('sp500', n, 0, 'loo') for n in NULLS]
        t0 = time.time()
        with ProcessPoolExecutor(min(a.jobs, len(tasks))) as ex:
            res = list(ex.map(task, tasks))
        for d in res:
            if d['null'] == 'observed':
                e = EXPECTED[(d['panel'], 'loo')]
                ok = abs(d['slope_same'] - e) < 0.005
                print(f"  {d['panel']:5s} residual episode slope {d['slope_same']:.3f} "
                      f"(expected {e:.3f}) {'OK' if ok else 'DIFFERENT'}")
        sec = {p: np.mean([d['seconds'] for d in res if d['panel'] == p]) for p in PANELS}
        tot = (a.n_rep + a.n_rep_robust) * 2 * (sec['sp500'] + sec['ff49']) / a.jobs
        print(f'  seconds per run: S&P {sec["sp500"]:.0f}, FF49 {sec["ff49"]:.0f}; '
              f'estimated total on {a.jobs} processes: about {tot/3600:.1f} h')
        print(f'Done in {time.time()-t0:.0f} s.')
        return
    if a.stage in ('all', 'main'):
        t = [(p, 'observed', 0, 'loo') for p in PANELS]
        t += [(p, n, r, 'loo') for p in PANELS for n in NULLS for r in range(a.n_rep)]
        run_tasks(t, RESULTS / 'runs_main.jsonl', a.jobs, 'main')
        print(f'Packaged: {package()}')
    if a.stage in ('all', 'robust'):
        t = [(p, 'observed', 0, 'pc1') for p in PANELS]
        t += [(p, n, r, 'pc1') for p in PANELS for n in NULLS for r in range(a.n_rep_robust)]
        run_tasks(t, RESULTS / 'runs_robust.jsonl', a.jobs, 'robust')
        print(f'Packaged: {package()}')
    print('Finished. Send back results/factor_results.zip')


if __name__ == '__main__':
    main()
