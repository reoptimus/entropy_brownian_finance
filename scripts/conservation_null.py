"""Entropy conservation in crisis episodes: does the scale channel rise as much
as the structural index (dependence + shape)?

By Proposition 1 of the paper, d(sum log sigma) - dJ = dh(p): "scale ~ J" in an
episode means the true entropy of returns is nearly unchanged. This script tests
it against the two placebo nulls of the paper (i.i.d. bootstrap and CCC
GJR-GARCH filtered historical simulation), on the same draws as the paper's
999-draw run (same seeds), plus robustness checks.

One command, from the repository root:

    python -m scripts.conservation_null --test   # 2-3 min, checks the install
    python -m scripts.conservation_null          # everything (resumable)

The published results (paper/tables/conservation/) were produced on the
author's PC with the standalone copy of this script shipped in the project's
calcul_conservation.zip (same code, code commit 7e6c58f).

Stages (run all by default, in this order):
    main    observed + 999 draws of each null, baseline settings
    knn     independent check of dh(p) with a k-nearest-neighbour entropy
            estimator on the largest episodes (observed data, fast)
    robust  EWMA half-life 30 and 120, and moment-based shape estimator:
            observed + 199 draws of each null for each variant

The run can be stopped at any time (Ctrl+C, sleep, power cut): run the same
command again and finished draws are kept. At the end send back the single
file paper/tables/conservation_run/conservation_results.zip.

Options:
    --jobs N      number of processes (default: cores - 1)
    --stage S     main, knn, robust or all (default: all)
    --n-rep N     draws per null for the main stage (default 999)
    --n-rep-robust N  draws per null and variant for the robust stage (default 199)
"""
from __future__ import annotations

import os

# One BLAS thread per process: parallelism comes from running draws side by side.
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

RESULTS = HERE / 'paper' / 'tables' / 'conservation_run'
PANELS = ('sp500', 'ff49')
NULLS = ('iid', 'ccc_fhs')
VARIANTS = {
    'base': {},
    'hl30': {'halflife': 30.0},
    'hl120': {'halflife': 120.0},
    'moments': {'shape_estimator': 'moments'},
}
EXPECTED = {'sp500': 0.779, 'ff49': 0.802}  # observed episode slope, baseline


# --------------------------------------------------------------------------
# statistics
# --------------------------------------------------------------------------

def _kw(panel: str, variant: str) -> dict:
    from scripts.full_null import _settings
    s = _settings(panel)
    kw = dict(s['kw'])
    kw.update(VARIANTS[variant])
    return kw


def episode_table(ent: pd.DataFrame, threshold: float, scale_window: int,
                  pre: int = 10) -> pd.DataFrame:
    """Every upward jump episode: change from ``pre`` days before its start
    (10 in the paper) to the peak of J, in scale, J, coupling C and shape D."""
    from src.jumps import detect_jumps, group_jump_episodes
    jumps = detect_jumps(ent['J'], threshold, scale_window)
    eps = group_jump_episodes(jumps, gap=40, direction='up')
    pos = {d: i for i, d in enumerate(ent.index)}
    rows = []
    for a, b, _ in eps:
        i0 = max(0, pos[a] - pre)
        i1 = min(len(ent) - 1, pos[b] + 20)
        w = ent.iloc[pos[a]:i1 + 1]
        if w['J'].isna().all() or pd.isna(ent['J'].iloc[i0]):
            continue
        pk_date = w['J'].idxmax()
        pk, bs = ent.loc[pk_date], ent.iloc[i0]
        rows.append({'base_date': bs.name, 'peak_date': pk_date,
                     'ds': pk['h_vol_ew'] - bs['h_vol_ew'], 'dJ': pk['J'] - bs['J'],
                     'dC': -pk['h_dep_ew'] + bs['h_dep_ew'],
                     'dD': pk['d_total'] - bs['d_total']})
    return pd.DataFrame(rows)


def conservation_stats(data: pd.DataFrame, panel: str, variant: str) -> dict:
    from scripts.full_null import _settings, _load
    from src.empirical import rolling_measures
    from src.regimes import past_only_stress
    s = _settings(panel)
    ent = rolling_measures(data, **_kw(panel, variant))
    sq = _load(panel)[2]
    market = data.mean(axis=1)
    sig = (market.rolling(21).std() * np.sqrt(252)).reindex(ent.index)
    st, va = past_only_stress(sig, sq)
    e, m = ent.loc[va], st.loc[va].astype(bool)
    g = e.loc[m].mean() - e.loc[~m].mean()
    out = {'gap_scale': g['h_vol_ew'], 'gap_J': g['J'],
           'gap_ratio': g['J'] / g['h_vol_ew'] if g['h_vol_ew'] != 0 else np.nan}
    r = episode_table(ent, s['threshold'], s['scale_window'])
    out['n_ep'] = len(r)
    if len(r) > 3:
        out['slope'] = float((r.ds @ r.dJ) / (r.ds @ r.ds))
        out['slope_C'] = float((r.ds @ r.dC) / (r.ds @ r.ds))
        out['corr'] = float(r.ds.corr(r.dJ))
        out['med_ratio'] = float((r.dJ / r.ds)[r.ds > 0.5].median())
        out['mean_dh'] = float((r.ds - r.dJ).mean())
        top = r.nlargest(5, 'dJ')
        out['top5_ratio'] = float(top.dJ.sum() / top.ds.sum())
        out['top5_C_ratio'] = float(top.dC.sum() / top.ds.sum())
        out['top5_dh'] = float((top.ds - top.dJ).mean())
    # sensitivity to the base date of the episode (0, 21 and 42 days before it)
    for pre in (0, 21, 42):
        r2 = episode_table(ent, s['threshold'], s['scale_window'], pre=pre)
        if len(r2) > 3:
            out[f'slope_pre{pre}'] = float((r2.ds @ r2.dJ) / (r2.ds @ r2.ds))
            t2 = r2.nlargest(5, 'dJ')
            out[f'top5_ratio_pre{pre}'] = float(t2.dJ.sum() / t2.ds.sum())
    return {k: (float(v) if v is not None and np.isfinite(v) else None) for k, v in out.items()}


def task(args) -> dict:
    panel, null, rep, variant = args
    from scripts.full_null import _load, resample
    t0 = time.time()
    data = _load(panel)[0] if null == 'observed' else resample(panel, null, rep)
    st = conservation_stats(data, panel, variant)
    return {'panel': panel, 'null': null, 'rep': rep, 'variant': variant,
            'seconds': round(time.time() - t0, 1), **st}


# --------------------------------------------------------------------------
# k-NN check of dh(p)
# --------------------------------------------------------------------------

def knn_entropy(X: np.ndarray, k: int = 4) -> float:
    """Kozachenko-Leonenko estimator (nats). Its bias depends on N, n and k,
    which are the same at the two dates compared, so differences are usable."""
    from scipy.special import digamma, gammaln
    from sklearn.neighbors import NearestNeighbors
    n, d = X.shape
    dist, _ = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    eps = np.maximum(dist[:, k], 1e-300)
    log_vd = (d / 2) * np.log(np.pi) - gammaln(d / 2 + 1)
    return float(digamma(n) - digamma(k) + log_vd + d * np.mean(np.log(eps)))


def run_knn(n_top: int = 10, window: int = 126) -> pd.DataFrame:
    from scripts.full_null import _settings, _load
    from src.empirical import rolling_measures
    rows = []
    for panel in PANELS:
        logret = _load(panel)[0]
        s = _settings(panel)
        ent = rolling_measures(logret, **s['kw'])
        r = episode_table(ent, s['threshold'], s['scale_window']).nlargest(n_top, 'dJ')
        pos = {d: i for i, d in enumerate(logret.index)}
        X = logret.to_numpy()
        for _, e in r.iterrows():
            hb = knn_entropy(X[pos[e.base_date] - window + 1:pos[e.base_date] + 1])
            hp = knn_entropy(X[pos[e.peak_date] - window + 1:pos[e.peak_date] + 1])
            rows.append({'panel': panel, 'base_date': e.base_date, 'peak_date': e.peak_date,
                         'ds': e.ds, 'dJ': e.dJ, 'dh_pipeline': e.ds - e.dJ,
                         'dh_knn': hp - hb})
        print(f'  k-NN check done for {panel}')
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# bookkeeping
# --------------------------------------------------------------------------

def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def load(ck: Path) -> list:
    if not ck.exists():
        return []
    out = []
    for line in ck.read_text().splitlines():
        try:
            out.append(json.loads(line))
        except json.JSONDecodeError:
            pass  # a line cut by an interruption
    return out


def run_tasks(tasks: list, ck: Path, jobs: int, label: str) -> None:
    done = {(d['panel'], d['null'], d['rep'], d['variant']) for d in load(ck)}
    todo = [t for t in tasks if t not in done]
    print(f'[{label}] {len(tasks) - len(todo)} of {len(tasks)} runs already done, '
          f'{len(todo)} to go on {jobs} processes.')
    if not todo:
        return
    t0, n = time.time(), 0
    with ProcessPoolExecutor(jobs) as ex:
        futs = [ex.submit(task, t) for t in todo]
        for f in as_completed(futs):
            d = f.result()
            with open(ck, 'a') as fh:
                fh.write(json.dumps(d, default=str) + '\n')
            n += 1
            if n % 10 == 0 or n == len(todo):
                el = time.time() - t0
                eta = el / n * (len(todo) - n)
                print(f'[{label}] {n}/{len(todo)}  elapsed {el/60:.0f} min, '
                      f'about {eta/60:.0f} min left', flush=True)


def summarise(rows: list) -> pd.DataFrame:
    d = pd.DataFrame(rows)
    stats = [c for c in d.columns if c not in ('panel', 'null', 'rep', 'variant', 'seconds')]
    out = []
    for (panel, variant), g in d.groupby(['panel', 'variant']):
        obs = g[g.null == 'observed']
        if obs.empty:
            continue
        o = obs.iloc[0]
        for null in NULLS:
            x = g[g.null == null]
            for s in stats:
                v = x[s].dropna()
                if v.empty or o[s] is None or pd.isna(o[s]):
                    continue
                out.append({'panel': panel, 'variant': variant, 'null': null, 'statistic': s,
                            'observed': o[s], 'null_mean': v.mean(), 'null_sd': v.std(),
                            'null_q05': v.quantile(.05), 'null_q95': v.quantile(.95),
                            'p_greater': (1 + (v >= o[s]).sum()) / (1 + len(v)),
                            'p_less': (1 + (v <= o[s]).sum()) / (1 + len(v)),
                            'n_rep': len(v)})
    return pd.DataFrame(out)


def package() -> Path:
    RESULTS.mkdir(exist_ok=True)
    rows = []
    for f in RESULTS.glob('runs_*.jsonl'):
        rows += load(f)
    if rows:
        summarise(rows).to_csv(RESULTS / 'summary.csv', index=False)
    info = {
        'when': time.strftime('%Y-%m-%d %H:%M:%S'),
        'python': sys.version.split()[0], 'platform': platform.platform(),
        'numpy': np.__version__, 'pandas': pd.__version__,
        'data_sha256': {p.name: sha256(p) for p in
                        [HERE / 'calcul_local/data/sp500_prices.csv',
                         HERE / 'data/49_Industry_Portfolios_daily_CSV.zip']},
        'code_commit': (HERE / 'COMMIT').read_text().strip() if (HERE / 'COMMIT').exists() else None,
        'n_runs': {f.name: len(load(f)) for f in RESULTS.glob('runs_*.jsonl')},
    }
    (RESULTS / 'run_info.json').write_text(json.dumps(info, indent=2))
    z = RESULTS / 'conservation_results.zip'
    with zipfile.ZipFile(z, 'w', zipfile.ZIP_DEFLATED) as zf:
        for f in RESULTS.iterdir():
            if f.suffix in ('.jsonl', '.csv', '.json'):
                zf.write(f, f.name)
    return z


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--test', action='store_true')
    ap.add_argument('--stage', default='all', choices=['all', 'main', 'knn', 'robust'])
    ap.add_argument('--jobs', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument('--n-rep', type=int, default=999)
    ap.add_argument('--n-rep-robust', type=int, default=199)
    a = ap.parse_args()
    RESULTS.mkdir(exist_ok=True)

    if a.test:
        print('Install check: observed statistics on both panels, 2 draws per null on S&P 500.')
        tasks = [(p, 'observed', 0, 'base') for p in PANELS]
        tasks += [('sp500', n, r, 'base') for n in NULLS for r in range(2)]
        t0 = time.time()
        with ProcessPoolExecutor(min(a.jobs, len(tasks))) as ex:
            res = list(ex.map(task, tasks))
        for d in res:
            if d['null'] == 'observed':
                ok = abs(d['slope'] - EXPECTED[d['panel']]) < 0.005
                print(f"  {d['panel']:5s} observed episode slope {d['slope']:.3f} "
                      f"(expected {EXPECTED[d['panel']]:.3f}) {'OK' if ok else 'DIFFERENT'}")
        sec = {p: np.mean([d['seconds'] for d in res if d['panel'] == p]) for p in PANELS}
        total = (a.n_rep * 2 * (sec['sp500'] + sec['ff49'] * 1.0)
                 + 3 * a.n_rep_robust * 2 * (sec['sp500'] + sec['ff49'])) / a.jobs
        print(f'  seconds per run: S&P {sec["sp500"]:.0f}, FF49 {sec["ff49"]:.0f}')
        print(f'  estimated time for everything on {a.jobs} processes: about {total/3600:.1f} h '
              f'(main stage alone: about {a.n_rep*2*(sec["sp500"]+sec["ff49"])/a.jobs/3600:.1f} h)')
        print(f'Done in {time.time()-t0:.0f} s.')
        return

    if a.stage in ('all', 'main'):
        tasks = [(p, 'observed', 0, 'base') for p in PANELS]
        tasks += [(p, n, r, 'base') for p in PANELS for n in NULLS for r in range(a.n_rep)]
        run_tasks(tasks, RESULTS / 'runs_main.jsonl', a.jobs, 'main')
        print(f'Packaged: {package()}')
    if a.stage in ('all', 'knn'):
        print('[knn] k-NN entropy check on the 10 largest episodes of each panel')
        run_knn().to_csv(RESULTS / 'knn_check.csv', index=False)
        print(f'Packaged: {package()}')
    if a.stage in ('all', 'robust'):
        tasks = []
        for v in ('hl30', 'hl120', 'moments'):
            tasks += [(p, 'observed', 0, v) for p in PANELS]
            tasks += [(p, n, r, v) for p in PANELS for n in NULLS for r in range(a.n_rep_robust)]
        run_tasks(tasks, RESULTS / 'runs_robust.jsonl', a.jobs, 'robust')
        print(f'Packaged: {package()}')
    print('Finished. Send back results/conservation_results.zip')


if __name__ == '__main__':
    main()
