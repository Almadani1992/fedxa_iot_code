"""Summarise FedXA results (results.jsonl) into tables, statistics and figures.
Usage: python analyze_fedxa.py results.jsonl outdir [tag]
Every number comes from the logged runs; nothing is filled in by hand.
"""
import sys, os, json, itertools
from collections import defaultdict
import numpy as np

src, outd = sys.argv[1], sys.argv[2]
tag = sys.argv[3] if len(sys.argv) > 3 else None
os.makedirs(outd, exist_ok=True)
R = [json.loads(l) for l in open(src) if l.strip()]
if tag:
    R = [r for r in R if r.get('tag') == tag]


def holm(ps):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0
    for i, k in enumerate(order):
        run = max(run, (m - i) * ps[k])
        adj[k] = min(1.0, run)
    return adj


def wilcoxon_exact(d):
    """two-sided exact Wilcoxon signed-rank p for small n (zeros dropped)"""
    d = np.asarray([x for x in d if abs(x) > 1e-12])
    n = len(d)
    if n == 0:
        return 1.0
    ranks = np.argsort(np.argsort(np.abs(d))) + 1.0
    # average ties
    absd = np.abs(d)
    for v in np.unique(absd):
        idx = absd == v
        ranks[idx] = ranks[idx].mean()
    w = ranks[d > 0].sum()
    tot = 0; cnt = 0
    for signs in itertools.product([0, 1], repeat=n):
        s = sum(r for r, b in zip(ranks, signs) if b)
        tot += 1
        cnt += abs(s - ranks.sum() / 2) >= abs(w - ranks.sum() / 2) - 1e-9
    return cnt / tot


lines = []
# ------------------------------------------------------------- federated setting
fed = [r for r in R if r['setting'] == 'fed' and r.get('dp_sigma', 0) == 0]
tab = defaultdict(lambda: defaultdict(dict))        # site -> method -> seed -> f1
for r in fed:
    tab[r['site']][r['method']][r['seed']] = r['test_macro_f1']
methods = sorted({r['method'] for r in fed}, key=lambda m: (m != 'fedxa', m))
sites = sorted(tab)
lines.append('## Federated setting: test macro-F1 (%), mean ± sd over seeds\n')
lines.append('| Site | ' + ' | '.join(methods) + ' |')
lines.append('|---|' + '---|' * len(methods))
csv = ['site,method,n_seeds,mean,sd']
for s in sites:
    row = [s]
    for m in methods:
        v = np.array(list(tab[s][m].values())) * 100
        row.append(f'{v.mean():.1f} ± {v.std(ddof=1) if len(v) > 1 else 0:.1f} (n={len(v)})' if len(v) else '–')
        if len(v):
            csv.append(f'{s},{m},{len(v)},{v.mean():.3f},{(v.std(ddof=1) if len(v) > 1 else 0):.3f}')
    lines.append('| ' + ' | '.join(row) + ' |')
# average over sites per seed
lines.append('\n**Mean over sites** (per seed, then mean ± sd):\n')
for m in methods:
    seeds = set.intersection(*[set(tab[s][m]) for s in sites]) if all(tab[s][m] for s in sites) else set()
    v = np.array([np.mean([tab[s][m][k] for s in sites]) for k in sorted(seeds)]) * 100
    if len(v):
        lines.append(f'- {m}: {v.mean():.1f} ± {(v.std(ddof=1) if len(v) > 1 else 0):.1f} (n={len(v)} seeds)')

# paired tests fedxa vs others (per site, paired by seed)
if 'fedxa' in methods:
    comps, ps, diffs = [], [], []
    for s in sites:
        for m in methods:
            if m == 'fedxa':
                continue
            ks = sorted(set(tab[s]['fedxa']) & set(tab[s][m]))
            if len(ks) < 2:
                continue
            d = np.array([tab[s]['fedxa'][k] - tab[s][m][k] for k in ks]) * 100
            comps.append((s, m, len(ks)))
            diffs.append(d)
            ps.append(wilcoxon_exact(d) if len(ks) <= 16 else float('nan'))
    if comps:
        adj = holm(np.array(ps))
        lines.append('\n## FedXA vs baselines (paired by seed; exact Wilcoxon, Holm-adjusted)\n')
        lines.append('| Site | Baseline | n | mean diff (pts) | 95% bootstrap CI | p (Holm) | d_z |')
        lines.append('|---|---|---|---|---|---|---|')
        rng = np.random.default_rng(0)
        for (s, m, n), d, p in zip(comps, diffs, adj):
            bs = [rng.choice(d, len(d)).mean() for _ in range(5000)]
            dz = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else float('nan')
            lines.append(f'| {s} | {m} | {n} | {d.mean():+.1f} | [{np.percentile(bs, 2.5):+.1f}, '
                         f'{np.percentile(bs, 97.5):+.1f}] | {p:.3g} | {dz:.2f} |')
        lines.append(f'\nMinimum attainable two-sided exact p with n seeds = 2/2^n '
                     f'(n=10 → {2 / 2 ** 10:.4f}); Holm over {len(comps)} comparisons.')

# ------------------------------------------------------------- onboarding (LOSO)
lo = [r for r in R if r['setting'] == 'loso']
if lo:
    agg = defaultdict(list)
    for r in lo:
        agg[(r['site'], r['method'], r['k'])].append((r['test_macro_f1'], r.get('test_binary_attack_f1'),
                                                    r.get('n_families_scored')))
    lines.append('\n## Onboarding a held-out site (leave-one-site-out)\n')
    lines.append('macro-F1 over the families scored / binary attack-F1, mean over seeds (%)\n')
    ks = sorted({k for _, _, k in agg})
    ms = sorted({m for _, m, _ in agg}, key=lambda m: (m != 'fedxa', m))
    lines.append('| Held-out site | Method | ' + ' | '.join(f'K={k}' for k in ks) + ' |')
    lines.append('|---|---|' + '---|' * len(ks))
    for s in sorted({s for s, _, _ in agg}):
        for m in ms:
            cells = []
            for k in ks:
                v = agg.get((s, m, k))
                if not v:
                    cells.append('–'); continue
                f = np.nanmean([x[0] for x in v]) * 100
                b = np.nanmean([x[1] if x[1] is not None else np.nan for x in v]) * 100
                cells.append(f'{f:.1f} / {b:.1f} (fam={v[0][2]}, n={len(v)})')
            lines.append(f'| {s} | {m} | ' + ' | '.join(cells) + ' |')

# ------------------------------------------------------------- DP
dp = [r for r in R if r['setting'] == 'fed' and r.get('dp_sigma', 0) > 0]
if dp:
    lines.append('\n## Differential privacy (fed setting)\n')
    g = defaultdict(list)
    for r in dp:
        eps = max(r['eps'].values()) if r.get('eps') else float('nan')
        g[(r['method'], r['dp_sigma'], r['site'])].append((r['test_macro_f1'], eps))
    lines.append('| Method | sigma | Site | macro-F1 (%) | max ε |')
    lines.append('|---|---|---|---|---|')
    for (m, sg, s), v in sorted(g.items()):
        lines.append(f'| {m} | {sg} | {s} | {np.mean([x[0] for x in v]) * 100:.1f} | {np.mean([x[1] for x in v]):.2f} |')

secs = [r.get('secs') for r in R if r.get('secs')]
if secs:
    lines.append(f'\nRun time per logged run: median {np.median(secs):.0f}s, max {np.max(secs):.0f}s.')
open(os.path.join(outd, 'summary.md'), 'w').write('\n'.join(lines) + '\n')
open(os.path.join(outd, 'fed_table.csv'), 'w').write('\n'.join(csv) + '\n')
print('\n'.join(lines))
