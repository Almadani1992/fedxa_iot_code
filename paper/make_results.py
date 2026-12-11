"""Compute every number, table and result figure of the FedXA paper from the logged runs.
Nothing is typed by hand: tables are written as LaTeX fragments into gen/, figures into figs/.
Usage: python make_results.py   (run from the paper folder)
"""
import json, os, itertools
from collections import defaultdict
import numpy as np
from scipy.stats import wilcoxon, spearmanr
from statsmodels.stats.multitest import multipletests
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, '..', 'results')
G = os.path.join(HERE, 'gen'); F = os.path.join(HERE, 'figs')
os.makedirs(G, exist_ok=True); os.makedirs(F, exist_ok=True)
R = [json.loads(l) for l in open(os.path.join(D, 'main.jsonl')) if l.strip().startswith('{')]
NUM = {}                      # every number quoted in the text -> gen/numbers.tex as \newcommand

SITES = ['toniot_netflow', 'toniot_cicflowmeter', 'toniot_zeek', 'botiot_netflow', 'botiot_cicflowmeter',
         'unsw_netflow', 'unsw_argus']
SHORT = {'toniot_netflow': 'ToN\nNF', 'toniot_cicflowmeter': 'ToN\nCIC', 'toniot_zeek': 'ToN\nZeek',
         'botiot_netflow': 'BoT\nNF', 'botiot_cicflowmeter': 'BoT\nCIC', 'unsw_netflow': 'UNSW\nNF',
         'unsw_argus': 'UNSW\nArgus'}
SNAME = {'toniot_netflow': 'ToN-IoT / NetFlow', 'toniot_cicflowmeter': 'ToN-IoT / CICFlowMeter',
         'toniot_zeek': 'ToN-IoT / Zeek', 'botiot_netflow': 'BoT-IoT / NetFlow',
         'botiot_cicflowmeter': 'BoT-IoT / CICFlowMeter', 'unsw_netflow': 'UNSW-NB15 / NetFlow',
         'unsw_argus': 'UNSW-NB15 / Argus'}
# colours: validated categorical order (blue, orange, aqua, violet, red); entity-fixed
C = {'fedxa': '#257de0', 'canon_tf': '#f47230', 'scratch': '#00b894', 'e8': '#6a4ce2', 'e3': '#ec4647',
     'fedxa_ft': '#6a4ce2', 'local': '#00b894'}
MK = {'fedxa': 'o', 'canon_tf': 's', 'scratch': '^', 'e8': 'D', 'e3': 'v'}
LAB = {'fedxa': 'FedXA (ours)', 'canon_tf': 'Fixed-schema Transformer', 'scratch': 'Train from scratch',
       'e8': r'FedXA, DP $\varepsilon=8$', 'e3': r'FedXA, DP $\varepsilon=3$'}

# bar-chart style requested by the supervisor: boxed axes, black-edged hatched bars, serif text
BAR_RC = {'font.family': 'serif', 'font.serif': ['Liberation Serif', 'DejaVu Serif'], 'mathtext.fontset': 'stix',
          'axes.spines.top': True, 'axes.spines.right': True, 'axes.edgecolor': 'black', 'axes.linewidth': 0.8,
          'xtick.color': 'black', 'ytick.color': 'black', 'xtick.direction': 'in', 'ytick.direction': 'in',
          'axes.grid': False, 'hatch.linewidth': 0.5, 'hatch.color': 'black'}
BAR = {'fedxa': ('#2E9AFE', 'xxx'), 'canon_tf': ('#B04DF5', '---'), 'scratch': ('#FFFF33', '\\\\'),
       'top': ('#F21D1D', '///'), 'rand': ('#4CC93A', 'xxx')}
TLAB = {'fedxa': 'FedXA (ours)', 'canon_tf': 'Fixed-schema TF', 'scratch': 'From scratch'}
plt.rcParams.update({'font.family': 'sans-serif', 'font.sans-serif': ['Liberation Sans', 'DejaVu Sans'], 'mathtext.fontset': 'dejavusans',
                     'font.size': 8, 'axes.labelsize': 8, 'legend.fontsize': 7, 'xtick.labelsize': 7,
                     'ytick.labelsize': 7, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.edgecolor': '#9CA3AF', 'axes.linewidth': 0.6, 'xtick.color': '#444444',
                     'ytick.color': '#444444', 'axes.grid': True, 'axes.grid.axis': 'y', 'grid.color': '#e6e6e6', 'grid.linewidth': 0.5,
                     'savefig.bbox': 'tight', 'savefig.pad_inches': 0.02, 'pdf.fonttype': 42})


def idx(tag, method, metric='test_macro_f1'):
    out = {}
    for r in R:
        if r.get('tag') == tag and r.get('method') == method:
            key = (r['site'], r['seed'], r.get('k', -1))
            out[key] = r[metric]
    return out


def paired(a, b, k=None):
    ks = sorted(x for x in a if x in b and (k is None or x[2] == k))
    return np.array([100 * a[x] for x in ks]), np.array([100 * b[x] for x in ks])


def boot_ci(d, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    m = d[rng.integers(0, len(d), (n, len(d)))].mean(1)
    return np.percentile(m, [2.5, 97.5])


def test(a, b):
    d = a - b
    p = wilcoxon(d).pvalue if np.any(d != 0) else 1.0
    lo, hi = boot_ci(d)
    dz = d.mean() / d.std(ddof=1) if d.std(ddof=1) > 0 else float('nan')
    return dict(n=len(d), diff=d.mean(), lo=lo, hi=hi, p=p, dz=dz, wins=int((d > 0).sum()), ma=a.mean(), mb=b.mean())


def seed_sd(dct, k):
    by = defaultdict(list)
    for (s, sd, kk), v in dct.items():
        if kk == k:
            by[sd].append(100 * v)
    m = [np.mean(v) for v in by.values()]
    return np.mean([x for v in by.values() for x in v]), np.std(m, ddof=1) if len(m) > 1 else 0.0, len(by)


def fmt_p(p):
    if p < 1e-3:
        b, e = f'{p:.1e}'.split('e')
        return f'\\ensuremath{{{b}\\times10^{{{int(e)}}}}}'
    return f'{p:.3f}' if p < 0.1 else f'{p:.2f}'


# ------------------------------------------------------------------ main family of tests (Holm over all)
main_tests = []
for tag, setting in (('main_loso', 'One site held out'), ('main_losrc', 'Whole dataset held out')):
    fx = idx(tag, 'fedxa'); sc = idx(tag, 'scratch'); ct = idx(tag, 'canon_tf')
    fxb = idx(tag, 'fedxa', 'test_binary_attack_f1'); scb = idx(tag, 'scratch', 'test_binary_attack_f1')
    ctb = idx(tag, 'canon_tf', 'test_binary_attack_f1')
    for k in (10, 50, 200):
        main_tests.append((setting, k, 'FedXA vs.\\ scratch', 'macro', test(*paired(fx, sc, k))))
        main_tests.append((setting, k, 'FedXA vs.\\ fixed-schema TF', 'macro', test(*paired(fx, ct, k))))
        main_tests.append((setting, k, 'FedXA vs.\\ scratch', 'binary', test(*paired(fxb, scb, k))))
        main_tests.append((setting, k, 'FedXA vs.\\ fixed-schema TF', 'binary', test(*paired(fxb, ctb, k))))
for tag, setting in (('main_fed_cap50', 'Federation, 50 labels/family'), ('main_fed_full', 'Federation, full data')):
    for m1, m2, nm in (('fedxa', 'canon_tf', 'FedXA vs.\\ fixed-schema TF'), ('fedxa_ft', 'local', 'FedXA+FT vs.\\ local'),
                       ('fedxa_ft', 'fedxa', 'FedXA+FT vs.\\ FedXA')):
        main_tests.append((setting, '--', nm, 'macro', test(*paired(idx(tag, m1), idx(tag, m2)))))
padj = multipletests([t[4]['p'] for t in main_tests], method='holm')[1]
for t, pa in zip(main_tests, padj):
    t[4]['ph'] = pa
NUM['nMainTests'] = len(main_tests)

with open(os.path.join(G, 'tab_stats.tex'), 'w') as f:
    for setting, k, nm, met, s in main_tests:
        if met != 'macro':
            continue
        f.write(f"{setting} & {k} & {nm} & {s['n']} & {s['diff']:+.1f} & [{s['lo']:+.1f}, {s['hi']:+.1f}] & "
                f"{fmt_p(s['ph'])} & {s['dz']:.2f} & {s['wins']}/{s['n']} \\\\\n")
sig_bin = [(a, k, nm, s) for a, k, nm, met, s in main_tests if met == 'binary' and s['ph'] < 0.05]
NUM['nSigBinary'] = len(sig_bin)
s_ = T_bin = [t for t in main_tests if t[3] == 'binary']
for a_, k_, nm_, met_, st_ in T_bin:
    if a_ == 'One site held out' and k_ == 10 and 'scratch' in nm_:
        NUM['BinLosoTenScDiff'] = f"{st_['diff']:+.1f}"; NUM['BinLosoTenScP'] = fmt_p(st_['ph'])
    if a_ == 'Whole dataset held out' and k_ == 200 and 'fixed' in nm_:
        NUM['BinSrcTwohundredCtDiff'] = f"{st_['diff']:+.1f}"; NUM['BinSrcTwohundredCtP'] = fmt_p(st_['ph'])
NUM['BinMin'] = f"{min(t[4]['ma'] for t in T_bin):.1f}"; NUM['BinMax'] = f"{max(t[4]['ma'] for t in T_bin):.1f}"
NUM['nBinaryTests'] = sum(1 for t in main_tests if t[3] == 'binary')


def T(setting, k, nm, met='macro'):
    for a, kk, n, m, s in main_tests:
        if a == setting and kk == k and n == nm and m == met:
            return s
    raise KeyError((setting, k, nm))


s = T('One site held out', 10, 'FedXA vs.\\ scratch')
NUM.update(LosoTenGain=f"{s['diff']:+.1f}", LosoTenLo=f"{s['lo']:+.1f}", LosoTenHi=f"{s['hi']:+.1f}",
           LosoTenP=fmt_p(s['ph']), LosoTenDz=f"{s['dz']:.2f}", LosoTenWins=f"{s['wins']}/{s['n']}")
s = T('Whole dataset held out', 10, 'FedXA vs.\\ scratch')
NUM.update(SrcTenGain=f"{s['diff']:+.1f}", SrcTenP=fmt_p(s['ph']), SrcTenWins=f"{s['wins']}/{s['n']}")
s = T('Whole dataset held out', 200, 'FedXA vs.\\ fixed-schema TF')
NUM.update(SrcTwoCanonGain=f"{s['diff']:+.1f}", SrcTwoCanonP=fmt_p(s['ph']))
s = T('Federation, full data', '--', 'FedXA vs.\\ fixed-schema TF')
NUM.update(FullCanonGain=f"{s['diff']:+.1f}", FullCanonP=fmt_p(s['ph']))
for setting, key in (('Federation, 50 labels/family', 'Cap'), ('Federation, full data', 'Full')):
    s = T(setting, '--', 'FedXA+FT vs.\\ FedXA'); NUM[f'{key}FtGain'] = f"{s['diff']:+.1f}"; NUM[f'{key}FtP'] = fmt_p(s['ph'])
    s = T(setting, '--', 'FedXA+FT vs.\\ local'); NUM[f'{key}LocalDiff'] = f"{s['diff']:+.1f}"; NUM[f'{key}LocalP'] = fmt_p(s['ph'])
for setting, key in (('One site held out', 'Loso'), ('Whole dataset held out', 'Src')):
    for k in (10, 50, 200):
        for nm, kk in (('FedXA vs.\\ scratch', 'Sc'), ('FedXA vs.\\ fixed-schema TF', 'Ct')):
            s = T(setting, k, nm)
            w = {10: 'Ten', 50: 'Fifty', 200: 'Twohundred'}[k]
            NUM[f'{key}{w}{kk}Diff'] = f"{s['diff']:+.1f}"; NUM[f'{key}{w}{kk}P'] = fmt_p(s['ph'])

# ------------------------------------------------------------------ Tables I/II: K-shot means
with open(os.path.join(G, 'tab_kshot.tex'), 'w') as f:
    for tag, setting in (('main_loso', 'One site held out'), ('main_losrc', 'Whole dataset held out')):
        f.write(f"\\multicolumn{{5}}{{l}}{{\\textit{{{setting}}}}}\\\\\n")
        best = {}
        rows = {}
        for m in ('fedxa', 'canon_tf', 'scratch'):
            d = idx(tag, m)
            rows[m] = {k: seed_sd(d, k) if any(x[2] == k for x in d) else None for k in (0, 10, 50, 200)}
        for k in (0, 10, 50, 200):
            vals = {m: rows[m][k][0] for m in rows if rows[m][k]}
            best[k] = max(vals, key=vals.get)
        for m in ('fedxa', 'canon_tf', 'scratch'):
            cells = []
            for k in (0, 10, 50, 200):
                v = rows[m][k]
                if v is None:
                    cells.append('--')
                else:
                    c = f"{v[0]:.1f} $\\pm$ {v[1]:.1f}"
                    cells.append(f"\\textbf{{{c}}}" if best[k] == m else c)
            f.write(f"\\quad {TLAB[m]} & " + ' & '.join(cells) + ' \\\\\n')
        for k in (0, 10, 50, 200):
            pass
    NUM['nSeeds'] = rows['fedxa'][10][2]
for tag, key in (('main_loso', 'Loso'), ('main_losrc', 'Src')):
    for m, mk in (('fedxa', 'Fx'), ('canon_tf', 'Ct'), ('scratch', 'Sc')):
        d = idx(tag, m)
        for k in (0, 10, 50, 200):
            if any(x[2] == k for x in d):
                w = {0: 'Zero', 10: 'Ten', 50: 'Fifty', 200: 'Twohundred'}[k]
                NUM[f'{key}{mk}{w}'] = f"{seed_sd(d, k)[0]:.1f}"

# federation regime table
with open(os.path.join(G, 'tab_fed.tex'), 'w') as f:
    for tag, nm in (('main_fed_cap50', '50/family'), ('main_fed_full', 'All')):
        cells = []
        for m in ('fedxa', 'fedxa_ft', 'local', 'canon_tf'):
            d = idx(tag, m)
            by = defaultdict(list)
            for (s_, sd, _), v in d.items():
                by[sd].append(100 * v)
            mean = np.mean([x for v in by.values() for x in v]); sd_ = np.std([np.mean(v) for v in by.values()], ddof=1)
            cells.append(f"{mean:.1f} $\\pm$ {sd_:.1f}")
            NUM[('Cap' if 'cap' in tag else 'Full') + {'fedxa': 'Fx', 'fedxa_ft': 'Ft', 'local': 'Loc', 'canon_tf': 'Ct'}[m]] = f"{mean:.1f}"
        f.write(f"{nm} & " + ' & '.join(cells) + ' \\\\\n')

# ------------------------------------------------------------------ Fig: K-shot curves
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.3), sharey=True)
for ax, (tag, ttl) in zip(axes, (('main_loso', '(a) One site (exporter) held out'),
                                 ('main_losrc', '(b) Whole dataset held out'))):
    for m in ('fedxa', 'canon_tf', 'scratch'):
        d = idx(tag, m)
        ks = [k for k in (10, 50, 200) if any(x[2] == k for x in d)]
        mu, lo, hi = [], [], []
        for k in ks:
            by = defaultdict(list)
            for (s_, sd, kk), v in d.items():
                if kk == k:
                    by[sd].append(100 * v)
            sm = np.array([np.mean(v) for v in by.values()])
            mu.append(sm.mean()); e = 1.96 * sm.std(ddof=1) / np.sqrt(len(sm))
            lo.append(sm.mean() - e); hi.append(sm.mean() + e)
        ax.fill_between(ks, lo, hi, color=C[m], alpha=0.10, lw=0)
        ax.plot(ks, mu, marker=MK[m], color=C[m], lw=2, ms=5, label=LAB[m], markeredgecolor='white', markeredgewidth=0.8)
    ax.set_xscale('log'); ax.set_xticks([10, 50, 200]); ax.set_xticklabels(['10', '50', '200'])
    ax.minorticks_off()
    ax.set_xlabel('Labelled flows per family at the new site ($K$)'); ax.set_title(ttl, fontsize=8)
axes[0].set_ylabel('Macro-F1 (%)')
axes[0].legend(loc='lower right', frameon=False)
fig.savefig(os.path.join(F, 'kshot.pdf')); plt.close(fig)

# ------------------------------------------------------------------ Fig: per-site K=10
fx, ct, sc = idx('main_loso', 'fedxa'), idx('main_loso', 'canon_tf'), idx('main_loso', 'scratch')
with plt.rc_context(BAR_RC):
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    w = 0.26; xs = np.arange(len(SITES))
    per_site = {}
    for j, (m, d) in enumerate((('fedxa', fx), ('canon_tf', ct), ('scratch', sc))):
        mu = [100 * np.mean([v for (s_, sd, k), v in d.items() if s_ == s and k == 10]) for s in SITES]
        per_site[m] = mu
        ax.bar(xs + (j - 1) * w, mu, w, color=BAR[m][0], hatch=BAR[m][1], edgecolor='black', linewidth=0.6,
               label=LAB[m], zorder=3)
    ax.set_xticks(xs); ax.set_xticklabels([SHORT[s].replace('\n', ' ') for s in SITES], fontsize=6.5, rotation=0)
    ax.set_xticklabels([SHORT[s] for s in SITES], fontsize=7)
    ax.set_ylabel('Macro-F1 (%) at $K=10$'); ax.set_xlabel('Held-out site')
    ax.legend(frameon=True, fancybox=False, edgecolor='black', fontsize=6.5, loc='upper right', ncol=1)
    ax.set_ylim(0, max(max(v) for v in per_site.values()) * 1.38); ax.set_xlim(-0.6, len(SITES) - 0.4)
    fig.savefig(os.path.join(F, 'persite.pdf')); plt.close(fig)
for s, a_, b_, c_ in zip(SITES, per_site['fedxa'], per_site['canon_tf'], per_site['scratch']):
    key = ''.join(p.capitalize() for p in s.replace('cicflowmeter', 'cic').split('_'))
    NUM[f'PS{key}Fx'] = f'{a_:.1f}'; NUM[f'PS{key}Ct'] = f'{b_:.1f}'; NUM[f'PS{key}Sc'] = f'{c_:.1f}'

# ------------------------------------------------------------------ ablation
base = idx('main_loso', 'fedxa')
abl = []
for m, nm in (('anon', 'Anonymous feature IDs (XTab-like)'), ('name', 'Column-name words only (TransTab-like)'),
              ('desc_only', 'Structured descriptor only')):
    a = idx('abl_loso', m)
    for k in (10, 50, 200):
        abl.append((m, nm, k, test(*paired(a, base, k))))
pa = multipletests([x[3]['p'] for x in abl], method='holm')[1]
for x, p in zip(abl, pa):
    x[3]['ph'] = p
with open(os.path.join(G, 'tab_abl.tex'), 'w') as f:
    for m, nm in (('anon', 'Anonymous feature IDs (XTab-like)'), ('name', 'Column-name words only (TransTab-like)'),
                  ('desc_only', 'Structured descriptor only')):
        cells = []
        for k in (10, 50, 200):
            s = [x[3] for x in abl if x[0] == m and x[2] == k][0]
            cells.append(f"{s['diff']:+.1f} [{s['lo']:+.1f}, {s['hi']:+.1f}] ({fmt_p(s['ph'])})")
        f.write(f"{nm} & " + ' & '.join(cells) + ' \\\\\n')
s = [x[3] for x in abl if x[0] == 'anon' and x[2] == 10][0]
NUM.update(AnonTenAbs=f"{abs(s['diff']):.1f}", AnonTen=f"{s['diff']:+.1f}", AnonTenPraw=fmt_p(s['p']), AnonTenPholm=fmt_p(s['ph']),
           AnonTenFxWins=f"{s['n'] - s['wins'] - int(np.sum(np.isclose(0, 0)))*0}", AblN=str(s['n']))
NUM['AnonTenFxWins'] = str(int(np.sum(paired(idx('abl_loso', 'anon'), base, 10)[1] > paired(idx('abl_loso', 'anon'), base, 10)[0])))
for m, key in (('name', 'Name'), ('desc_only', 'Desc')):
    s = [x[3] for x in abl if x[0] == m and x[2] == 10][0]; NUM[f'{key}Ten'] = f"{s['diff']:+.1f}"
NUM['AblMinPholm'] = fmt_p(min(x[3]['ph'] for x in abl))

# ------------------------------------------------------------------ DP
b = idx('main_losrc', 'fedxa'); scr = idx('main_losrc', 'scratch')
dp = {'e8': idx('dpv2_losrc_e8', 'fedxa'), 'e3': idx('dpv2_losrc_e3', 'fedxa')}
dpt = []
for e in ('e8', 'e3'):
    for k in (10, 50, 200):
        dpt.append((e, k, 'nodp', test(*paired(dp[e], b, k))))
        dpt.append((e, k, 'scratch', test(*paired(dp[e], scr, k))))
pa = multipletests([x[3]['p'] for x in dpt], method='holm')[1]
for x, p in zip(dpt, pa):
    x[3]['ph'] = p
with open(os.path.join(G, 'tab_dp.tex'), 'w') as f:
    keys = sorted(dp['e8'])
    rows = [('FedXA, no DP', b), (r'FedXA, DP $\varepsilon=8$', dp['e8']), (r'FedXA, DP $\varepsilon=3$', dp['e3']),
            ('Train from scratch (no federation)', scr)]
    for nm, d in rows:
        cells = []
        for k in (10, 50, 200):
            kk = [x for x in keys if x[2] == k]
            cells.append(f"{100 * np.mean([d[x] for x in kk]):.1f}")
        f.write(f"{nm} & " + ' & '.join(cells) + ' \\\\\n')
    NUM['DPn'] = str(len([x for x in keys if x[2] == 10]))
for e, k, ref, s in dpt:
    w = {10: 'Ten', 50: 'Fifty', 200: 'Twohundred'}[k]
    key = f"DP{'Eight' if e == 'e8' else 'Three'}{w}{'NoDP' if ref == 'nodp' else 'Sc'}"
    NUM[key + 'Diff'] = f"{s['diff']:+.1f}"; NUM[key + 'P'] = fmt_p(s['ph'])
few = [x for x in dpt if x[1] in (10, 50)]
cost = [abs(x[3]['diff']) for x in few if x[2] == 'nodp']; below = [abs(x[3]['diff']) for x in few if x[2] == 'scratch']
NUM['DPcostMin'] = f"{min(cost):.1f}"; NUM['DPcostMax'] = f"{max(cost):.1f}"
NUM['DPcostMaxP'] = fmt_p(max(x[3]['ph'] for x in few if x[2] == 'nodp'))
NUM['DPbelowMin'] = f"{min(below):.1f}"; NUM['DPbelowMax'] = f"{max(below):.1f}"
NUM['DPbelowMinP'] = fmt_p(min(x[3]['ph'] for x in few if x[2] == 'scratch'))
eps_all = [v for r in R if r.get('tag', '').startswith('dpv2') and r.get('eps') for v in r['eps'].values()]
NUM['DPepsMaxEight'] = f"{max(v for r in R if r.get('tag') == 'dpv2_losrc_e8' and r.get('eps') for v in r['eps'].values()):.2f}"
NUM['DPepsMaxThree'] = f"{max(v for r in R if r.get('tag') == 'dpv2_losrc_e3' and r.get('eps') for v in r['eps'].values()):.2f}"
# DP figure
fig, ax = plt.subplots(figsize=(3.5, 2.2))
keys = sorted(dp['e8'])
for nm, d, ck in (('FedXA, no DP', b, 'fedxa'), (LAB['e8'], dp['e8'], 'e8'), (LAB['e3'], dp['e3'], 'e3'),
                  ('Train from scratch', scr, 'scratch')):
    mu = [100 * np.mean([d[x] for x in keys if x[2] == k]) for k in (10, 50, 200)]
    ax.plot([10, 50, 200], mu, marker=MK[ck], color=C[ck], lw=2, ms=5, label=nm, markeredgecolor='white',
            markeredgewidth=0.8, ls='--' if ck == 'scratch' else '-')
ax.set_xscale('log'); ax.set_xticks([10, 50, 200]); ax.set_xticklabels(['10', '50', '200']); ax.minorticks_off()
ax.set_xlabel('Labelled flows per family at the new site ($K$)'); ax.set_ylabel('Macro-F1 (%)')
ax.legend(frameon=False, loc='lower right')
fig.savefig(os.path.join(F, 'dp.pdf')); plt.close(fig)

# DP configuration search
DV = [json.loads(l) for l in open(os.path.join(D, 'dpdev.jsonl')) if l.strip()]
cfgs = []
for t in sorted({r['tag'] for r in DV}):
    rr = [r for r in DV if r['tag'] == t]
    c = rr[0]['dp_cfg']
    cfgs.append((t, c, 100 * np.mean([r['val_macro_f1'] for r in rr]), max(rr[0]['eps'].values())))
with open(os.path.join(G, 'tab_dpcfg.tex'), 'w') as f:
    best = max(cfgs, key=lambda x: x[2])[0]
    for t, c, v, e in sorted(cfgs, key=lambda x: -x[2]):
        opt = 'AdamW' if c['opt'] == 'adamw' else 'SGD-m'
        row = f"{c['bs']} & {opt} & {c['lr']:g} & {c['wd']:g} & {c['local_epochs']} & {v:.1f}"
        if t == best:
            row = ' & '.join('\\textbf{' + c_ + '}' for c_ in row.split(' & '))
        f.write(row + ' \\\\\n')
NUM['DPcfgBest'] = f"{max(c[2] for c in cfgs):.1f}"
NUM['DPcfgN'] = str(len(cfgs))
sv = sorted(c[2] for c in cfgs)
NUM['DPcfgSecond'] = f"{sv[-2]:.1f}"
fv = [r['val_macro_f1'] for r in R if r.get('tag') == 'main_fed_full' and r['method'] == 'fedxa' and r['seed'] == 0]
NUM['NoDPval'] = f"{100 * np.mean(fv):.1f}"

# ------------------------------------------------------------------ explanations
dels, agree = [], []
for s_ in (0, 1, 2):
    d = json.load(open(os.path.join(D, f'explain_explfed_s{s_}.json')))
    for site, v in d['deletion'].items():
        dels.append((s_, site, v['mean_drop_top3_concepts'], v['mean_drop_random3_concepts']))
    imp = d['importance']
    same = [x['spearman_shared'] for x in d['agreement']]
    null = []
    for x in d['agreement']:
        for y in d['agreement']:
            if x['a'] == y['a'] and x['b'] == y['b'] and x['family'] != y['family']:
                ca = imp[x['a'] + '::' + x['family']]; cb = imp[x['b'] + '::' + y['family']]
                kk = sorted(set(ca) & set(cb))
                null.append(spearmanr([ca[i] for i in kk], [cb[i] for i in kk]).correlation)
    agree.append((np.nanmean(same), np.nanmean(null), len(same), len(null)))
NUM['DelWins'] = f"{sum(t > r for _, _, t, r in dels)}"; NUM['DelN'] = str(len(dels))
NUM['DelTop'] = f"{np.mean([t for *_, t, r in dels]):.2f}"; NUM['DelRand'] = f"{np.mean([r for *_, t, r in dels]):.2f}"
NUM['AgreeSame'] = '/'.join(f'{a[0]:.2f}' for a in agree); NUM['AgreeNull'] = '/'.join(f'{a[1]:.2f}' for a in agree)
top = [np.mean([t for s_, si, t, r in dels if si == s]) for s in SITES]
rnd = [np.mean([r for s_, si, t, r in dels if si == s]) for s in SITES]
with plt.rc_context(BAR_RC):
    fig, ax = plt.subplots(figsize=(3.5, 2.3))
    ax.bar(xs - 0.19, top, 0.38, color=BAR['top'][0], hatch=BAR['top'][1], edgecolor='black', linewidth=0.6,
           label='Delete 3 most important concepts', zorder=3)
    ax.bar(xs + 0.19, rnd, 0.38, color=BAR['rand'][0], hatch=BAR['rand'][1], edgecolor='black', linewidth=0.6,
           label='Delete 3 random concepts', zorder=3)
    ax.set_xticks(xs); ax.set_xticklabels([SHORT[s] for s in SITES], fontsize=7)
    ax.set_ylabel('Drop in predicted-class probability'); ax.set_xlabel('Site')
    ax.legend(frameon=True, fancybox=False, edgecolor='black', fontsize=6.5, loc='upper right')
    ax.set_ylim(0, max(top) * 1.45); ax.set_xlim(-0.6, len(SITES) - 0.4)
    fig.savefig(os.path.join(F, 'deletion.pdf')); plt.close(fig)

# ------------------------------------------------------------------ write numbers
with open(os.path.join(G, 'numbers.tex'), 'w') as f:
    for k, v in sorted(NUM.items()):
        f.write(f'\\newcommand{{\\N{k}}}{{{v}}}\n')
json.dump({k: str(v) for k, v in NUM.items()}, open(os.path.join(G, 'numbers.json'), 'w'), indent=1)
print(len(NUM), 'numbers written')

# ------------------------------------------------------------------ typography: proper minus signs, no "-0.0"
import re, glob
def _minus(txt):
    txt = re.sub(r'(?<![\d.])[+-]0\.0(?!\d)', '0.0', txt)
    return re.sub(r'(^|[\s\[(&{/])-(?=\d)', r'\1\\ensuremath{-}', txt)
for fn in glob.glob(os.path.join(G, 'tab_*.tex')) + [os.path.join(G, 'numbers.tex')]:
    t = open(fn).read()
    open(fn, 'w').write(_minus(t))
