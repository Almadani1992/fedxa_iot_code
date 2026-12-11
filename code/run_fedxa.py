"""
Run FedXA experiments and append one JSON line per (method, seed, setting) to results.jsonl.

Settings
  fed   : all listed sites train together; report per-site test macro-F1 (site's own families)
  loso  : leave-one-site-out onboarding: train on the other sites, then evaluate the held-out
          site zero-shot (K=0, global head restricted to families seen in training) and few-shot
          (K labelled flows per family, fine-tune head only for a few epochs).
Usage (pilot):
  python run_fedxa.py --sites toniot_netflow toniot_cicflowmeter unsw_netflow --methods fedxa local canon_zf \
         --seeds 0 --rounds 30 --setting fed
"""
import os, sys, json, time, argparse, copy
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fedxa import (Site, time_block_split, FeatTable, FedXANet, CanonZF, CanonTF, local_train, evaluate,  # noqa
                   macro_f1, fedavg, masked_ce, batches)

ap = argparse.ArgumentParser()
ap.add_argument('--data', default='data/sites')
ap.add_argument('--out', default='results/results.jsonl')
ap.add_argument('--sites', nargs='+', required=True)
ap.add_argument('--methods', nargs='+', default=['fedxa', 'local', 'canon_zf'])
ap.add_argument('--seeds', nargs='+', type=int, default=[0])
ap.add_argument('--setting', default='fed', choices=['fed', 'loso', 'loso_src'])
ap.add_argument('--rounds', type=int, default=30)
ap.add_argument('--local_epochs', type=int, default=1)
ap.add_argument('--bs', type=int, default=256)
ap.add_argument('--lr', type=float, default=1e-3)
ap.add_argument('--max_rows', type=int, default=60000)
ap.add_argument('--dp_sigma', type=float, default=0.0)
ap.add_argument('--dp_clip', type=float, default=1.0)
ap.add_argument('--dp_target_eps', type=float, default=0.0,
                help='>0: calibrate a per-site noise multiplier so every site reaches exactly this epsilon (delta=1e-5)')
ap.add_argument('--dp_bs', type=int, default=0, help='expected DP batch size (0 = --bs)')
ap.add_argument('--dp_lr', type=float, default=0.0, help='learning rate for DP training (0 = --lr)')
ap.add_argument('--dp_opt', default='adamw', choices=['adamw', 'sgd'])
ap.add_argument('--dp_wd', type=float, default=1e-4)
ap.add_argument('--kshots', nargs='+', type=int, default=[0, 10, 50, 200])
ap.add_argument('--tag', default='pilot')
ap.add_argument('--block_s', type=int, default=3600)
ap.add_argument('--save_models', default='')
ap.add_argument('--ft_epochs', type=int, default=2)
ap.add_argument('--fs_full', type=int, default=0, help='1 = few-shot fine-tunes the whole model for 60 epochs (same budget as scratch)')
ap.add_argument('--train_cap', type=int, default=0, help='max labelled TRAIN flows per family per site (0 = all)')
a = ap.parse_args()
USE_DP = a.dp_sigma > 0 or a.dp_target_eps > 0
DPCFG = ({'target_eps': a.dp_target_eps, 'sigma': a.dp_sigma, 'bs': a.dp_bs or a.bs, 'lr': a.dp_lr or a.lr,
          'opt': a.dp_opt, 'wd': a.dp_wd, 'clip': a.dp_clip, 'local_epochs': a.local_epochs} if USE_DP else None)
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.makedirs(os.path.dirname(a.out), exist_ok=True)


def load(seed):
    sites = [Site(os.path.join(a.data, s + '.npz'), os.path.join(a.data, s + '.json'), a.max_rows, seed)
             for s in a.sites]
    fams = sorted(set(f for s in sites for f in np.unique(s.yf)))
    fid = {f: i for i, f in enumerate(fams)}
    for s in sites:
        s.y = np.array([fid[f] for f in s.yf], dtype=np.int64)
        s.tr, s.va, s.te = time_block_split(s.t, s.y, seed, a.block_s)
        if a.train_cap > 0:                 # label-scarce regime: keep <= cap labelled flows per family
            r = np.random.default_rng(seed + 7)
            keep = [r.choice(np.where(s.y[s.tr] == f)[0], min(a.train_cap, int((s.y[s.tr] == f).sum())), replace=False)
                    for f in np.unique(s.y[s.tr])]
            s.tr = np.sort(s.tr[np.concatenate(keep)])
        s.fams = sorted(set(s.y[s.tr].tolist()))
    return sites, fams


def subset(s, idx):
    return s.Xn[idx], s.Xc[idx], s.y[idx]


def mask_for(fids, n, dev):
    m = torch.zeros(n, dtype=torch.bool, device=dev)
    m[list(fids)] = True
    return m


def build(method, n_classes, all_slots):
    if method == 'canon_zf':
        return CanonZF(all_slots, n_classes)
    if method == 'canon_tf':
        return CanonTF(all_slots, n_classes)
    mode = {'fedxa': 'desc', 'fedxa_ft': 'desc', 'scratch': 'desc', 'fedrep': 'desc', 'local': 'desc', 'anon': 'anon', 'name': 'name', 'desc_only': 'desc_only'}[method]
    return FedXANet(n_classes, mode=mode)


def log(rec):
    rec['time'] = time.strftime('%Y-%m-%d %H:%M:%S')
    with open(a.out, 'a') as f:
        f.write(json.dumps(rec) + '\n')
    print(json.dumps(rec)[:400], flush=True)


def canonical_slots(sites):
    """Hand-mapped canonical vocabulary = (quantity,direction,stat) slots that appear in >= 2 exporters."""
    by = {}
    for s in sites:
        for c in s.num_cols + s.cat_cols:
            d = s.desc[c]
            by.setdefault((d['quantity'], d['direction'], d['stat']), set()).add(s.exporter)
    return sorted(k for k, v in by.items() if len(v) >= 2 and k[0] != 'unknown')


def train_fed(method, train_sites, n_classes, seed, slots):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    fts = {s.name: FeatTable(s, i).to(dev) for i, s in enumerate(train_sites)}
    masks = {s.name: mask_for(s.fams, n_classes, dev) for s in train_sites}
    dps = dp_configs(method, train_sites)
    bs_tr = (a.dp_bs or a.bs) if USE_DP else a.bs
    lr_tr = (a.dp_lr or a.lr) if USE_DP else a.lr
    steps = {s.name: 0 for s in train_sites}
    if method == 'local':
        models = {}
        for s in train_sites:
            m = build(method, n_classes, slots).to(dev)
            steps[s.name] += local_train(m, subset(s, s.tr), fts[s.name], masks[s.name], dev,
                                         a.rounds * a.local_epochs, bs_tr, lr_tr, rng, dps[s.name])
            models[s.name] = m
        return models, fts, masks, epsilons(train_sites, steps, dps)
    g = build(method, n_classes, slots).to(dev)
    heads = {s.name: None for s in train_sites}          # FedRep: classifier heads stay on each site
    for r in range(a.rounds):
        states, w = [], []
        for s in train_sites:
            m = copy.deepcopy(g)
            if method == 'fedrep' and heads[s.name] is not None:
                m.head.load_state_dict(heads[s.name])
            steps[s.name] += local_train(m, subset(s, s.tr), fts[s.name], masks[s.name], dev, a.local_epochs,
                                         bs_tr, lr_tr, rng, dps[s.name])
            st = {k: v.detach().clone() for k, v in m.state_dict().items()}
            if method == 'fedrep':
                heads[s.name] = {k[5:]: v for k, v in st.items() if k.startswith('head.')}
                st = {k: v for k, v in st.items() if not k.startswith('head.')}
            states.append(st)
            w.append(len(s.tr))
        g.load_state_dict(fedavg(states, w), strict=(method != 'fedrep'))
    if method == 'fedrep':
        models = {}
        for s in train_sites:
            m = copy.deepcopy(g)
            m.head.load_state_dict(heads[s.name])
            models[s.name] = m
        return models, fts, masks, epsilons(train_sites, steps, dps)
    if method == 'fedxa_ft':                 # personalisation: each site fine-tunes the global model locally
        models = {}
        for s in train_sites:
            m = copy.deepcopy(g)
            steps[s.name] += local_train(m, subset(s, s.tr), fts[s.name], masks[s.name], dev, a.ft_epochs, bs_tr,
                                         lr_tr * 0.5, rng, dps[s.name])
            models[s.name] = m
        return models, fts, masks, epsilons(train_sites, steps, dps)
    return {s.name: g for s in train_sites}, fts, masks, epsilons(train_sites, steps, dps)


def n_dp_steps(s, epochs, bs):
    q = min(1.0, bs / len(s.tr))
    return max(1, int(round(epochs / q))), q


def dp_configs(method, train_sites):
    """Per-site DP config. With --dp_target_eps the noise multiplier is calibrated per site
    (RDP accountant, delta=1e-5) from that site's sampling rate and its total number of DP steps."""
    if not USE_DP:
        return {s.name: None for s in train_sites}
    bs = a.dp_bs or a.bs
    out = {}
    for s in train_sites:
        if a.dp_target_eps > 0:
            from opacus.accountants.utils import get_noise_multiplier
            ep = a.rounds * a.local_epochs + (a.ft_epochs if method == 'fedxa_ft' else 0)
            n, q = n_dp_steps(s, 1, bs)
            sigma = get_noise_multiplier(target_epsilon=a.dp_target_eps, target_delta=1e-5, sample_rate=q,
                                         steps=n * ep, accountant='rdp', epsilon_tolerance=0.01)
        else:
            sigma = a.dp_sigma
        out[s.name] = {'sigma': float(sigma), 'clip': a.dp_clip, 'opt': a.dp_opt, 'wd': a.dp_wd}
    return out


def epsilons(train_sites, steps, dps=None):
    if not USE_DP:
        return None
    from opacus.accountants import RDPAccountant
    bs = a.dp_bs or a.bs
    out = {}
    for s in train_sites:
        acc = RDPAccountant()
        sig = dps[s.name]['sigma'] if dps else a.dp_sigma
        acc.history = [(sig, min(1.0, bs / len(s.tr)), steps[s.name])]
        out[s.name] = round(float(acc.get_epsilon(1e-5)), 3)
    return out


def report(method, seed, models, sites, fts, masks, setting, extra=None):
    for s in sites:
        p = evaluate(models[s.name], subset(s, s.te), fts[s.name], masks[s.name], dev)
        pv = evaluate(models[s.name], subset(s, s.va), fts[s.name], masks[s.name], dev)
        rec = {'tag': a.tag, 'setting': setting, 'method': method, 'seed': seed, 'site': s.name,
               'n_train': int(len(s.tr)), 'n_test': int(len(s.te)),
               'test_macro_f1': macro_f1(s.y[s.te], p, s.fams), 'val_macro_f1': macro_f1(s.y[s.va], pv, s.fams),
               'test_acc': float((p == s.y[s.te]).mean()), 'rounds': a.rounds, 'dp_sigma': a.dp_sigma,
               'train_cap': a.train_cap, 'dp_cfg': DPCFG,
               'sites': a.sites}
        if extra:
            rec.update(extra)
        log(rec)


def bin_f1(y, p, benign):
    yt, pt = (y != benign), (p != benign)
    tp = np.sum(yt & pt); fp = np.sum(~yt & pt); fn = np.sum(yt & ~pt)
    return float(2 * tp / (2 * tp + fp + fn)) if tp + fp + fn else float('nan')


def few_shot(model, s, ft, n_classes, seen, k, seed):
    """K labelled flows per family of the new site; fine-tune the head only (encoder frozen)."""
    rng = np.random.default_rng(seed)
    m = copy.deepcopy(model)
    fams_new = sorted(set(s.y[s.tr].tolist()))
    if k == 0:
        use = [f for f in fams_new if f in seen]
        mask = mask_for(use, n_classes, dev)
        p = evaluate(m, subset(s, s.te), ft, mask, dev)
        return macro_f1(s.y[s.te], p, use), use, bin_f1(s.y[s.te], p, BENIGN)
    idx = np.concatenate([rng.choice(np.where(s.y[s.tr] == f)[0], min(k, (s.y[s.tr] == f).sum()), replace=False)
                          for f in fams_new])
    idx = s.tr[idx]
    for n_, p_ in m.named_parameters():
        p_.requires_grad = bool(a.fs_full) or n_.startswith('head') or n_.startswith('net.5')
    mask = mask_for(fams_new, n_classes, dev)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-3)
    m.train()
    for _ in range(60 if a.fs_full else 30):
        for b in batches(len(idx), 64, rng):
            ii = idx[b]
            lo = m(torch.from_numpy(s.Xn[ii]).to(dev), torch.from_numpy(s.Xc[ii]).to(dev), ft)
            loss = masked_ce(lo, torch.from_numpy(s.y[ii]).to(dev), mask)
            opt.zero_grad(); loss.backward(); opt.step()
    p = evaluate(m, subset(s, s.te), ft, mask, dev)
    return macro_f1(s.y[s.te], p, fams_new), fams_new, bin_f1(s.y[s.te], p, BENIGN)


def scratch_k(s, ft, n_classes, k, seed):
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    m = FedXANet(n_classes, mode='desc').to(dev)
    fams_new = sorted(set(s.y[s.tr].tolist()))
    idx = np.concatenate([rng.choice(np.where(s.y[s.tr] == f)[0], min(k, (s.y[s.tr] == f).sum()), replace=False)
                          for f in fams_new])
    idx = s.tr[idx]
    mask = mask_for(fams_new, n_classes, dev)
    sub = (s.Xn[idx], s.Xc[idx], s.y[idx])
    local_train(m, sub, ft, mask, dev, 60, 64, 1e-3, rng, None)
    p = evaluate(m, subset(s, s.te), ft, mask, dev)
    return macro_f1(s.y[s.te], p, fams_new), fams_new, bin_f1(s.y[s.te], p, BENIGN)


for seed in a.seeds:
    sites, fams = load(seed)
    n_classes = len(fams)
    BENIGN = fams.index('Benign')
    slots = canonical_slots(sites)
    for method in a.methods:
        t0 = time.time()
        if a.setting == 'fed':
            models, fts, masks, eps = train_fed(method, sites, n_classes, seed, slots)
            if a.save_models and method not in ('local', 'fedrep', 'fedxa_ft'):
                os.makedirs(a.save_models, exist_ok=True)
                torch.save({'state': models[sites[0].name].state_dict(), 'method': method, 'fams': [str(f) for f in fams],
                            'sites': list(a.sites), 'seed': int(seed), 'block_s': int(a.block_s), 'max_rows': int(a.max_rows)},
                           os.path.join(a.save_models, f'{a.tag}_{method}_s{seed}.pt'))
            report(method, seed, models, sites, fts, masks, 'fed', {'secs': round(time.time() - t0, 1), 'eps': eps})
        else:
            if method in ('local', 'fedxa_ft', 'fedrep'):
                continue
            groups = ([[s] for s in sites] if a.setting == 'loso'
                      else [[s for s in sites if s.source == src] for src in sorted({s.source for s in sites})])
            for group in groups:
                if method == 'scratch':      # no federation: each new site trains from scratch on its K labels
                    for hold in group:
                        ft_new = FeatTable(hold, 0).to(dev)
                        for k in a.kshots:
                            if k == 0:
                                continue
                            f1, used, bf1 = scratch_k(hold, ft_new, n_classes, k, seed)
                            log({'test_binary_attack_f1': bf1, 'n_families_scored': len(used), 'eps': None,
                                 'tag': a.tag, 'setting': a.setting, 'method': 'scratch', 'seed': seed,
                                 'site': hold.name, 'k': k, 'test_macro_f1': f1,
                                 'families_scored': [fams[i] for i in used], 'rounds': a.rounds, 'dp_sigma': 0.0,
                                 'secs': round(time.time() - t0, 1)})
                    continue
                train_sites = [s for s in sites if all(s is not h for h in group)]
                models, fts, masks, eps = train_fed(method, train_sites, n_classes, seed, slots)
                g = models[train_sites[0].name]
                seen = set(f for s in train_sites for f in s.fams)
                for hold in group:
                    ft_new = FeatTable(hold, len(train_sites)).to(dev)
                    for k in a.kshots:
                        f1, used, bf1 = few_shot(g, hold, ft_new, n_classes, seen, k, seed)
                        log({'test_binary_attack_f1': bf1, 'n_families_scored': len(used), 'eps': eps,
                             'fs_full': a.fs_full, 'tag': a.tag, 'setting': a.setting, 'method': method, 'seed': seed,
                             'site': hold.name, 'k': k, 'test_macro_f1': f1,
                             'families_scored': [fams[i] for i in used], 'train_sites': [s.name for s in train_sites],
                             'rounds': a.rounds, 'dp_sigma': a.dp_sigma, 'dp_cfg': DPCFG,
                             'secs': round(time.time() - t0, 1)})
print('RUN_DONE', flush=True)
