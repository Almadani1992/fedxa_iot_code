"""
Concept-level explanations for FedXA and their agreement ACROSS EXPORTERS of the same traffic.

For a saved global model, per test flow we compute token attributions
    a_j = || token_j * d(logit_pred)/d(token_j) ||_1   (gradient x input on the token embedding)
and sum them per CONCEPT = (quantity, direction) of the feature descriptor, so that features
from different exporters that measure the same thing are pooled. For every traffic source with
>= 2 exporters and every attack family present in both, we compare the mean concept-importance
vectors (Spearman rho over the union of concepts; top-5 overlap).  Faithfulness: deletion test —
replace the top-k concepts' tokens by the learned 'missing' token and measure the drop in the
predicted-class probability vs deleting k random concepts.
Usage: python explain_fedxa.py model.pt sites_dir out_json [max_per_family]
"""
import sys, os, json
from collections import defaultdict
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fedxa import Site, FeatTable, FedXANet, time_block_split  # noqa

ck = torch.load(sys.argv[1], map_location='cpu')
sites_dir, out = sys.argv[2], sys.argv[3]
per_fam = int(sys.argv[4]) if len(sys.argv) > 4 else 300
dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
fams = ck['fams']
mode = {'fedxa': 'desc', 'anon': 'anon', 'name': 'name', 'desc_only': 'desc_only'}[ck['method']]
model = FedXANet(len(fams), mode=mode)
model.load_state_dict(ck['state'])
model.to(dev).eval()


def concept(d):
    return f"{d['quantity']}|{d['direction']}"


def token_attr(site, ft, idx):
    xn = torch.from_numpy(site.Xn[idx]).to(dev)
    xc = torch.from_numpy(site.Xc[idx]).to(dev)
    from fedxa import ple
    fe = model.feat_emb(ft)
    enc, nanm = ple(xn)
    vn = model.val(enc)
    vn = torch.where(nanm.unsqueeze(-1), model.miss.expand_as(vn), vn)
    tok = (torch.cat([vn, model.cat(xc)], 1) + fe.unsqueeze(0)).detach().requires_grad_(True)
    B = tok.shape[0]
    h = torch.cat([model.cls.expand(B, -1, -1), tok], 1)
    lo = model.head(model.norm(model.enc(h))[:, 0])
    pred = lo.argmax(1)
    lo.gather(1, pred[:, None]).sum().backward()
    att = (tok * tok.grad).abs().sum(-1).detach().cpu().numpy()      # (B, F)
    return att, pred.cpu().numpy(), tok.detach()


@torch.no_grad()
def prob_with_deleted(site, ft, tok, pred, del_mask):
    """del_mask (B,F) bool -> replace tokens by missing-token + feature embedding"""
    fe = model.feat_emb(ft)
    rep = model.miss.view(1, 1, -1) + fe.unsqueeze(0)
    t2 = torch.where(torch.from_numpy(del_mask).to(dev).unsqueeze(-1), rep.expand_as(tok), tok)
    B = t2.shape[0]
    h = torch.cat([model.cls.expand(B, -1, -1), t2], 1)
    p = torch.softmax(model.head(model.norm(model.enc(h))[:, 0]), 1)
    return p.gather(1, torch.from_numpy(pred)[:, None].to(dev)).squeeze(1).cpu().numpy()


res = {'model': os.path.basename(sys.argv[1]), 'sites': {}, 'agreement': [], 'deletion': {}}
imp = {}          # (site, family) -> {concept: mean attribution share}
rng = np.random.default_rng(0)
for i, name in enumerate(ck['sites']):
    s = Site(os.path.join(sites_dir, name + '.npz'), os.path.join(sites_dir, name + '.json'), ck['max_rows'],
             ck['seed'])
    fid = {f: j for j, f in enumerate(fams)}
    s.y = np.array([fid[f] for f in s.yf])
    _, _, te = time_block_split(s.t, s.y, ck['seed'], ck['block_s'])
    ft = FeatTable(s, i).to(dev)
    cols = s.num_cols + s.cat_cols
    conc = [concept(s.desc[c]) for c in cols]
    uc = sorted(set(conc))
    cidx = {c: k for k, c in enumerate(uc)}
    M = np.zeros((len(cols), len(uc)))
    for j, c in enumerate(conc):
        M[j, cidx[c]] = 1
    dels = {'top': [], 'rand': []}
    for f in sorted(set(s.y[te].tolist())):
        ii = te[s.y[te] == f]
        ii = rng.choice(ii, min(per_fam, len(ii)), replace=False)
        A, P, T = [], [], []
        for b in range(0, len(ii), 128):
            att, pr, tok = token_attr(s, ft, ii[b:b + 128])
            A.append(att); P.append(pr)
            # deletion: top-3 concepts vs 3 random concepts, per flow
            ca = att @ M                                         # (B, C)
            top = np.argsort(-ca, 1)[:, :3]
            rnd = np.stack([rng.choice(len(uc), 3, replace=False) for _ in range(len(pr))])
            for key, sel in (('top', top), ('rand', rnd)):
                dm = np.zeros_like(att, dtype=bool)
                for r in range(len(pr)):
                    dm[r] = M[:, sel[r]].sum(1) > 0
                base = prob_with_deleted(s, ft, tok, pr, np.zeros_like(dm))
                after = prob_with_deleted(s, ft, tok, pr, dm)
                dels[key].extend((base - after).tolist())
        A = np.concatenate(A)
        share = (A @ M) / np.clip((A @ M).sum(1, keepdims=True), 1e-12, None)
        imp[(name, fams[f])] = dict(zip(uc, share.mean(0).round(5).tolist()))
    res['deletion'][name] = {'mean_drop_top3_concepts': float(np.mean(dels['top'])),
                             'mean_drop_random3_concepts': float(np.mean(dels['rand']))}
    res['sites'][name] = {'source': s.source, 'exporter': s.exporter}

# cross-exporter agreement
from scipy.stats import spearmanr  # noqa
by_src = defaultdict(list)
for n, v in res['sites'].items():
    by_src[v['source']].append(n)
for src, names in by_src.items():
    for a_i in range(len(names)):
        for b_i in range(a_i + 1, len(names)):
            A, B = names[a_i], names[b_i]
            for f in fams:
                if (A, f) in imp and (B, f) in imp:
                    ca, cb = imp[(A, f)], imp[(B, f)]
                    keys = sorted(set(ca) | set(cb))
                    va = np.array([ca.get(k, 0) for k in keys]); vb = np.array([cb.get(k, 0) for k in keys])
                    rho = spearmanr(va, vb).correlation
                    sh = sorted(set(ca) & set(cb))
                    rho_sh = (spearmanr([ca[k] for k in sh], [cb[k] for k in sh]).correlation
                              if len(sh) >= 3 else float('nan'))
                    t5a = set(np.array(keys)[np.argsort(-va)[:5]]); t5b = set(np.array(keys)[np.argsort(-vb)[:5]])
                    res['agreement'].append({'source': src, 'a': A, 'b': B, 'family': f, 'spearman': float(rho), 'spearman_shared': float(rho_sh),
                                             'top5_overlap': len(t5a & t5b) / 5,
                                             'shared_concepts': len(set(ca) & set(cb)), 'union': len(keys)})
res['importance'] = {f'{k[0]}::{k[1]}': v for k, v in imp.items()}
json.dump(res, open(out, 'w'), indent=1)
print(json.dumps({'deletion': res['deletion'],
                  'agreement_mean_rho': float(np.nanmean([x['spearman'] for x in res['agreement']]))
                  if res['agreement'] else None}, indent=1))
