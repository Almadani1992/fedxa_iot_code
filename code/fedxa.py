"""
FedXA-IDS: exporter-agnostic federated intrusion detection (reference implementation).

Each flow = a SET of feature tokens. Token for feature f with value x:
    token = ValueEnc(x; descriptor) + FeatEmb(descriptor of f)
FeatEmb modes (the C4 ablation):
    'desc'      : E_q[quantity] + E_d[direction] + E_s[stat] + E_u[unit] + E_w[name word-pieces]   (ours)
    'desc_only' : structured descriptor only (no name words)
    'name'      : name word-pieces only (TransTab-like)
    'anon'      : one private embedding per (site, column) -> no shared meaning across exporters
Numeric values: canonical units (s, bytes, bytes/s) -> sign*log1p(|x|) -> piecewise-linear encoding
with FIXED bin edges (no site statistics leave the client). Categorical values: md5 hash bucket embedding.
Encoder: Transformer without positional encoding (permutation invariant) + [CLS].
Head: one linear layer over the union of attack families; logits of families absent at a
site are masked during that site's training (the site never sees them).

Methods (all share encoder size, optimiser, rounds, data, seeds):
    fedxa      : FedAvg over everything, FeatEmb='desc'
    local      : each site trains alone (same model)
    canon_zf   : canonical fixed schema (one slot per (quantity,direction,stat)); absent slots
                 zero-filled + MLP, FedAvg (BRIDGE / Rassam-style hand-mapped schema)
    anon / name / desc_only : FedXA with another FeatEmb (ablation)
Optional sample-level DP-SGD (Poisson sampling, per-sample clipping, Gaussian noise) via torch.func,
accounted with Opacus RDP accountant.
"""
from __future__ import annotations
import os, sys, json, math, time, re, hashlib, argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from descriptors import QUANTITIES, DIRECTIONS, STATS, UNITS, TO_SECONDS  # noqa

N_BINS = 48
LOG_LO, LOG_HI = -14.0, 34.0          # sign-log range covered by the fixed bins
HASH_BUCKETS = 4096
WORD_BUCKETS = 2048


# ------------------------------------------------------------------ data
class Site:
    def __init__(self, path_npz, path_json, max_rows=None, seed=0):
        z = np.load(path_npz, allow_pickle=True)   # our own files; y_* may be object arrays
        self.meta = json.load(open(path_json))
        self.name = self.meta['site']
        self.source, self.exporter = self.meta['source'], self.meta['exporter']
        self.num_cols, self.cat_cols = self.meta['num_cols'], self.meta['cat_cols']
        self.desc = self.meta['descriptors']
        Xn = z['X_num'].astype(np.float64)
        # canonical units
        for j, c in enumerate(self.num_cols):
            d = self.desc[c]
            if d['unit'] in TO_SECONDS:
                Xn[:, j] *= TO_SECONDS[d['unit']]
            if d['quantity'] == 'rate_bytes' and (d['source'] == 'explicit:argus' or c.upper().endswith('AVG_THROUGHPUT')):
                Xn[:, j] /= 8.0
        Xn = np.sign(Xn) * np.log1p(np.abs(Xn))
        Xn[~np.isfinite(Xn)] = np.nan
        self.Xn = Xn.astype(np.float32)
        self.Xc = (z['X_cat'] % HASH_BUCKETS).astype(np.int64)
        self.yf = z['y_family'].astype(str)
        self.t = z['t'].astype(np.float64)
        off_p = os.path.join(os.path.dirname(path_npz), 'clock_offsets.json')
        self.clock_offset = 0.0
        if os.path.exists(off_p):
            self.clock_offset = float(json.load(open(off_p)).get(self.name, 0.0))
            self.t = self.t + self.clock_offset
        ok = ~np.char.startswith(self.yf.astype(str), 'Other:nan')
        if not ok.all():
            self.Xn, self.Xc, self.yf, self.t = self.Xn[ok], self.Xc[ok], self.yf[ok], self.t[ok]
        self.n_dropped_unlabeled = int((~ok).sum())
        if max_rows and len(self.yf) > max_rows:
            idx = np.random.default_rng(seed).choice(len(self.yf), max_rows, replace=False)
            self.Xn, self.Xc, self.yf, self.t = self.Xn[idx], self.Xc[idx], self.yf[idx], self.t[idx]


def time_block_split(t, y, seed, block_s=3600, frac=(0.6, 0.2, 0.2)):
    """Assign whole time blocks to train/val/test (hash of block id). Rows with NaN time fall
    back to a random split. Returns index arrays."""
    rng = np.random.default_rng(seed)
    blk = np.floor(np.nan_to_num(t, nan=-1.0) / block_s).astype(np.int64)
    ub = np.unique(blk[blk >= 0])
    h = np.array([int(hashlib.md5(f'{b}:{seed}'.encode()).hexdigest()[:8], 16) / 2**32 for b in ub])
    part = {b: (0 if u < frac[0] else (1 if u < frac[0] + frac[1] else 2)) for b, u in zip(ub, h)}
    p = np.array([part.get(b, -1) for b in blk])
    nan = p < 0
    p[nan] = rng.choice(3, nan.sum(), p=list(frac))
    return [np.where(p == k)[0] for k in range(3)]


# ------------------------------------------------------------------ feature vocabulary
def name_words(c):
    s = re.sub(r'([a-z])([A-Z])', r'\1 \2', c)
    return [w for w in re.split(r'[^a-zA-Z0-9]+', s.lower()) if w][:6]


def wid(w):
    return 1 + int(hashlib.md5(w.encode()).hexdigest()[:8], 16) % (WORD_BUCKETS - 1)


class FeatTable:
    """Per-site tensors describing its columns (num first, then cat)."""
    def __init__(self, site: Site, site_index: int):
        cols = site.num_cols + site.cat_cols
        D = site.desc
        self.q = torch.tensor([QUANTITIES.index(D[c]['quantity']) if D[c]['quantity'] in QUANTITIES
                               else QUANTITIES.index('unknown') for c in cols])
        self.d = torch.tensor([DIRECTIONS.index(D[c]['direction']) for c in cols])
        self.s = torch.tensor([STATS.index(D[c]['stat']) for c in cols])
        self.u = torch.tensor([UNITS.index(D[c]['unit']) for c in cols])
        W = np.zeros((len(cols), 6), dtype=np.int64)
        for i, c in enumerate(cols):
            ws = [wid(w) for w in name_words(c)]
            W[i, :len(ws)] = ws
        self.w = torch.tensor(W)
        self.anon = torch.tensor([site_index * 256 + i for i in range(len(cols))])
        self.n_num, self.n_cat = len(site.num_cols), len(site.cat_cols)
        # canonical slot (quantity, direction, stat) for the zero-fill baseline
        self.slot = [(D[c]['quantity'], D[c]['direction'], D[c]['stat']) for c in cols]

    def to(self, dev):
        for k in ('q', 'd', 's', 'u', 'w', 'anon'):
            setattr(self, k, getattr(self, k).to(dev))
        return self


# ------------------------------------------------------------------ model
def ple(x):
    """piecewise-linear encoding with fixed edges; x: (B, F) sign-log values, NaN allowed"""
    edges = torch.linspace(LOG_LO, LOG_HI, N_BINS + 1, device=x.device)
    lo, hi = edges[:-1], edges[1:]
    xv = torch.nan_to_num(x, nan=0.0).unsqueeze(-1)
    e = ((xv - lo) / (hi - lo)).clamp(0, 1)
    return e, torch.isnan(x)


class FedXANet(nn.Module):
    def __init__(self, n_classes, mode='desc', D=64, L=3, H=4, n_anon=8 * 256, dropout=0.1):
        super().__init__()
        self.mode = mode
        self.Eq, self.Ed = nn.Embedding(len(QUANTITIES), D), nn.Embedding(len(DIRECTIONS), D)
        self.Es, self.Eu = nn.Embedding(len(STATS), D), nn.Embedding(len(UNITS), D)
        self.Ew = nn.Embedding(WORD_BUCKETS, D, padding_idx=0)
        self.Ea = nn.Embedding(n_anon, D)
        self.val = nn.Sequential(nn.Linear(N_BINS, D), nn.GELU(), nn.Linear(D, D))
        self.miss = nn.Parameter(torch.zeros(D))
        self.cat = nn.Embedding(HASH_BUCKETS, D)
        self.cls = nn.Parameter(torch.zeros(1, 1, D))
        layer = nn.TransformerEncoderLayer(D, H, 2 * D, dropout, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, L)
        self.norm = nn.LayerNorm(D)
        self.head = nn.Linear(D, n_classes)

    def feat_emb(self, ft: FeatTable):
        if self.mode == 'anon':
            return self.Ea(ft.anon)
        e = 0
        if self.mode in ('desc', 'desc_only'):
            e = self.Eq(ft.q) + self.Ed(ft.d) + self.Es(ft.s) + self.Eu(ft.u)
        if self.mode in ('desc', 'name'):
            w = self.Ew(ft.w)                                    # (F, 6, D)
            m = (ft.w > 0).float().unsqueeze(-1)
            e = e + (w * m).sum(1) / m.sum(1).clamp(min=1)
        return e

    def forward(self, xn, xc, ft: FeatTable, return_tokens=False):
        B = xn.shape[0]
        fe = self.feat_emb(ft)                                   # (F, D)
        enc, nanm = ple(xn)
        vn = self.val(enc)
        vn = torch.where(nanm.unsqueeze(-1), self.miss.expand_as(vn), vn)
        vc = self.cat(xc)
        tok = torch.cat([vn, vc], 1) + fe.unsqueeze(0)
        h = torch.cat([self.cls.expand(B, -1, -1), tok], 1)
        h = self.norm(self.enc(h))
        out = self.head(h[:, 0])
        return (out, tok) if return_tokens else out


class CanonTF(FedXANet):
    """Same Transformer as FedXA, but over a FIXED canonical schema: one token per canonical
    (quantity, direction, stat) slot with a learned slot embedding; a slot the site does not
    export gets the learned 'missing' token (zero-fill equivalent). Isolates schema handling
    from architecture."""
    def __init__(self, slots, n_classes, **kw):
        super().__init__(n_classes, mode='desc', **kw)
        self.slots = {tuple(x): i for i, x in enumerate(slots)}
        self.n_slots = len(slots)
        self.slot_emb = nn.Embedding(self.n_slots, self.cls.shape[-1])
        self._cache = {}

    def _maps(self, ft):
        key = id(ft)
        if key not in self._cache:
            num_src = [-1] * self.n_slots
            cat_src = [-1] * self.n_slots
            for j, sl in enumerate(ft.slot):
                k = self.slots.get(tuple(sl))
                if k is None:
                    continue
                if j < ft.n_num and num_src[k] < 0:
                    num_src[k] = j
                elif j >= ft.n_num and cat_src[k] < 0:
                    cat_src[k] = j - ft.n_num
            self._cache[key] = (torch.tensor(num_src), torch.tensor(cat_src))
        return self._cache[key]

    def forward(self, xn, xc, ft, return_tokens=False):
        num_src, cat_src = (t.to(xn.device) for t in self._maps(ft))
        B = xn.shape[0]
        nan_col = torch.full((B, 1), float('nan'), device=xn.device)
        xs = torch.cat([xn, nan_col], 1)[:, torch.where(num_src >= 0, num_src, xn.shape[1])]
        enc, nanm = ple(xs)
        v = self.val(enc)
        v = torch.where(nanm.unsqueeze(-1), self.miss.expand_as(v), v)
        if xc.shape[1]:
            zc = torch.cat([xc, torch.zeros(B, 1, dtype=xc.dtype, device=xc.device)], 1)
            cv = self.cat(zc[:, torch.where(cat_src >= 0, cat_src, xc.shape[1])])
            v = v + cv * (cat_src >= 0).float().view(1, -1, 1)
        tok = v + self.slot_emb.weight.unsqueeze(0)
        h = torch.cat([self.cls.expand(B, -1, -1), tok], 1)
        h = self.norm(self.enc(h))
        out = self.head(h[:, 0])
        return (out, tok) if return_tokens else out


class CanonZF(nn.Module):
    """Hand-mapped canonical schema + zero fill + MLP (BRIDGE/Rassam-style baseline)."""
    def __init__(self, slots, n_classes, D=128):
        super().__init__()
        self.slots = {s: i for i, s in enumerate(slots)}
        n = len(slots)
        self.net = nn.Sequential(nn.Linear(2 * n, D), nn.GELU(), nn.Dropout(0.1), nn.Linear(D, D), nn.GELU(),
                                 nn.Linear(D, n_classes))
        self.n = n

    def forward(self, xn, xc, ft: FeatTable):
        B = xn.shape[0]
        v = torch.zeros(B, self.n, device=xn.device)
        pres = torch.zeros(B, self.n, device=xn.device)
        cat_val = (xc.float() / HASH_BUCKETS) if xc.shape[1] else xc.float()
        allv = torch.cat([torch.nan_to_num(xn, nan=0.0) / 10.0, cat_val], 1)
        for j, s in enumerate(ft.slot):
            k = self.slots.get(s)
            if k is not None:
                v[:, k] = allv[:, j]       # if two columns share a slot the last one wins (as in zero-fill maps)
                pres[:, k] = 1.0
        return self.net(torch.cat([v, pres], 1))


# ------------------------------------------------------------------ training helpers
def batches(n, bs, rng, shuffle=True):
    idx = rng.permutation(n) if shuffle else np.arange(n)
    for i in range(0, n, bs):
        yield idx[i:i + bs]


def masked_ce(logits, y, mask):
    return F.cross_entropy(logits.masked_fill(~mask, -1e4), y)


@torch.no_grad()
def evaluate(model, X, ft, classes_mask, dev, bs=1024):
    model.eval()
    xn, xc, y = X
    preds = []
    for i in range(0, len(y), bs):
        lo = model(torch.from_numpy(xn[i:i + bs]).to(dev), torch.from_numpy(xc[i:i + bs]).to(dev), ft)
        if classes_mask is not None:
            lo = lo.masked_fill(~classes_mask, -1e4)
        preds.append(lo.argmax(1).cpu().numpy())
    p = np.concatenate(preds) if preds else np.array([], dtype=int)
    return p


def macro_f1(y, p, labels):
    f1s = []
    for c in labels:
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        if tp + fn == 0:
            continue
        f1s.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f1s)) if f1s else float('nan')


_USED = {}


def _used_params(model, xb, cb, yb, mask, ft):
    """names of parameters that actually receive gradient (others are left out of DP-SGD)"""
    key = (id(model), id(ft))
    if key not in _USED:
        model.zero_grad(set_to_none=True)
        masked_ce(model(xb[:2], cb[:2], ft), yb[:2], mask).backward()
        _USED[key] = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is not None]
        model.zero_grad(set_to_none=True)
    return _USED[key]


def dp_step(model, xb, cb, yb, mask, ft, opt, clip, sigma, expected_bs, chunk=32):
    """One DP-SGD step (Poisson batch already drawn): per-sample gradients via torch.func in
    micro-batches of `chunk`, each clipped to `clip`, summed, then ONE Gaussian noise draw
    N(0, (sigma*clip)^2) is added and the sum is divided by the expected batch size."""
    from torch.func import functional_call, vmap, grad
    names = _used_params(model, xb, cb, yb, mask, ft)
    pdict = dict(model.named_parameters())
    params = {k: pdict[k].detach() for k in names}
    buffers = {k: v.detach() for k, v in model.named_buffers()}

    def loss_one(p, b, x, c, y):
        lo = functional_call(model, (p, b), (x.unsqueeze(0), c.unsqueeze(0), ft))
        return masked_ce(lo, y.unsqueeze(0), mask)
    acc = {k: torch.zeros_like(v) for k, v in params.items()}
    for i in range(0, xb.shape[0], chunk):
        g = vmap(grad(loss_one), in_dims=(None, None, 0, 0, 0), randomness='different')(
            params, buffers, xb[i:i + chunk], cb[i:i + chunk], yb[i:i + chunk])
        norms = torch.sqrt(sum((gi.reshape(gi.shape[0], -1) ** 2).sum(1) for gi in g.values()))
        scale = (clip / (norms + 1e-12)).clamp(max=1.0)
        for k in acc:
            acc[k] += (g[k] * scale.view(-1, *([1] * (g[k].dim() - 1)))).sum(0)
        del g
    model.zero_grad(set_to_none=True)
    for k, v in acc.items():
        pdict[k].grad = (v + torch.randn_like(v) * sigma * clip) / expected_bs
    opt.step(); opt.zero_grad(set_to_none=True)


def local_train(model, data, ft, mask, dev, epochs, bs, lr, rng, dp=None):
    model.train()
    if dp is not None and dp.get('opt') == 'sgd':
        opt = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=dp.get('wd', 0.0))
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=(dp.get('wd', 1e-4) if dp else 1e-4))
    xn, xc, y = data
    n = len(y)
    steps = 0
    if dp is None:
        for _ in range(epochs):
            for b in batches(n, bs, rng):
                lo = model(torch.from_numpy(xn[b]).to(dev), torch.from_numpy(xc[b]).to(dev), ft)
                loss = masked_ce(lo, torch.from_numpy(y[b]).to(dev), mask)
                opt.zero_grad(set_to_none=True); loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
                steps += 1
    else:
        q = bs / n
        n_steps = max(1, int(round(epochs / q)))
        for _ in range(n_steps):
            b = np.where(rng.random(n) < q)[0]
            if len(b) == 0:
                continue
            dp_step(model, torch.from_numpy(xn[b]).to(dev), torch.from_numpy(xc[b]).to(dev),
                    torch.from_numpy(y[b]).to(dev), mask, ft, opt, dp['clip'], dp['sigma'], bs)
            steps += 1
    return steps


def fedavg(states, weights):
    tot = float(sum(weights))
    out = {}
    for k in states[0]:
        if states[0][k].dtype.is_floating_point:
            out[k] = sum(s[k] * (w / tot) for s, w in zip(states, weights))
        else:
            out[k] = states[0][k]
    return out
