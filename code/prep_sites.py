"""
Build one site file per (traffic source, exporter) from the raw public releases.

* Streams huge CSVs in chunks (also straight out of .zip files).
* Keeps the ORIGINAL column names (needed for exporter-agnostic descriptors).
* Drops identifiers (IPs, ports, flow ids); keeps the flow start time separately
  (used only to build time-block splits, never as a model input).
* Maps raw attack names to shared attack families (FAMILY_MAP); raw label kept too.
* Exact uniform per-class sample (cap per class) via random-key reservoir, then
  removes exact duplicate rows (same features + same label) inside the site.

Usage:
  python prep_sites.py --source toniot --exporter netflow --out data/sites ^
         --inputs "data/raw/uq/02934...zip::NF-ToN-IoT-v3.csv" --cap 30000
"""
import argparse, os, sys, json, zipfile, re, time, hashlib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from descriptors import describe, coverage  # noqa: E402

FAMILY_MAP = {
    'normal': 'Benign', 'benign': 'Benign',
    'dos': 'DoS', 'ddos': 'DDoS',
    'scanning': 'Scanning', 'reconnaissance': 'Scanning', 'recon': 'Scanning', 'portscan': 'Scanning',
    'backdoor': 'Backdoor', 'backdoors': 'Backdoor',
    'injection': 'Injection', 'xss': 'XSS', 'password': 'BruteForce', 'bruteforce': 'BruteForce',
    'ransomware': 'Ransomware', 'mitm': 'MITM', 'theft': 'Theft',
    'exploits': 'Exploits', 'fuzzers': 'Fuzzers', 'generic': 'Generic', 'shellcode': 'Shellcode',
    'analysis': 'Analysis', 'worms': 'Worms',
}
PROTO = {'tcp': 6, 'udp': 17, 'icmp': 1, 'igmp': 2, 'ipv6-icmp': 58, 'icmpv6': 58, 'sctp': 132, 'arp': 254}

ARGUS_COLS = ['srcip', 'sport', 'dstip', 'dsport', 'proto', 'state', 'dur', 'sbytes', 'dbytes', 'sttl', 'dttl',
              'sloss', 'dloss', 'service', 'Sload', 'Dload', 'Spkts', 'Dpkts', 'swin', 'dwin', 'stcpb', 'dtcpb',
              'smeansz', 'dmeansz', 'trans_depth', 'res_bdy_len', 'Sjit', 'Djit', 'Stime', 'Ltime', 'Sintpkt',
              'Dintpkt', 'tcprtt', 'synack', 'ackdat', 'is_sm_ips_ports', 'ct_state_ttl', 'ct_flw_http_mthd',
              'is_ftp_login', 'ct_ftp_cmd', 'ct_srv_src', 'ct_srv_dst', 'ct_dst_ltm', 'ct_src_ltm',
              'ct_src_dport_ltm', 'ct_dst_sport_ltm', 'ct_dst_src_ltm', 'attack_cat', 'Label']


def open_inputs(spec):
    """yield (name, file-like) for 'path.zip::member-substring' or plain csv path"""
    if '::' in spec:
        zp, member = spec.split('::', 1)
        z = zipfile.ZipFile(zp)
        names = [n for n in z.namelist() if n.endswith(member)]
        if not names:
            raise FileNotFoundError(f'{member} not in {zp}')
        return names[0], z.open(names[0])
    return os.path.basename(spec), open(spec, 'rb')


def time_and_label(df, exporter):
    if exporter == 'netflow':
        t = pd.to_numeric(df['FLOW_START_MILLISECONDS'], errors='coerce') / 1000.0
        lab = df['Attack'].astype(str)
    elif exporter == 'cicflowmeter':
        tt = pd.to_datetime(df['Timestamp'], format='%d/%m/%Y %I:%M:%S %p', errors='coerce')
        t = (tt - pd.Timestamp('1970-01-01')) / pd.Timedelta('1s')     # naive clock; offset fixed later
        lab = df['Attack'].astype(str)
    elif exporter == 'zeek':
        t = pd.to_numeric(df['ts'], errors='coerce') if 'ts' in df else pd.Series(np.nan, index=df.index)
        lab = df['type'].astype(str)
    elif exporter == 'argus':
        t = pd.to_numeric(df['Stime'], errors='coerce')
        lab = df['attack_cat'].fillna('normal').astype(str).str.strip()
        lab = lab.where(lab != '', 'normal')
        lab = lab.where(df['Label'].astype(str).str.strip() != '0', 'normal')
    else:
        raise ValueError(exporter)
    return t.astype('float64'), lab.str.strip()


def family(raw):
    raw = 'nan' if raw is None or (isinstance(raw, float) and raw != raw) else str(raw)
    k = re.sub(r'[\s_\-]+', '', raw.lower())
    return FAMILY_MAP.get(k, FAMILY_MAP.get(raw.lower().strip(), 'Other:' + raw.strip()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--source', required=True)
    ap.add_argument('--exporter', required=True, choices=['netflow', 'cicflowmeter', 'zeek', 'argus'])
    ap.add_argument('--inputs', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--cap', type=int, default=30000)
    ap.add_argument('--chunk', type=int, default=500000)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(a.seed)
    site = f'{a.source}_{a.exporter}'
    t0 = time.time()
    keep = {}            # family -> DataFrame (with __key, __t, __raw)
    counts = {}
    feat_cols, descs = None, None
    n_rows = 0
    for spec in a.inputs:
        name, fh = open_inputs(spec)
        kw = dict(chunksize=a.chunk, low_memory=False)
        if a.exporter == 'argus':
            kw.update(header=None, names=ARGUS_COLS, encoding='latin-1')
        for df in pd.read_csv(fh, **kw):
            df.columns = [str(c).strip() for c in df.columns]
            t, lab = time_and_label(df, a.exporter)
            if feat_cols is None:
                descs = {c: describe(c, a.exporter) for c in df.columns}
                feat_cols = [c for c in df.columns
                             if descs[c].kind != 'identifier' and c not in ('Label', 'Attack', 'label', 'type',
                                                                            'attack_cat')]
            fam = lab.map(family)
            sub = df[feat_cols].copy()
            sub['__t'] = t.values
            sub['__raw'] = lab.values
            sub['__fam'] = fam.values
            sub['__key'] = rng.random(len(sub))
            n_rows += len(sub)
            for f, g in sub.groupby('__fam', sort=False):
                counts[f] = counts.get(f, 0) + len(g)
                cur = keep.get(f)
                merged = g if cur is None else pd.concat([cur, g], ignore_index=True)
                if len(merged) > a.cap:
                    merged = merged.nsmallest(a.cap, '__key')
                keep[f] = merged
            print(f'{site} {name}: {n_rows:,} rows  {time.time() - t0:.0f}s', flush=True)
        fh.close()

    data = pd.concat(list(keep.values()), ignore_index=True)
    before = len(data)
    data = data.drop_duplicates(subset=feat_cols + ['__fam'])
    after = len(data)

    num_cols, cat_cols = [], []
    for c in feat_cols:
        if descs[c].kind == 'categorical' or data[c].dtype == object:
            cat_cols.append(c)
        else:
            num_cols.append(c)
    Xn = np.full((len(data), len(num_cols)), np.nan, dtype=np.float32)
    for j, c in enumerate(num_cols):
        Xn[:, j] = pd.to_numeric(data[c], errors='coerce').astype('float64').clip(-3e38, 3e38).astype(np.float32)
    Xc = np.zeros((len(data), len(cat_cols)), dtype=np.int64)
    for j, c in enumerate(cat_cols):
        v = data[c].map(lambda x: 'nan' if x is None or (isinstance(x, float) and x != x) else str(x))
        v = v.str.strip().str.lower()
        if descs[c].quantity == 'protocol':
            v = v.map(lambda s: str(PROTO.get(s, s)))
        v = v.replace({'-': '<none>', 'nan': '<none>', '': '<none>'})
        Xc[:, j] = v.map(lambda s: int(hashlib.md5(str(s).encode()).hexdigest()[:12], 16)).values

    out = os.path.join(a.out, site + '.npz')
    np.savez_compressed(out, X_num=Xn, X_cat=Xc, t=np.asarray(data['__t'].to_numpy(dtype='float64', na_value=np.nan)),
                        y_family=np.array(data['__fam'].astype(str).tolist(), dtype=str),
                        y_raw=np.array(data['__raw'].astype(str).tolist(), dtype=str))
    meta = {'site': site, 'source': a.source, 'exporter': a.exporter, 'inputs': a.inputs,
            'num_cols': num_cols, 'cat_cols': cat_cols,
            'descriptors': {c: descs[c].to_dict() for c in num_cols + cat_cols},
            'dropped_identifiers': [c for c in descs if descs[c].kind == 'identifier'],
            'parser_coverage': coverage([descs[c] for c in num_cols + cat_cols]),
            'rows_total_in_release': n_rows, 'family_counts_in_release': counts,
            'family_counts_sampled_dedup': data['__fam'].value_counts().to_dict(),
            'cap_per_family': a.cap, 'duplicates_removed_in_sample': before - after,
            'time_nan_fraction': float(np.isnan(data['__t'].values.astype('float64')).mean()),
            'seconds': round(time.time() - t0, 1)}
    json.dump(meta, open(os.path.join(a.out, site + '.json'), 'w'), indent=1)
    print('SAVED', out, json.dumps({k: meta[k] for k in ('family_counts_sampled_dedup', 'parser_coverage',
                                                        'duplicates_removed_in_sample', 'seconds')}), flush=True)


if __name__ == '__main__':
    main()
