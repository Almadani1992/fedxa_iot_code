"""
Estimate the clock offset of each site relative to a reference exporter of the same traffic
source, so that time-block splits put the SAME traffic into the same split for every exporter.

NetFlow v3 (FLOW_START_MILLISECONDS) and Zeek (ts) are epoch UTC. CICFlowMeter 'Timestamp' is a
naive local clock string, so its offset is unknown (often a whole number of hours).
Method: for every attack family present in both sites, build an activity indicator over 10-min
bins; pick the whole-hour shift in [-24h, +24h] that maximises the summed Jaccard overlap.
Writes data/sites/clock_offsets.json  {site: offset_seconds_to_add}
"""
import os, sys, json, glob
import numpy as np

SITES = sys.argv[1] if len(sys.argv) > 1 else 'data/sites'
BIN = 600
REF_ORDER = ['netflow', 'zeek', 'argus', 'cicflowmeter']


def load(p):
    z = np.load(p, allow_pickle=True)
    return z['t'].astype(float), z['y_family'].astype(str)


def activity(t, y, fam, shift=0.0):
    tt = t[(y == fam) & np.isfinite(t)] + shift
    return set(np.floor(tt / BIN).astype(np.int64).tolist())


def main():
    metas = {}
    for js in glob.glob(os.path.join(SITES, '*.json')):
        if os.path.basename(js).startswith('clock_offsets'):
            continue
        m = json.load(open(js))
        metas[m['site']] = m
    out = {}
    report = {}
    by_src = {}
    for s, m in metas.items():
        by_src.setdefault(m['source'], []).append(s)
    for src, names in by_src.items():
        names.sort(key=lambda n: REF_ORDER.index(metas[n]['exporter']))
        ref = names[0]
        tr, yr = load(os.path.join(SITES, ref + '.npz'))
        out[ref] = 0.0
        report[ref] = {'reference': True}
        for n in names[1:]:
            t, y = load(os.path.join(SITES, n + '.npz'))
            fams = sorted((set(yr) & set(y)) - {'Benign'})
            if metas[n]['exporter'] in ('netflow', 'zeek', 'argus') and metas[ref]['exporter'] in ('netflow', 'zeek', 'argus'):
                cand = [0.0]
            else:
                cand = sorted([h * 3600.0 for h in range(-24, 25)], key=abs)   # ties -> smallest shift
            best, best_s, scores = 0.0, 0.0, {}
            for sh in cand:
                sc = 0.0
                for f in fams:
                    a, b = activity(tr, yr, f), activity(t, y, f, sh)
                    if a and b:
                        sc += len(a & b) / len(a | b)
                scores[sh / 3600] = round(sc, 3)
                if sc > best_s:
                    best, best_s = sh, sc
            out[n] = best
            top = sorted(scores.items(), key=lambda kv: -kv[1])[:3]
            report[n] = {'reference': ref, 'offset_hours': best / 3600, 'score': round(best_s, 3),
                         'families_used': fams, 'top3': top}
    json.dump(out, open(os.path.join(SITES, 'clock_offsets.json'), 'w'), indent=1)
    json.dump(report, open(os.path.join(SITES, 'clock_offsets_report.json'), 'w'), indent=1)
    print(json.dumps(report, indent=1))


if __name__ == '__main__':
    main()
