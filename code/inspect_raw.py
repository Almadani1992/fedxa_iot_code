"""Inspect every downloaded raw dataset: columns, first rows, label columns, time columns.
Reads straight from zip files (no extraction). Writes logs/inspect_raw.json + .txt
Usage: python inspect_raw.py <downloads_dir> <out_dir>
"""
import sys, os, json, zipfile, io, glob, traceback
import pandas as pd

src = sys.argv[1]
out = sys.argv[2]
os.makedirs(out, exist_ok=True)
report = {}

LABEL_HINTS = ['label', 'attack', 'attack_cat', 'type', 'category', 'subcategory', 'class']
TIME_HINTS = ['ts', 'timestamp', 'stime', 'ltime', 'flow_start_milliseconds', 'flow_end_milliseconds', 'time']


def look(name, fobj, nrows_head=5, nrows_sample=200000):
    head = pd.read_csv(fobj, nrows=nrows_sample, low_memory=False, header=None if name.startswith('UNSW-NB15_') and 'features' not in name else 'infer')
    info = {'n_cols': int(head.shape[1]), 'columns': [str(c) for c in head.columns],
            'dtypes': {str(c): str(t) for c, t in head.dtypes.items()},
            'head': head.head(nrows_head).astype(str).values.tolist()}
    labs = {}
    for c in head.columns:
        if str(c).strip().lower() in LABEL_HINTS or (isinstance(c, int) and c >= head.shape[1] - 2):
            vc = head[c].astype(str).value_counts().head(30)
            labs[str(c)] = {k: int(v) for k, v in vc.items()}
    info['label_counts_first_200k'] = labs
    tms = {}
    for c in head.columns:
        if str(c).strip().lower() in TIME_HINTS:
            s = head[c]
            tms[str(c)] = [str(s.iloc[0]), str(s.iloc[len(s) // 2]), str(s.iloc[-1])]
    info['time_cols'] = tms
    return info


for p in sorted(glob.glob(os.path.join(src, '*'))):
    base = os.path.basename(p)
    if base.endswith('.crdownload'):
        continue
    try:
        if base.lower().endswith('.zip'):
            with zipfile.ZipFile(p) as z:
                for e in z.infolist():
                    if e.filename.lower().endswith('.csv'):
                        with z.open(e) as f:
                            key = base + '::' + e.filename
                            if e.file_size < 20000:   # small csv = feature description
                                report[key] = {'size': e.file_size,
                                               'text': f.read().decode('utf-8', 'replace')[:5000]}
                            else:
                                r = look(os.path.basename(e.filename), f)
                                r['size'] = e.file_size
                                report[key] = r
        elif base.lower().endswith('.csv'):
            if os.path.getsize(p) < 20000:
                report[base] = {'size': os.path.getsize(p), 'text': open(p, encoding='utf-8', errors='replace').read()[:5000]}
            else:
                with open(p, 'rb') as f:
                    r = look(base, f)
                r['size'] = os.path.getsize(p)
                report[base] = r
    except Exception as ex:
        report[base] = {'error': repr(ex), 'tb': traceback.format_exc()[-1500:]}
    print('done', base, flush=True)

json.dump(report, open(os.path.join(out, 'inspect_raw.json'), 'w'), indent=1)
with open(os.path.join(out, 'inspect_raw.txt'), 'w', encoding='utf-8') as f:
    for k, v in report.items():
        f.write(f'===== {k}\n')
        if 'columns' in v:
            f.write(f"size={v['size']} ncols={v['n_cols']}\ncols={v['columns']}\nlabels={v['label_counts_first_200k']}\ntime={v['time_cols']}\nrow0={v['head'][0] if v['head'] else None}\n")
        else:
            f.write(json.dumps(v)[:3000] + '\n')
print('ALL DONE')
