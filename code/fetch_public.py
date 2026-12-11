"""Download the remaining public files without Chrome.
- arXiv PDFs (open access)
- UNSW OneDrive "anyone with the link" shares (ToN-IoT Zeek files, UNSW-NB15 Argus files)
Uses the Windows system proxy automatically (urllib reads it from the registry).
Resumable: skips files that are already complete; writes *.part then renames.
"""
import os, sys, time, json, ssl, urllib.request, urllib.parse, http.cookiejar, traceback

LOG = 'logs/fetch_public.txt'
REF = 'references'
RAW = 'data/raw'
UA = ('Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) '
      'Chrome/131.0 Safari/537.36')


def log(*a):
    s = time.strftime('%H:%M:%S ') + ' '.join(str(x) for x in a)
    print(s, flush=True)
    with open(LOG, 'a', encoding='utf-8') as f:
        f.write(s + '\n')


cj = http.cookiejar.CookieJar()
opener = urllib.request.build_opener(urllib.request.ProxyHandler(urllib.request.getproxies()),
                                     urllib.request.HTTPCookieProcessor(cj))
opener.addheaders = [('User-Agent', UA), ('Accept', '*/*')]


def fetch(url, dest, min_bytes=10000, tries=3):
    if os.path.exists(dest) and os.path.getsize(dest) >= min_bytes:
        log('skip (exists)', os.path.basename(dest))
        return True
    for k in range(tries):
        try:
            part = dest + '.part'
            with opener.open(url, timeout=120) as r, open(part, 'wb') as f:
                ctype = r.headers.get('Content-Type', '')
                n = 0
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    f.write(b)
                    n += len(b)
            if n < min_bytes:
                log('too small', n, ctype, os.path.basename(dest))
                os.remove(part)
                continue
            os.replace(part, dest)
            log('OK', os.path.basename(dest), f'{n/1e6:.1f} MB', ctype)
            return True
        except Exception as e:
            log('ERR try', k + 1, os.path.basename(dest), repr(e)[:200])
            time.sleep(5 * (k + 1))
    return False


ARXIV = {"TransTab": "2205.09328", "XTab": "2305.06090", "CARTE": "2402.16785",
         "Sheem_BeyondCorrectness": "2609.34098", "BRIDGE_TCHNet": "2604.11324",
         "GuerraManzanares_FeatureTransfer": "2602.23874", "Pinto_FlowExporterImpact": "2412.14021",
         "Vitorino_CompatibleFlows": "2511.08345", "FedLLMAlign": "2510.00065",
         "TriLLM_ZeroShotFedIDS": "2602.00219", "UnsupFL_HeteroIoT": "2602.24209", "netFound": "2310.17025",
         "Sarhan_StandardFeatureSet": "2101.11315", "NFv3_TemporalAnalysis": "2503.04404",
         "Gorishniy_NumEmbeddings": "2203.05556", "FTTransformer": "2106.11959", "Abadi_DPSGD": "1607.00133",
         "Opacus": "2109.12298", "Mironov_RDP": "1702.07476", "FedProx": "1812.06127", "FedRep": "2102.07078",
         "FedAvg": "1602.05629", "SetTransformer": "1810.00825", "SentenceBERT": "1908.10084",
         "ToNIoT_Windows": "2010.08522", "ToNIoT_Linux": "2010.08521", "BoTIoT": "1811.00701",
         "MSPAFL_ModelSplitDP": "2509.25906"}

SHARE_TON = 'https://unsw-my.sharepoint.com/:f:/g/personal/z5025758_ad_unsw_edu_au/EvBTaetotpdGnW7rJQ8fCvYBh8063CNeY9W33MpRsarJaQ?e=yZlnxW'
SHARE_UNSW = 'https://unsw-my.sharepoint.com/:f:/g/personal/z5025758_ad_unsw_edu_au/EnuQZZn3XuNBjgfcUu4DIVMBLCHyoLHqOswirpOQifr1ag?e=gKWkLS'
BASE = 'https://unsw-my.sharepoint.com'
PERS = '/personal/z5025758_ad_unsw_edu_au/Documents'


def sp_files():
    ton = [f'{PERS}/TON_IoT datasets/Processed_datasets/Processed_Network_dataset/Network_dataset_{i}.csv'
           for i in range(1, 24)]
    unsw = [f'{PERS}/UNSW-NB15 dataset/CSV Files/UNSW-NB15_{i}.csv' for i in range(1, 5)]
    return [(SHARE_TON, p, os.path.join(RAW, 'toniot_zeek', os.path.basename(p))) for p in ton] + \
           [(SHARE_UNSW, p, os.path.join(RAW, 'unsw_argus', os.path.basename(p))) for p in unsw]


def main():
    os.makedirs(REF, exist_ok=True)
    log('==== start; proxies =', urllib.request.getproxies())
    what = sys.argv[1] if len(sys.argv) > 1 else 'all'
    if what in ('all', 'sharepoint'):
        visited = set()
        for share, path, dest in sp_files():
            if share not in visited:
                try:
                    with opener.open(share, timeout=60) as r:
                        r.read(2000)
                    log('share opened; cookies:', [c.name for c in cj])
                except Exception as e:
                    log('share open ERR', repr(e)[:200])
                visited.add(share)
            url = BASE + '/personal/z5025758_ad_unsw_edu_au/_layouts/15/download.aspx?SourceUrl=' + \
                urllib.parse.quote(path)
            fetch(url, dest, min_bytes=1_000_000)
    if what in ('all', 'arxiv'):
        for k, v in ARXIV.items():
            fetch(f'https://arxiv.org/pdf/{v}', os.path.join(REF, f'{k}_{v}.pdf'), min_bytes=50_000)
        fetch('https://www.mdpi.com/2227-7390/14/19/3549/pdf',
              os.path.join(REF, 'Rassam_ExporterProvenance_MDPI2026.pdf'), min_bytes=50_000)
    log('==== FETCH_DONE')


if __name__ == '__main__':
    try:
        main()
    except Exception:
        log(traceback.format_exc())
