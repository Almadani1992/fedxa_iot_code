"""
Exporter-agnostic flow-feature descriptors for FedXA-IDS.

Every flow feature (a column name from any exporter) is mapped to a structured
descriptor:
    quantity  : what is measured   (bytes, pkts, duration, iat, pkt_len, hdr_len,
                                    win, flag_syn, ..., ttl, rate_bytes, ...)
    direction : fwd | bwd | both | none
                (fwd = initiator/source -> responder/destination)
    stat      : value | count | sum | mean | std | min | max | var | first | last
    unit      : s | ms | us | bytes | pkts | bytes_per_s | pkts_per_s | count |
                ratio | categorical | none
    kind      : numeric | categorical | identifier (identifiers are dropped)

Only the schema (column names) is used here, never data values.
Exporter conventions:
  * CICFlowMeter (CIC-*, CICIDS, CIC-ToN-IoT, CIC-BoT-IoT, CIC-UNSW-NB15): durations and IAT in microseconds.
  * nProbe NetFlow v9 (NF-*-v2/v3): FLOW_DURATION_MILLISECONDS, DURATION_IN/OUT and IAT in milliseconds.
    IN = client->server (fwd), OUT = server->client (bwd).
  * Zeek conn.log (ToN-IoT network): duration in seconds; orig = fwd, resp = bwd.
  * Argus (UNSW-NB15 original, BoT-IoT original): dur in seconds; s* = source (fwd), d* = destination (bwd);
    Sintpkt/Dintpkt/Sjit/Djit in milliseconds.
Any feature that cannot be parsed is returned with quantity='unknown' and is still
usable through its text embedding; parser coverage is reported, never hidden.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, asdict

QUANTITIES = [
    'bytes', 'pkts', 'duration', 'iat', 'pkt_len', 'hdr_len', 'payload_len', 'win', 'ttl',
    'flag_fin', 'flag_syn', 'flag_rst', 'flag_psh', 'flag_ack', 'flag_urg', 'flag_cwr', 'flag_ece', 'tcp_flags',
    'rate_bytes', 'rate_pkts', 'active', 'idle', 'bulk_bytes', 'bulk_pkts', 'bulk_rate', 'subflow_bytes',
    'subflow_pkts', 'retrans_bytes', 'retrans_pkts', 'loss_pkts', 'jitter', 'rtt', 'syn_ack_time', 'ack_dat_time',
    'down_up_ratio', 'protocol', 'service', 'app_proto', 'conn_state', 'icmp_type', 'dns_qtype', 'dns_rcode',
    'dns_qclass', 'dns_ttl', 'dns_flag', 'ssl_flag', 'http_field', 'tcp_seq', 'trans_depth', 'missed_bytes',
    'ip_bytes', 'pkt_size_bin', 'conn_count', 'port_class', 'unknown']
DIRECTIONS = ['fwd', 'bwd', 'both', 'none']
STATS = ['value', 'count', 'sum', 'mean', 'std', 'min', 'max', 'var', 'first', 'last']
UNITS = ['s', 'ms', 'us', 'bytes', 'pkts', 'bytes_per_s', 'pkts_per_s', 'count', 'ratio', 'categorical', 'none']
TO_SECONDS = {'s': 1.0, 'ms': 1e-3, 'us': 1e-6}

# Columns that identify hosts/flows/time or labels: never model inputs.
IDENTIFIERS = re.compile(
    r'^(flow[ _]?id|src[ _]?ip|dst[ _]?ip|source[ _]?ip|destination[ _]?ip|ipv4_src_addr|ipv4_dst_addr|'
    r'saddr|daddr|srcip|dstip|src_ip_addr|dst_ip_addr|timestamp|ts|stime|ltime|time|date|'
    r'flow_start_milliseconds|flow_end_milliseconds|label|attack|attack_cat|category|subcategory|'
    r'type|class|pkseqid|seq|stime|ltime|src[ _]?port|dst[ _]?port|source[ _]?port|destination[ _]?port|'
    r'l4_src_port|l4_dst_port|sport|dport|dsport|smac|dmac|soui|doui|sco|dco|uid|id|dataset|.*_idx)$', re.I)


@dataclass(frozen=True)
class Descriptor:
    name: str
    quantity: str
    direction: str
    stat: str
    unit: str
    kind: str          # numeric | categorical | identifier
    source: str        # which rule produced it (explicit:<exporter> | generic | unknown)

    def to_dict(self):
        return asdict(self)


def D(q, d='both', s='value', u='none', k='numeric'):
    return (q, d, s, u, k)


# ----------------------------------------------------------------- explicit tables
# nProbe / NetFlow v9 (NF-v2 / NF-v3)
NETFLOW = {
    'PROTOCOL': D('protocol', 'none', 'value', 'categorical', 'categorical'),
    'L7_PROTO': D('app_proto', 'none', 'value', 'categorical', 'categorical'),
    'IN_BYTES': D('bytes', 'fwd', 'sum', 'bytes'), 'OUT_BYTES': D('bytes', 'bwd', 'sum', 'bytes'),
    'IN_PKTS': D('pkts', 'fwd', 'count', 'pkts'), 'OUT_PKTS': D('pkts', 'bwd', 'count', 'pkts'),
    'TCP_FLAGS': D('tcp_flags', 'both', 'value', 'categorical', 'categorical'),
    'CLIENT_TCP_FLAGS': D('tcp_flags', 'fwd', 'value', 'categorical', 'categorical'),
    'SERVER_TCP_FLAGS': D('tcp_flags', 'bwd', 'value', 'categorical', 'categorical'),
    'FLOW_DURATION_MILLISECONDS': D('duration', 'both', 'value', 'ms'),
    'DURATION_IN': D('duration', 'fwd', 'value', 'ms'), 'DURATION_OUT': D('duration', 'bwd', 'value', 'ms'),
    'MIN_TTL': D('ttl', 'both', 'min', 'count'), 'MAX_TTL': D('ttl', 'both', 'max', 'count'),
    'LONGEST_FLOW_PKT': D('pkt_len', 'both', 'max', 'bytes'), 'SHORTEST_FLOW_PKT': D('pkt_len', 'both', 'min', 'bytes'),
    'MIN_IP_PKT_LEN': D('pkt_len', 'both', 'min', 'bytes'), 'MAX_IP_PKT_LEN': D('pkt_len', 'both', 'max', 'bytes'),
    'SRC_TO_DST_SECOND_BYTES': D('rate_bytes', 'fwd', 'value', 'bytes_per_s'),
    'DST_TO_SRC_SECOND_BYTES': D('rate_bytes', 'bwd', 'value', 'bytes_per_s'),
    'RETRANSMITTED_IN_BYTES': D('retrans_bytes', 'fwd', 'sum', 'bytes'),
    'RETRANSMITTED_IN_PKTS': D('retrans_pkts', 'fwd', 'count', 'pkts'),
    'RETRANSMITTED_OUT_BYTES': D('retrans_bytes', 'bwd', 'sum', 'bytes'),
    'RETRANSMITTED_OUT_PKTS': D('retrans_pkts', 'bwd', 'count', 'pkts'),
    'SRC_TO_DST_AVG_THROUGHPUT': D('rate_bytes', 'fwd', 'mean', 'bytes_per_s'),  # nProbe: bits/s; converted below
    'DST_TO_SRC_AVG_THROUGHPUT': D('rate_bytes', 'bwd', 'mean', 'bytes_per_s'),
    'NUM_PKTS_UP_TO_128_BYTES': D('pkt_size_bin', 'both', 'count', 'pkts'),
    'NUM_PKTS_128_TO_256_BYTES': D('pkt_size_bin', 'both', 'count', 'pkts'),
    'NUM_PKTS_256_TO_512_BYTES': D('pkt_size_bin', 'both', 'count', 'pkts'),
    'NUM_PKTS_512_TO_1024_BYTES': D('pkt_size_bin', 'both', 'count', 'pkts'),
    'NUM_PKTS_1024_TO_1514_BYTES': D('pkt_size_bin', 'both', 'count', 'pkts'),
    'TCP_WIN_MAX_IN': D('win', 'fwd', 'max', 'bytes'), 'TCP_WIN_MAX_OUT': D('win', 'bwd', 'max', 'bytes'),
    'ICMP_TYPE': D('icmp_type', 'none', 'value', 'categorical', 'categorical'),
    'ICMP_IPV4_TYPE': D('icmp_type', 'none', 'value', 'categorical', 'categorical'),
    'DNS_QUERY_ID': None,  # random identifier: dropped
    'DNS_QUERY_TYPE': D('dns_qtype', 'none', 'value', 'categorical', 'categorical'),
    'DNS_TTL_ANSWER': D('dns_ttl', 'none', 'value', 's'),
    'FTP_COMMAND_RET_CODE': D('app_proto', 'none', 'value', 'categorical', 'categorical'),
    'SRC_TO_DST_IAT_MIN': D('iat', 'fwd', 'min', 'ms'), 'SRC_TO_DST_IAT_MAX': D('iat', 'fwd', 'max', 'ms'),
    'SRC_TO_DST_IAT_AVG': D('iat', 'fwd', 'mean', 'ms'), 'SRC_TO_DST_IAT_STDDEV': D('iat', 'fwd', 'std', 'ms'),
    'DST_TO_SRC_IAT_MIN': D('iat', 'bwd', 'min', 'ms'), 'DST_TO_SRC_IAT_MAX': D('iat', 'bwd', 'max', 'ms'),
    'DST_TO_SRC_IAT_AVG': D('iat', 'bwd', 'mean', 'ms'), 'DST_TO_SRC_IAT_STDDEV': D('iat', 'bwd', 'std', 'ms'),
}

# Zeek conn.log + ToN-IoT extras (dns_*, ssl_*, http_* fields are protocol-specific)
ZEEK = {
    'proto': D('protocol', 'none', 'value', 'categorical', 'categorical'),
    'service': D('service', 'none', 'value', 'categorical', 'categorical'),
    'duration': D('duration', 'both', 'value', 's'),
    'src_bytes': D('payload_len', 'fwd', 'sum', 'bytes'), 'dst_bytes': D('payload_len', 'bwd', 'sum', 'bytes'),
    'orig_bytes': D('payload_len', 'fwd', 'sum', 'bytes'), 'resp_bytes': D('payload_len', 'bwd', 'sum', 'bytes'),
    'conn_state': D('conn_state', 'none', 'value', 'categorical', 'categorical'),
    'missed_bytes': D('missed_bytes', 'both', 'sum', 'bytes'),
    'src_pkts': D('pkts', 'fwd', 'count', 'pkts'), 'dst_pkts': D('pkts', 'bwd', 'count', 'pkts'),
    'orig_pkts': D('pkts', 'fwd', 'count', 'pkts'), 'resp_pkts': D('pkts', 'bwd', 'count', 'pkts'),
    'src_ip_bytes': D('ip_bytes', 'fwd', 'sum', 'bytes'), 'dst_ip_bytes': D('ip_bytes', 'bwd', 'sum', 'bytes'),
    'orig_ip_bytes': D('ip_bytes', 'fwd', 'sum', 'bytes'), 'resp_ip_bytes': D('ip_bytes', 'bwd', 'sum', 'bytes'),
    'dns_qclass': D('dns_qclass', 'none', 'value', 'categorical', 'categorical'),
    'dns_qtype': D('dns_qtype', 'none', 'value', 'categorical', 'categorical'),
    'dns_rcode': D('dns_rcode', 'none', 'value', 'categorical', 'categorical'),
    'dns_AA': D('dns_flag', 'none', 'value', 'categorical', 'categorical'),
    'dns_RD': D('dns_flag', 'none', 'value', 'categorical', 'categorical'),
    'dns_RA': D('dns_flag', 'none', 'value', 'categorical', 'categorical'),
    'dns_rejected': D('dns_flag', 'none', 'value', 'categorical', 'categorical'),
    'dns_query': None,                       # free text (domain): dropped from numeric model
    'ssl_version': D('ssl_flag', 'none', 'value', 'categorical', 'categorical'),
    'ssl_cipher': D('ssl_flag', 'none', 'value', 'categorical', 'categorical'),
    'ssl_resumed': D('ssl_flag', 'none', 'value', 'categorical', 'categorical'),
    'ssl_established': D('ssl_flag', 'none', 'value', 'categorical', 'categorical'),
    'ssl_subject': None, 'ssl_issuer': None,
    'http_trans_depth': D('trans_depth', 'none', 'value', 'count'),
    'http_method': D('http_field', 'none', 'value', 'categorical', 'categorical'),
    'http_uri': None, 'http_referrer': None, 'http_user_agent': None, 'http_orig_mime_types': None,
    'http_resp_mime_types': None,
    'http_version': D('http_field', 'none', 'value', 'categorical', 'categorical'),
    'http_request_body_len': D('payload_len', 'fwd', 'sum', 'bytes'),
    'http_response_body_len': D('payload_len', 'bwd', 'sum', 'bytes'),
    'http_status_code': D('http_field', 'none', 'value', 'categorical', 'categorical'),
    'weird_name': D('conn_state', 'none', 'value', 'categorical', 'categorical'),
    'weird_addl': D('conn_state', 'none', 'value', 'categorical', 'categorical'),
    'weird_notice': D('conn_state', 'none', 'value', 'categorical', 'categorical'),
}

# Argus (UNSW-NB15 original 49 features; BoT-IoT original)
ARGUS = {
    'proto': D('protocol', 'none', 'value', 'categorical', 'categorical'),
    'state': D('conn_state', 'none', 'value', 'categorical', 'categorical'),
    'service': D('service', 'none', 'value', 'categorical', 'categorical'),
    'dur': D('duration', 'both', 'value', 's'),
    'sbytes': D('bytes', 'fwd', 'sum', 'bytes'), 'dbytes': D('bytes', 'bwd', 'sum', 'bytes'),
    'bytes': D('bytes', 'both', 'sum', 'bytes'), 'pkts': D('pkts', 'both', 'count', 'pkts'),
    'spkts': D('pkts', 'fwd', 'count', 'pkts'), 'dpkts': D('pkts', 'bwd', 'count', 'pkts'),
    'sttl': D('ttl', 'fwd', 'value', 'count'), 'dttl': D('ttl', 'bwd', 'value', 'count'),
    'sloss': D('loss_pkts', 'fwd', 'count', 'pkts'), 'dloss': D('loss_pkts', 'bwd', 'count', 'pkts'),
    'sload': D('rate_bytes', 'fwd', 'value', 'bytes_per_s'),   # Argus load is bits/s; converted below
    'dload': D('rate_bytes', 'bwd', 'value', 'bytes_per_s'),
    'swin': D('win', 'fwd', 'value', 'bytes'), 'dwin': D('win', 'bwd', 'value', 'bytes'),
    'stcpb': D('tcp_seq', 'fwd', 'first', 'none'), 'dtcpb': D('tcp_seq', 'bwd', 'first', 'none'),
    'smeansz': D('pkt_len', 'fwd', 'mean', 'bytes'), 'dmeansz': D('pkt_len', 'bwd', 'mean', 'bytes'),
    'smean': D('pkt_len', 'fwd', 'mean', 'bytes'), 'dmean': D('pkt_len', 'bwd', 'mean', 'bytes'),
    'trans_depth': D('trans_depth', 'none', 'value', 'count'),
    'res_bdy_len': D('payload_len', 'bwd', 'sum', 'bytes'), 'response_body_len': D('payload_len', 'bwd', 'sum', 'bytes'),
    'sjit': D('jitter', 'fwd', 'value', 'ms'), 'djit': D('jitter', 'bwd', 'value', 'ms'),
    'sintpkt': D('iat', 'fwd', 'mean', 'ms'), 'dintpkt': D('iat', 'bwd', 'mean', 'ms'),
    'sinpkt': D('iat', 'fwd', 'mean', 'ms'), 'dinpkt': D('iat', 'bwd', 'mean', 'ms'),
    'tcprtt': D('rtt', 'both', 'value', 's'), 'synack': D('syn_ack_time', 'both', 'value', 's'),
    'ackdat': D('ack_dat_time', 'both', 'value', 's'),
    'is_sm_ips_ports': D('port_class', 'none', 'value', 'categorical', 'categorical'),
    'ct_state_ttl': D('conn_count', 'none', 'count', 'count'),
    'ct_flw_http_mthd': D('conn_count', 'none', 'count', 'count'),
    'is_ftp_login': D('app_proto', 'none', 'value', 'categorical', 'categorical'),
    'ct_ftp_cmd': D('conn_count', 'none', 'count', 'count'),
    'ct_srv_src': D('conn_count', 'none', 'count', 'count'), 'ct_srv_dst': D('conn_count', 'none', 'count', 'count'),
    'ct_dst_ltm': D('conn_count', 'none', 'count', 'count'), 'ct_src_ltm': D('conn_count', 'none', 'count', 'count'),
    'ct_src_dport_ltm': D('conn_count', 'none', 'count', 'count'),
    'ct_dst_sport_ltm': D('conn_count', 'none', 'count', 'count'),
    'ct_dst_src_ltm': D('conn_count', 'none', 'count', 'count'),
    'rate': D('rate_pkts', 'both', 'value', 'pkts_per_s'),
    'srate': D('rate_pkts', 'fwd', 'value', 'pkts_per_s'), 'drate': D('rate_pkts', 'bwd', 'value', 'pkts_per_s'),
    'mean': D('duration', 'both', 'mean', 's'), 'stddev': D('duration', 'both', 'std', 's'),
    'sum': D('duration', 'both', 'sum', 's'), 'min': D('duration', 'both', 'min', 's'), 'max': D('duration', 'both', 'max', 's'),
    'flgs': D('tcp_flags', 'both', 'value', 'categorical', 'categorical'),
    'flgs_number': D('tcp_flags', 'both', 'value', 'categorical', 'categorical'),
    'proto_number': D('protocol', 'none', 'value', 'categorical', 'categorical'),
    'state_number': D('conn_state', 'none', 'value', 'categorical', 'categorical'),
}

# ----------------------------------------------------------------- generic tokeniser (CICFlowMeter & others)
TOKEN_SYNONYMS = [
    # direction
    (r'^(fwd|forward|src2dst|srctodst|orig|in)$', ('dir', 'fwd')),
    (r'^(bwd|backward|dst2src|dsttosrc|resp|out)$', ('dir', 'bwd')),
    # stats
    (r'^(mean|avg|average)$', ('stat', 'mean')), (r'^(std|stddev|stdev)$', ('stat', 'std')),
    (r'^(min|minimum)$', ('stat', 'min')), (r'^(max|maximum)$', ('stat', 'max')),
    (r'^(var|variance)$', ('stat', 'var')), (r'^(tot|total|sum)$', ('stat', 'sum')),
    (r'^(totlen)$', ('stat', 'sum_len')),
    (r'^(cnt|count|number|num)$', ('stat', 'count')),
    # quantities
    (r'^(iat)$', ('q', 'iat')), (r'^(duration|dur)$', ('q', 'duration')),
    (r'^(byts|bytes|byte|octets)$', ('q', 'bytes')), (r'^(pkts|packets|pkt|packet)$', ('q', 'pkts')),
    (r'^(len|length|size|sz)$', ('q', 'len')), (r'^(seg)$', ('q', 'seg')),
    (r'^(header|hdr)$', ('q', 'hdr')), (r'^(win|window)$', ('q', 'win')),
    (r'^(init)$', ('q', 'init')), (r'^(active)$', ('q', 'active')), (r'^(idle)$', ('q', 'idle')),
    (r'^(bulk|blk|b)$', ('q', 'bulk')), (r'^(subflow|subflw)$', ('q', 'subflow')),
    (r'^(rate)$', ('q', 'rate')), (r'^(s)$', ('per', 's')), (r'^(ratio)$', ('q', 'ratio')),
    (r'^(down|up)$', ('q', 'downup')), (r'^(flag|flags|flg)$', ('q', 'flag')),
    (r'^(fin|syn|rst|psh|ack|urg|cwr|ece|cwe)$', ('flag', None)),
    (r'^(ttl)$', ('q', 'ttl')), (r'^(protocol|proto)$', ('q', 'protocol')),
    (r'^(act)$', ('q', 'act')), (r'^(data)$', ('q', 'data')),
]


def _tokens(name: str):
    s = re.sub(r'([a-z])([A-Z])', r'\1 \2', name)
    s = re.sub(r'[/_\-\.\s]+', ' ', s).strip().lower()
    return s.split()


def _generic(name: str, time_unit: str = 'us'):
    toks = _tokens(name)
    d, st, flag, per = 'both', 'value', None, None
    qs = []
    for t in toks:
        for pat, (slot, val) in TOKEN_SYNONYMS:
            if re.match(pat, t):
                if slot == 'dir': d = val
                elif slot == 'stat':
                    if val == 'sum_len': st = 'sum'; qs.append('len')
                    else: st = val
                elif slot == 'flag': flag = 'cwr' if t == 'cwe' else t
                elif slot == 'per': per = val
                else: qs.append(val)
                break
    q, unit, kind = 'unknown', 'none', 'numeric'
    if flag and 'flag' in qs or (flag and len(toks) <= 3):
        q, st, unit = f'flag_{flag}', 'count', 'count'
    elif 'protocol' in qs:
        return D('protocol', 'none', 'value', 'categorical', 'categorical')
    elif 'iat' in qs:
        q, unit = 'iat', time_unit
    elif 'duration' in qs:
        q, unit = 'duration', time_unit
    elif 'active' in qs:
        q, unit = 'active', time_unit
    elif 'idle' in qs:
        q, unit = 'idle', time_unit
    elif 'bulk' in qs:
        q = 'bulk_rate' if 'rate' in qs else ('bulk_pkts' if 'pkts' in qs else 'bulk_bytes')
        unit = 'bytes_per_s' if q == 'bulk_rate' else ('pkts' if q == 'bulk_pkts' else 'bytes')
    elif 'subflow' in qs:
        q = 'subflow_pkts' if 'pkts' in qs else 'subflow_bytes'
        unit = 'pkts' if q == 'subflow_pkts' else 'bytes'
    elif 'downup' in qs or 'ratio' in qs:
        q, unit, d = 'down_up_ratio', 'ratio', 'both'
    elif 'win' in qs:
        q, unit = 'win', 'bytes'
    elif 'hdr' in qs:
        q, unit = 'hdr_len', 'bytes'
    elif 'act' in qs and 'data' in qs:
        q, st, unit = 'pkts', 'count', 'pkts'     # Fwd Act Data Pkts
    elif 'seg' in qs:
        q, unit = 'pkt_len', 'bytes'             # Seg Size Min/Avg
    elif 'len' in qs and st == 'sum' and 'hdr' not in qs:
        q, unit = 'bytes', 'bytes'               # TotLen Fwd Pkts = total bytes
    elif 'len' in qs or ('pkts' in qs and 'bytes' not in qs and per is None and st in ('mean', 'std', 'min', 'max', 'var')):
        q, unit = 'pkt_len', 'bytes'
    elif per == 's' and 'bytes' in qs:
        q, unit = 'rate_bytes', 'bytes_per_s'
    elif per == 's' and 'pkts' in qs:
        q, unit = 'rate_pkts', 'pkts_per_s'
    elif 'bytes' in qs:
        q, unit = 'bytes', 'bytes'
        st = 'sum' if st == 'value' else st
    elif 'pkts' in qs:
        q, unit = 'pkts', 'pkts'
        st = 'count' if st in ('value', 'sum') else st
    elif 'ttl' in qs:
        q, unit = 'ttl', 'count'
    if q == 'unknown':
        return None
    return D(q, d, st, unit, kind)


EXPLICIT = {'netflow': NETFLOW, 'zeek': ZEEK, 'argus': ARGUS}


def describe(name: str, exporter: str) -> Descriptor:
    """exporter in {'cicflowmeter','netflow','zeek','argus','other'}"""
    raw = name.strip()
    if IDENTIFIERS.match(raw) or IDENTIFIERS.match(raw.replace(' ', '_')):
        return Descriptor(raw, 'id', 'none', 'value', 'none', 'identifier', 'identifier')
    table = EXPLICIT.get(exporter)
    if table is not None:
        key = raw if exporter == 'netflow' else raw.lower().replace(' ', '')
        tab = table if exporter == 'netflow' else {k.lower(): v for k, v in table.items()}
        if key in tab:
            v = tab[key]
            if v is None:
                return Descriptor(raw, 'id', 'none', 'value', 'none', 'identifier', f'explicit:{exporter}:dropped')
            return Descriptor(raw, *v, source=f'explicit:{exporter}')
    tu = {'cicflowmeter': 'us', 'netflow': 'ms', 'zeek': 's', 'argus': 's'}.get(exporter, 'us')
    g = _generic(raw, tu)
    if g is not None:
        return Descriptor(raw, *g, source='generic')
    return Descriptor(raw, 'unknown', 'both', 'value', 'none', 'numeric', 'unknown')


def describe_schema(columns, exporter):
    return [describe(c, exporter) for c in columns]


def coverage(descs):
    used = [d for d in descs if d.kind != 'identifier']
    known = [d for d in used if d.quantity != 'unknown']
    return len(known), len(used)


# canonical value conversion -------------------------------------------------------
def to_canonical(x, desc: Descriptor):
    """Convert raw values (numpy array) to canonical units: seconds, bytes, bytes/s."""
    import numpy as np
    x = np.asarray(x, dtype=np.float64)
    if desc.unit in TO_SECONDS:
        x = x * TO_SECONDS[desc.unit]
    # Argus load and nProbe throughput are reported in bits/s
    if desc.quantity == 'rate_bytes' and desc.source in ('explicit:argus',) or \
       desc.name.upper().endswith('AVG_THROUGHPUT'):
        x = x / 8.0
    return x
