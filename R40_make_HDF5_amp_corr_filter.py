import os
import numpy as np
import pandas as pd
import h5py
from obspy import read, Stream
from scipy.signal import resample, welch
from tqdm import tqdm
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
warnings.filterwarnings('ignore')

# ===================== Configuration =====================
TARGET_STATIONS = ["2S.P12"]
TARGET_STATIONS = []
TARGET_NETWORKS = ["1S"]

ENABLE_PLOT = False
CORR_THRESHOLD = 2.55
AMP_THRESHOLD = 300

CHANNELS = ["HHZ", "HH1", "HH2"]
NOISE_DURATION = 2.0
SIGNAL_START_SEC = 5.0
PLOT_DPI = 150


current_dir = os.path.dirname(os.path.abspath(__file__))

root_dir = os.path.join(current_dir, "Rawdata_RESP_Filter_4_30")
INPUT_ROOT   = os.path.join(current_dir, "R1_STALTA_pick_4_30_3ch")
OUTPUT_ROOT   = os.path.join(current_dir, "HDF5_file1126")
STATION_INFO_CSV   = os.path.join(current_dir, "SDEs_Station_info.csv")
REFERENCE_SIGNAL_TXT   = os.path.join(current_dir, "2S_P07_20220723_20220723T013958-620_signal.txt")

DIRS = {
    "hdf5":    os.path.join(OUTPUT_ROOT, "hdf5_data"),
    "feat":    os.path.join(OUTPUT_ROOT, "feature_data"),
    "plot":    os.path.join(OUTPUT_ROOT, "amp_corr_plots"),
    "corrtxt": os.path.join(OUTPUT_ROOT, "corr_txt"),
}
for d in DIRS.values():
    os.makedirs(d, exist_ok=True)


# ===================== Station Info =====================
def load_station_info(path):
    if not os.path.exists(path):
        print(f"Warning: Station info file does not exist: {path}")
        return {}
    try:
        df = pd.read_csv(path)
        df.columns = df.columns.str.strip()
        out = {}
        for _, r in df.iterrows():
            out[f"{str(r['Network']).strip()}.{str(r['Station']).strip()}"] = {
                'network': str(r['Network']).strip(),
                'station': str(r['Station']).strip(),
                'elevation': r.get('Elevation', np.nan),
                'latitude': r.get('Latitude', np.nan),
                'longitude': r.get('Longitude', np.nan),
            }
        print(f"Loaded {len(out)} station information entries")
        return out
    except Exception as e:
        print(f"Failed to read station info: {e}")
        return {}

# ===================== Parse R20 filtered txt =====================
def parse_events(info_file):
    try:
        with open(info_file, 'r', encoding='utf-8') as f:
            lines = [l.rstrip('\n') for l in f.readlines()]
    except Exception as e:
        print(f"Warning: Failed to read {info_file}: {e}")
        return []
    if len(lines) < 2:
        return []

    col = {n.strip().lower(): i for i, n in enumerate(lines[0].split('\t'))}
    need = ['station', 'channel', 'date', 'utc_time', 'onset(s)', 'end(s)', 'dur(s)', 'snr']
    if any(k not in col for k in need):
        print(f"Warning: Header anomaly: {lines[0]}")
        return []

    evs = []
    for l in lines[1:]:
        if not l.strip():
            continue
        p = l.split('\t')
        if len(p) <= max(col[k] for k in need):
            continue
        try:
            evs.append({
                'sta':   p[col['station']].strip(),
                'ch':    p[col['channel']].strip(),
                'date':  p[col['date']].strip(),
                'utc':   p[col['utc_time']].strip(),
                'onset': float(p[col['onset(s)']]),
                'end':   float(p[col['end(s)']]),
                'dur':   float(p[col['dur(s)']]),
                'snr':   float(p[col['snr']]),
            })
        except (ValueError, IndexError):
            continue
    return evs

def group_by_utc(evs):
    g = {}
    for e in evs:
        k = (e['sta'], e['date'], e['utc'])
        if k not in g:
            g[k] = {'sta': e['sta'], 'date': e['date'], 'utc': e['utc'],
                    'onset': e['onset'], 'end': e['end'], 'dur': e['dur'], 'snr': {}}
        g[k]['snr'][e['ch']] = e['snr']
    return list(g.values())

# ===================== Features =====================
def compute_features(tr, dur_sec):
    sr = tr.stats.sampling_rate
    d = tr.data.astype(np.float64)
    n = len(d)
    i0 = min(int(SIGNAL_START_SEC * sr), n)
    i1 = min(int((SIGNAL_START_SEC + dur_sec) * sr), n)
    sig = d[i0:i1] if i1 > i0 else d

    np_ = int(NOISE_DURATION * sr)
    noise_pre = d[max(0, i0 - np_):i0]
    noise_post = d[i1:min(n, i1 + np_)]
    noise = np.concatenate([noise_pre, noise_post]) if noise_pre.size or noise_post.size else np.array([])

    max_amp = float(np.max(np.abs(sig))) if sig.size else 0.0
    p2p = float(np.ptp(sig)) if sig.size else 0.0

    try:
        if sig.size < 1000:
            sig_f = resample(sig, 1000); fsr = sr * (1000 / sig.size)
        else:
            sig_f, fsr = sig, sr
        nper = max(8, min(512, len(sig_f) // 4))
        f, pxx = welch(sig_f, fs=fsr, nperseg=nper, noverlap=nper // 2, window='hann')
        s = pxx.sum() + 1e-10
        sp_cent = float((f * pxx).sum() / s)
        sp_bw = float(np.sqrt((pxx * (f - sp_cent)**2).sum() / s))
        dom = float(f[np.argmax(pxx)])
    except Exception:
        sp_cent = sp_bw = dom = 0.0

    return {'max_amp': max_amp, 'p2p': p2p,
            'sp_cent': sp_cent, 'sp_bw': sp_bw, 'dom_freq': dom,
            'dur': len(sig) / sr}

# ===================== mseed =====================
def find_mseed(station_dir, utc):
    sta = os.path.basename(station_dir)
    ed = os.path.join(station_dir, f"{sta}_Event_data")
    if not os.path.isdir(ed):
        return None
    us = utc.split('.')[0]
    for cand in (f"{sta}.{utc}.mseed", f"{sta}.{us}.mseed",
                 f"{sta}_{utc}.mseed", f"{sta}_{us}.mseed"):
        p = os.path.join(ed, cand)
        if os.path.exists(p):
            return p
    for fn in sorted(os.listdir(ed)):
        if fn.endswith('.mseed') and sta in fn and us.replace('T', '') in fn.replace('T', ''):
            return os.path.join(ed, fn)
    return None

# ===================== Cross-correlation =====================
def load_reference(path):
    if not os.path.exists(path):
        print(f"Warning: Reference file does not exist: {path}")
        return None, None
    try:
        with open(path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        sr, skip = None, 0
        for l in lines:
            if l.startswith('#'):
                if 'Sampling rate' in l:
                    try: sr = float(l.split(':')[-1].replace('Hz', '').strip())
                    except: pass
                skip += 1
            else:
                break
        df = pd.read_csv(path, sep='\t', comment='#', header=None, skiprows=skip)
        ref = df.iloc[:, 1].values.astype(np.float64) if df.shape[1] >= 4 else df.iloc[:, 0].values.astype(np.float64)
        print(f"Reference HHZ loaded: {len(ref)} samples, sr={sr}")
        return np.abs(ref), sr
    except Exception as e:
        print(f"Warning: Failed to read reference: {e}")
        return None, None

def max_corr(a, ref):
    a = np.abs(np.asarray(a, np.float64)) - np.mean(np.abs(a))
    b = ref - np.mean(ref)
    if len(a) != len(b):
        b = np.interp(np.linspace(0, 1, len(a)), np.linspace(0, 1, len(b)), b)
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-15 or nb < 1e-15:
        return 0.0
    return float(np.max(np.abs(np.convolve(a / na, (b / nb)[::-1], mode='full'))))

def cross_correlate(st, ref, dur):
    out = {}
    for ch in CHANNELS:
        tr = next((t for t in st if t.stats.channel.upper() == ch), None)
        if tr is None or ref is None:
            out[ch] = 0.0
            continue
        sr = tr.stats.sampling_rate
        i0 = min(int(SIGNAL_START_SEC * sr), len(tr.data))
        i1 = min(int((SIGNAL_START_SEC + dur) * sr), len(tr.data))
        seg = tr.data[i0:i1]
        out[ch] = max_corr(seg, ref) if seg.size > 1 else 0.0
    return out, sum(out.values())

# ===================== HDF5 (passed events only) =====================
def save_hdf5(path, ev, feats, corr, meta, station_info):
    key = f"ev_{meta['eid']:06d}"
    try:
        with h5py.File(path, 'a') as f:
            if key in f:
                return False
            g = f.create_group(key)
            si = station_info or {}
            net, sta = (ev['sta'].split('.', 1) + [''])[:2] if '.' in ev['sta'] else ('', ev['sta'])
            sg = g.create_group("station_info")
            for k, v in (('network', net), ('station', sta),
                         ('elevation', si.get('elevation', np.nan)),
                         ('latitude', si.get('latitude', np.nan)),
                         ('longitude', si.get('longitude', np.nan))):
                sg.attrs[k] = v

            g.attrs['event_id'] = int(meta['eid'])
            g.attrs['station'] = ev['sta']
            g.attrs['date'] = ev['date']
            g.attrs['utc'] = ev['utc']
            g.attrs['duration_sec'] = float(ev['dur'])
            g.attrs['corr_sum'] = round(float(corr['sum']), 4)
            g.attrs['amp_sum'] = round(float(meta['amp_sum']), 4)

            wg = g.create_group("waveforms/raw")
            for tr in meta['stream']:
                wg.create_dataset(tr.stats.channel, data=(tr.data.astype(np.float32) * 1e6),
                                  compression="gzip", compression_opts=6)
                wg[tr.stats.channel].attrs['unit'] = 'um/s'
                wg[tr.stats.channel].attrs['sampling_rate'] = float(tr.stats.sampling_rate)

            fg = g.create_group("features")
            for ch in CHANNELS:
                c = fg.create_group(ch)
                c.attrs['SNR'] = float(feats[ch]['snr']) if ch in feats else np.nan
                c.attrs['Max_Amplitude'] = float(feats[ch]['max_amp']) if ch in feats else np.nan
                c.attrs['Peak_to_Peak'] = float(feats[ch]['p2p']) if ch in feats else np.nan
                c.attrs['Dominant_Frequency_Hz'] = float(feats[ch]['dom_freq']) if ch in feats else np.nan
                c.attrs['Spectral_Centroid_Hz'] = float(feats[ch]['sp_cent']) if ch in feats else np.nan
                c.attrs['Spectral_Bandwidth_Hz'] = float(feats[ch]['sp_bw']) if ch in feats else np.nan
                c.attrs['Duration_sec'] = float(feats[ch]['dur']) if ch in feats else np.nan
            f.flush()
            return True
    except Exception as e:
        print(f"Failed to save HDF5 [{key}]: {e}")
        return False

# ===================== Plot (subfolder per station) =====================
def plot_event(st, ev, corr, meta, sta_plot_dir):
    """Save plot by station: plot_dir/{sta}/{sta}_{date}_{utc}.png"""
    os.makedirs(sta_plot_dir, exist_ok=True)
    path = os.path.join(sta_plot_dir, f"{ev['sta']}_{ev['date']}_{ev['utc'].replace(':','-')}.png")
    try:
        sr = st[0].stats.sampling_rate
        i0 = int(SIGNAL_START_SEC * sr)
        i1 = int((SIGNAL_START_SEC + ev['dur']) * sr)
        fig, axes = plt.subplots(4, 1, figsize=(13, 10), sharex=True)
        for ax, ch in zip(axes[:3], CHANNELS):
            tr = next((t for t in st if t.stats.channel.upper() == ch), None)
            if tr is not None:
                t = np.arange(len(tr.data)) / tr.stats.sampling_rate
                ax.plot(t, tr.data, color='black', lw=0.7)
                ax.axvspan(i0 / sr, i1 / sr, alpha=0.15, color='green')
            ax.set_ylabel(ch, fontsize=10)
            ax.grid(alpha=0.25)
        axes[0].set_title(f"{ev['sta']} {ev['date']} {ev['utc']}  "
                          f"CorrSum={corr['sum']:.2f}  AmpSum={meta['amp_sum']:.1f}  FILTERED",
                          fontsize=11, fontweight='bold')
        vals = [corr[c] for c in CHANNELS] + [corr['sum']]
        bars = axes[3].bar(CHANNELS + ['SUM'], vals, color=['gray', 'blue', 'red', 'goldenrod'], alpha=0.75)
        for b, v in zip(bars, vals):
            axes[3].text(b.get_x() + b.get_width() / 2, v + 0.02, f'{v:.2f}', ha='center', fontsize=10, fontweight='bold')
        axes[3].axhline(CORR_THRESHOLD, color='red', ls='--', label=f'Corr>{CORR_THRESHOLD}')
        axes[3].set_ylabel('Max Rho'); axes[3].legend(fontsize=8); axes[3].grid(alpha=0.25, axis='y')
        axes[3].set_xlabel('Time (s)')
        plt.tight_layout()
        plt.savefig(path, dpi=PLOT_DPI, bbox_inches='tight')
        plt.close(fig)
        return path
    except Exception as e:
        print(f"Warning: Plot failed: {e}")
        return None

# ===================== Build CSV Row (fully aligned with appendix format) =====================
def build_csv_row(eid, net, sta, ev, feats, corr, corr_sum, amp_sum):
    row = {
        'eid': eid,
        'network': net,
        'station': sta,
        'date': ev['date'],
        'utc': ev['utc'],
        'onset_sec': ev['onset'],
        'end_sec': ev['end'],
        'duration_sec': ev['dur'],
        'snr_source': feats.get('HHZ', {}).get('snr', np.nan),
        'dom_freq_source': feats.get('HHZ', {}).get('dom_freq', np.nan),
        'max_amp_source': feats.get('HHZ', {}).get('max_amp', np.nan),
    }
    for ch in CHANNELS:
        f = feats.get(ch, {})
        row[f'dur_{ch}'] = f.get('dur', np.nan)
        row[f'max_amp_{ch}'] = f.get('max_amp', np.nan)
        row[f'p2p_{ch}'] = f.get('p2p', np.nan)
        row[f'snr_{ch}'] = f.get('snr', np.nan)
        row[f'sp_cent_{ch}'] = f.get('sp_cent', np.nan)
        row[f'sp_bw_{ch}'] = f.get('sp_bw', np.nan)
        row[f'dom_freq_{ch}'] = f.get('dom_freq', np.nan)
    for ch in CHANNELS:
        row[f'corr_{ch}'] = round(corr.get(ch, 0.0), 4)
    row['corr_sum'] = round(corr_sum, 4)
    row['amp_sum'] = round(amp_sum, 4)
    return row

# CSV column order (fully aligned with appendix + cross-correlation appended at end)
CSV_COLUMNS = (
    ['eid', 'network', 'station', 'date', 'utc', 'onset_sec', 'end_sec', 'duration_sec',
     'snr_source', 'dom_freq_source', 'max_amp_source'] +
    [f'dur_{c}' for c in CHANNELS] +
    [f'max_amp_{c}' for c in CHANNELS] +
    [f'p2p_{c}' for c in CHANNELS] +
    [f'snr_{c}' for c in CHANNELS] +
    [f'sp_cent_{c}' for c in CHANNELS] +
    [f'sp_bw_{c}' for c in CHANNELS] +
    [f'dom_freq_{c}' for c in CHANNELS] +
    [f'corr_{c}' for c in CHANNELS] +
    ['corr_sum', 'amp_sum']
)

# ===================== Main Workflow (sequential filtering: amplitude first, then cross-correlation) =====================
def run(input_root, info_dict, ref, target_stations=None, target_networks=None):
    dirs = [d for d in sorted(os.listdir(input_root))
            if os.path.isdir(os.path.join(input_root, d)) and '.' in d
            and os.path.isdir(os.path.join(input_root, d, "statistics"))
            and os.path.isdir(os.path.join(input_root, d, f"{d}_Event_data"))]
    if target_networks:
        dirs = [d for d in dirs if d.split('.')[0] in target_networks]
    if target_stations:
        dirs = [d for d in dirs if d in target_stations]
    print(f"Stations to process ({len(dirs)}): {dirs}")

    tot = {'pass': 0, 'plot': 0, 'miss': 0}
    tot_amp_filt = 0
    tot_corr_filt = 0
    tot_events = 0
    station_summaries = []

    for sta in dirs:
        sdir = os.path.join(input_root, sta)
        txt = os.path.join(sdir, "statistics", f"{sta}_all_events_filtered.txt")
        if not os.path.exists(txt):
            print(f"Warning: Missing {os.path.basename(txt)}, skipping")
            continue
        events = group_by_utc(parse_events(txt))
        events.sort(key=lambda e: (e['date'], e['utc']))
        sinfo = info_dict.get(sta, {})
        net = sinfo.get('network', sta.split('.')[0] if '.' in sta else '')

        n_pass = n_plot = n_miss = 0
        n_amp_filt = 0
        n_corr_filt = 0
        eid_pass = 1
        corr_lines = []
        rows_pass = []

        sta_plot_dir = os.path.join(DIRS['plot'], sta)

        for ev in tqdm(events, desc=sta):
            mp = find_mseed(sdir, ev['utc'])
            if mp is None:
                n_miss += 1; continue
            try:
                st = read(mp)
            except Exception:
                n_miss += 1; continue
            st_3c = Stream([t for t in st if t.stats.channel.upper() in CHANNELS])
            if len(st_3c) != 3:
                n_miss += 1; continue

            feats = {t.stats.channel.upper(): compute_features(t, ev['dur']) for t in st_3c}
            for ch in CHANNELS:
                if ch in ev['snr']:
                    feats.setdefault(ch, {})['snr'] = ev['snr'][ch]
            amp_sum = sum(feats[c]['max_amp'] for c in CHANNELS if c in feats)

            corr, corr_sum = cross_correlate(st_3c, ref, ev['dur'])
            corr['sum'] = corr_sum

            meta = {'eid': 0, 'amp_sum': amp_sum, 'stream': st_3c}

            # Sequential filtering: amplitude first, then cross-correlation
            if amp_sum > AMP_THRESHOLD:
                n_plot += 1
                n_amp_filt += 1
                if ENABLE_PLOT:
                    plot_event(st_3c, ev, corr, meta, sta_plot_dir)
                tag = 'FILT_AMP'
            elif corr_sum > CORR_THRESHOLD:
                n_plot += 1
                n_corr_filt += 1
                if ENABLE_PLOT:
                    plot_event(st_3c, ev, corr, meta, sta_plot_dir)
                tag = 'FILT_CORR'
            else:
                n_pass += 1; meta['eid'] = eid_pass
                if save_hdf5(os.path.join(DIRS['hdf5'], f"{sta.replace('.', '_')}_events.h5"),
                             ev, feats, corr, meta, sinfo):
                    rows_pass.append(build_csv_row(eid_pass, net, sta, ev, feats, corr, corr_sum, amp_sum))
                    eid_pass += 1
                tag = 'PASS'

            corr_lines.append(f"{ev['date']:<11}{ev['utc']:<24}{ev['dur']:<7.2f}"
                              f"{corr_sum:<9.4f}{amp_sum:<10.2f}{tag:<10}\n")
            del st, st_3c

        n_total_valid = n_pass + n_plot

        # Detail txt (per-event)
        if corr_lines:
            with open(os.path.join(DIRS['corrtxt'], f"{sta.replace('.', '_')}_corr_summary.txt"),
                      'w', encoding='utf-8') as f:
                f.write(f"# {sta}  Sequential Filter: Step1 AmpSum>{AMP_THRESHOLD} -> FILT_AMP\n")
                f.write(f"#                        Step2 CorrSum>{CORR_THRESHOLD} -> FILT_CORR\n")
                f.write(f"#                        Both pass -> PASS(save hdf5)\n")
                f.write(f"# {'Date':<11}{'UTC':<24}{'Dur':<7}{'CorrSum':<9}{'AmpSum':<10}Tag\n")
                f.writelines(corr_lines)

        # Station-level filter statistics txt
        filt_stat_path = os.path.join(DIRS['corrtxt'], f"{sta.replace('.', '_')}_filter_stats.txt")
        with open(filt_stat_path, 'w', encoding='utf-8') as f:
            f.write(f"# {sta} Sequential Filter Statistics (STATION-LEVEL)\n")
            f.write(f"# Step 1: AmpSum > {AMP_THRESHOLD} -> filtered by amplitude\n")
            f.write(f"# Step 2: CorrSum > {CORR_THRESHOLD} -> filtered by correlation (passed step 1)\n")
            f.write(f"# Both pass -> PASS (saved to hdf5)\n")
            f.write(f"#\n")
            f.write(f"{'Station':<40}: {sta}\n")
            f.write(f"{'Network':<40}: {net}\n")
            f.write(f"{'Total events in txt':<40}: {len(events)}\n")
            f.write(f"{'Successfully read (3ch)':<40}: {n_total_valid}\n")
            f.write(f"{'Missing (no mseed / <3ch)':<40}: {n_miss}\n")
            f.write(f"{'─'*60}\n")
            f.write(f"{'Step 1 - Filtered by Amplitude':<40}: {n_amp_filt}\n")
            f.write(f"{'Step 2 - Filtered by Correlation':<40}: {n_corr_filt}\n")
            f.write(f"{'PASS (saved to hdf5)':<40}: {n_pass}\n")
            f.write(f"{'─'*60}\n")
            f.write(f"{'Amp threshold':<40}: {AMP_THRESHOLD}\n")
            f.write(f"{'Corr threshold':<40}: {CORR_THRESHOLD}\n")

        # Feature CSV
        if rows_pass:
            df_out = pd.DataFrame(rows_pass)
            for c in CSV_COLUMNS:
                if c not in df_out.columns:
                    df_out[c] = np.nan
            df_out = df_out[CSV_COLUMNS]
            df_out.to_csv(os.path.join(DIRS['feat'], f"{sta}_features.csv"), index=False)

        # Accumulate global totals
        tot['pass'] += n_pass; tot['plot'] += n_plot; tot['miss'] += n_miss
        tot_amp_filt += n_amp_filt
        tot_corr_filt += n_corr_filt
        tot_events += len(events)
        station_summaries.append(f"{sta}: pass={n_pass}, amp_filt={n_amp_filt}, corr_filt={n_corr_filt}, miss={n_miss}")

        print(f"Summary {sta}: Pass={n_pass}  AmpFiltered={n_amp_filt}  CorrFiltered={n_corr_filt}  Missing={n_miss}")

    # Global summary statistics txt (independent file, does not overwrite any station file)
    global_stat_path = os.path.join(DIRS['corrtxt'], "ALL_STATIONS_filter_stats.txt")
    with open(global_stat_path, 'w', encoding='utf-8') as f:
        f.write(f"# ALL STATIONS Sequential Filter Statistics (GLOBAL SUMMARY)\n")
        f.write(f"# Step 1: AmpSum > {AMP_THRESHOLD} -> filtered by amplitude\n")
        f.write(f"# Step 2: CorrSum > {CORR_THRESHOLD} -> filtered by correlation\n")
        f.write(f"# This file is the SUM of all stations listed below.\n")
        f.write(f"# Each station also has its own individual _filter_stats.txt\n")
        f.write(f"#\n")
        f.write(f"{'Stations included':<40}: {', '.join(dirs)}\n")
        f.write(f"{'Number of stations':<40}: {len(dirs)}\n")
        f.write(f"#\n")
        f.write(f"{'Per-station breakdown':<40}:\n")
        for ss in station_summaries:
            f.write(f"#   {ss}\n")
        f.write(f"#\n")
        f.write(f"{'Total events (all stations)':<40}: {tot_events}\n")
        f.write(f"{'Missing':<40}: {tot['miss']}\n")
        f.write(f"{'─'*60}\n")
        f.write(f"{'Step 1 - Filtered by Amplitude':<40}: {tot_amp_filt}\n")
        f.write(f"{'Step 2 - Filtered by Correlation':<40}: {tot_corr_filt}\n")
        f.write(f"{'PASS (saved to hdf5)':<40}: {tot['pass']}\n")
        f.write(f"{'─'*60}\n")
        f.write(f"{'Amp threshold':<40}: {AMP_THRESHOLD}\n")
        f.write(f"{'Corr threshold':<40}: {CORR_THRESHOLD}\n")

    print(f"\n{'='*50}")
    print(f"Summary: Pass={tot['pass']}  AmpFiltered={tot_amp_filt}  CorrFiltered={tot_corr_filt}  Missing={tot['miss']}")
    print(f"Output: {OUTPUT_ROOT}")
    print(f"Station-level stats: {DIRS['corrtxt']}\\{{sta}}_filter_stats.txt")
    print(f"Global summary:   {global_stat_path}")

if __name__ == "__main__":
    info = load_station_info(STATION_INFO_CSV)
    ref, _ = load_reference(REFERENCE_SIGNAL_TXT)
    if ref is None:
        print("Reference HHZ unavailable, exiting")
    else:
        run(INPUT_ROOT, info, ref, TARGET_STATIONS, TARGET_NETWORKS)