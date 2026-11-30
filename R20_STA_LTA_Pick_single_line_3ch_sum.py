import os
import re
import gc
import time
import numpy as np
from obspy import read, Stream
from obspy.signal.trigger import classic_sta_lta, trigger_onset

from tqdm import tqdm
from collections import OrderedDict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# -------------------------- CONFIG --------------------------
sta_len = 0.1
lta_len = 10
threshold_on = 6.0
threshold_off = 2.0

SNR_MIN = 3.0

min_duration = 0.2
max_duration = 4.0

noise_window_sec = 2
event_cut_before = 5.0
event_cut_after = 5.0


current_dir = os.path.dirname(os.path.abspath(__file__))

root_dir = os.path.join(current_dir, "Rawdata_RESP_Filter_4_30")
output_root   = os.path.join(current_dir, "R1_STALTA_pick_4_30_3ch")
# -------------------------- Configuration --------------------------
station_csv = os.path.join(current_dir, "SDEs_Station_info.csv")

os.makedirs(output_root, exist_ok=True)

TARGET_NETWORKS = ["1S"]
TARGET_STATIONS = ["1S.K06"]
TARGET_STATIONS = []
CHANNEL_Z = "HHZ"
CHANNEL_N = "HH1"
CHANNEL_E = "HH2"

# ===================== Plot Config =====================
ENABLE_PLOTTING = 0
PLOT_FORMAT = "png"
PLOT_DPI = 100
MAX_PLOTS_PER_STATION = 1000

# ===================== Statistics Class (simplified) =====================
class FilterStats:
    def __init__(self, name=""):
        self.name = name
        self.total_events = 0
        self.duration_filtered = 0
        self.snr_filtered = 0
        self.passed_events = 0
        self.all_snr_values = []
        self.all_duration_values = []
        
    def record_event(self, duration, snr_sum):
        self.total_events += 1
        self.all_snr_values.append(snr_sum)
        self.all_duration_values.append(duration)
        
        snr_ok = (not np.isnan(snr_sum)) and (snr_sum >= SNR_MIN)
        if not snr_ok:
            self.snr_filtered += 1
        else:
            self.passed_events += 1
    
    def record_duration_filtered(self):
        self.duration_filtered += 1
    
    def get_summary_text(self):
        total_raw = self.duration_filtered + self.total_events
        lines = []
        lines.append(f"{'='*60}")
        lines.append(f"  FILTER STATISTICS - {self.name}")
        lines.append(f"{'='*60}")
        lines.append(f"  Raw triggers (before duration filter): {total_raw}")
        lines.append(f"    |- Duration filtered (<{min_duration}s or >{max_duration}s): {self.duration_filtered}")
        lines.append(f"    L-> Entering SNR filter: {self.total_events}")
        lines.append(f"")
        lines.append(f"  SNR filtered (<{SNR_MIN}): {self.snr_filtered}")
        lines.append(f"    L-> Passed: {self.passed_events}")
        if self.total_events > 0:
            lines.append(f"  Pass rate: {self.passed_events/self.total_events*100:.1f}%")
        if self.all_snr_values:
            snr_arr = np.array([v for v in self.all_snr_values if not np.isnan(v)])
            if len(snr_arr) > 0:
                lines.append(f"  SNR: min={snr_arr.min():.1f}, max={snr_arr.max():.1f}, median={np.median(snr_arr):.1f}")
            dur_arr = np.array(self.all_duration_values)
            lines.append(f"  Duration: min={dur_arr.min():.2f}s, max={dur_arr.max():.2f}s, median={np.median(dur_arr):.2f}s")
        lines.append(f"{'='*60}")
        return "\n".join(lines)
    
    def print_summary(self):
        print(self.get_summary_text())


# ===================== Utility (SNR only) =====================
def compute_snr(data, sr, onset_idx, end_idx, noise_win_sec=2.0):
    """Compute SNR only, without frequency or amplitude."""
    if len(data) == 0 or onset_idx >= end_idx:
        return np.nan
    
    signal_data = data[onset_idx:end_idx]
    if len(signal_data) == 0:
        return np.nan
    
    n_noise = int(noise_win_sec * sr)
    if n_noise < 1:
        return np.nan
    
    noise_pre = data[max(0, onset_idx - n_noise):onset_idx]
    noise_post = data[end_idx:min(len(data), end_idx + n_noise)]
    noise_data = np.concatenate([noise_pre, noise_post]) if len(noise_pre) > 0 and len(noise_post) > 0 else (noise_pre if len(noise_pre) > 0 else noise_post)
    
    if len(noise_data) == 0:
        return np.nan
    
    signal_rms = np.sqrt(np.mean(signal_data ** 2)) + 1e-10
    noise_rms = np.sqrt(np.mean(noise_data ** 2)) + 1e-10
    return signal_rms / noise_rms


# ===================== Batch Writer =====================
class BatchWriter:
    def __init__(self):
        self.buffers = {}
    
    def write(self, filepath, line, header=None):
        if filepath not in self.buffers:
            self.buffers[filepath] = []
            if header:
                self.buffers[filepath].append(header)
        self.buffers[filepath].append(line)
        if len(self.buffers[filepath]) >= 200:
            self.flush(filepath)
    
    def flush(self, filepath=None):
        if filepath:
            if filepath in self.buffers and self.buffers[filepath]:
                with open(filepath, "a", encoding="utf-8") as f:
                    f.writelines(self.buffers[filepath])
                self.buffers[filepath] = []
        else:
            for fp in list(self.buffers.keys()):
                self.flush(fp)
    
    def close(self):
        self.flush()


# ===================== Plot =====================
def plot_event_3c_fast(tr_z, tr_n, tr_e, data_sum, cft, on, off, sr, onset_utc, event_params, save_path):
    if not ENABLE_PLOTTING:
        return
    npts = len(data_sum)
    if npts < 2:
        return
    t = (np.arange(npts) - on) / sr
    t_on, t_off = 0.0, (off - on) / sr
    
    fig, axes = plt.subplots(5, 1, figsize=(15, 12), sharex=True)
    axes[0].plot(t, tr_z.data, color='#1f77b4', linewidth=1.5, label='HHZ')
    axes[1].plot(t, tr_n.data, color='#1f77b4', linewidth=1.5, label='HH1')
    axes[2].plot(t, tr_e.data, color='#1f77b4', linewidth=1.5, label='HH2')
    axes[3].plot(t, data_sum, color='#d62728', linewidth=1.5)
    axes[4].plot(t, cft, color='#2ca02c', linewidth=1.5)
    axes[4].axhline(threshold_on, color='#ff7f0e', linestyle='--', linewidth=1.2, label=f'ON ({threshold_on})')
    axes[4].axhline(threshold_off, color='#9467bd', linestyle='--', linewidth=1.2, label=f'OFF ({threshold_off})')
    
    for ax in axes:
        ax.axvline(t_on, color='#ff7f0e', linestyle='--', linewidth=1.2, alpha=0.7)
        ax.axvline(t_off, color='#9467bd', linestyle='--', linewidth=1.2, alpha=0.7)
        ax.grid(True, alpha=0.3, linestyle=':', linewidth=0.5)
    
    axes[0].set_ylabel("Amplitude (um/s)")
    axes[1].set_ylabel("Amplitude (um/s)")
    axes[2].set_ylabel("Amplitude (um/s)")
    axes[3].set_ylabel("|Sum|")
    axes[4].set_ylabel("STA/LTA")
    axes[4].set_xlabel("Time (s)")
    
    title = f"{tr_z.stats.network}.{tr_z.stats.station} | {onset_utc.strftime('%Y-%m-%d %H:%M:%S')} | Dur: {event_params.get('duration',0):.2f}s | SNR: {event_params.get('snr',0):.1f}"
    fig.suptitle(title, fontsize=12, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=PLOT_DPI, bbox_inches='tight')
    plt.close(fig)
    gc.collect()


# ===================== 3C Reading =====================
def find_3c_files_from_z(z_file):
    dirname, fname = os.path.split(z_file)
    if CHANNEL_Z not in fname.upper(): return None
    fname_n = fname.upper().replace(CHANNEL_Z, CHANNEL_N)
    fname_e = fname.upper().replace(CHANNEL_Z, CHANNEL_E)
    _, ext = os.path.splitext(fname)
    path_n = os.path.join(dirname, os.path.splitext(fname_n)[0] + ext)
    path_e = os.path.join(dirname, os.path.splitext(fname_e)[0] + ext)
    if not (os.path.exists(path_n) and os.path.exists(path_e)): return None
    return z_file, path_n, path_e

def read_3c_stream(z_file):
    paths = find_3c_files_from_z(z_file)
    if paths is None: return None
    try:
        st = Stream()
        for p in paths: st += read(p)
        return st
    except: return None


# ===================== Core Processing =====================
def process_stream_collect_3c(stream, save_folder, plot_counter, writer, stats, plot_dir):
    if stream is None or len(stream) == 0: return []
    comp_map = {tr.stats.channel.upper(): tr for tr in stream}
    if not all(ch in comp_map for ch in [CHANNEL_Z, CHANNEL_N, CHANNEL_E]): return []
    
    tr_z, tr_n, tr_e = comp_map[CHANNEL_Z], comp_map[CHANNEL_N], comp_map[CHANNEL_E]
    sr = tr_z.stats.sampling_rate
    npts = tr_z.stats.npts
    if any(tr.stats.sampling_rate != sr or tr.stats.npts != npts for tr in [tr_n, tr_e]): return []
    
    data_z = tr_z.data.astype(np.float32)
    data_n = tr_n.data.astype(np.float32)
    data_e = tr_e.data.astype(np.float32)
    data_sum = np.abs(data_z) + np.abs(data_n) + np.abs(data_e)
    
    cft = classic_sta_lta(data_sum, max(1,int(sta_len*sr)), max(1,int(lta_len*sr)))
    on_off = trigger_onset(cft, threshold_on, threshold_off)
    
    events = []
    sta_name = f"{tr_z.stats.network}.{tr_z.stats.station}"
    statistics_dir = os.path.join(save_folder, "statistics")
    os.makedirs(statistics_dir, exist_ok=True)
    
    raw_txt = os.path.join(statistics_dir, f"{sta_name}_all_events_raw.txt")
    filt_txt = os.path.join(statistics_dir, f"{sta_name}_all_events_filtered.txt")
    raw_hdr = "Station\tChannel\tDate\tUTC_Time\tOnset(s)\tEnd(s)\tDur(s)\tSNR\n"
    filt_hdr = "Station\tChannel\tDate\tUTC_Time\tOnset(s)\tEnd(s)\tDur(s)\tSNR\n"
    
    n_before, n_after = int(event_cut_before*sr), int(event_cut_after*sr)
    min_dur_samples, max_dur_samples = min_duration*sr, max_duration*sr
    
    for on, off in on_off:
        dur_samples = off - on
        if not (min_dur_samples <= dur_samples <= max_dur_samples):
            stats.record_duration_filtered()
            continue
        
        dur = dur_samples / sr
        onset_utc = tr_z.stats.starttime + on / sr
        utc_str = onset_utc.strftime("%Y%m%dT%H%M%S.%f")[:-3]
        date_str = onset_utc.strftime("%Y%m%d")
        
        # ★ Compute SNR only, no frequency or amplitude
        snr_z = compute_snr(data_z, sr, on, off, noise_window_sec)
        snr_n = compute_snr(data_n, sr, on, off, noise_window_sec)
        snr_e = compute_snr(data_e, sr, on, off, noise_window_sec)
        snr_sum = compute_snr(data_sum, sr, on, off, noise_window_sec)
        
        stats.record_event(dur, snr_sum)
        passed = (not np.isnan(snr_sum)) and (snr_sum >= SNR_MIN)
        filter_result = "PASS" if passed else "FAIL"
        
        start_idx = max(0, on - n_before)
        end_idx = min(npts - 1, off + n_after)
        cut_z = data_z[start_idx:end_idx+1].copy()
        cut_n = data_n[start_idx:end_idx+1].copy()
        cut_e = data_e[start_idx:end_idx+1].copy()
        cut_sum = data_sum[start_idx:end_idx+1].copy()
        cut_cft = cft[start_idx:end_idx+1].copy()
        on_rel = n_before
        off_rel = min(n_before + dur_samples, len(cut_z) - 1)
        
        # Write raw
        for ch_name, snr_val in [(CHANNEL_Z, snr_z), (CHANNEL_N, snr_n), (CHANNEL_E, snr_e)]:
            line = f"{sta_name}\t{ch_name}\t{date_str}\t{utc_str}\t{on/sr:.2f}\t{off/sr:.2f}\t{dur:.2f}\t{snr_val:.1f}\t{filter_result}\n"
            writer.write(raw_txt, line, raw_hdr)
        
        if passed:
            for ch_name, snr_val in [(CHANNEL_Z, snr_z), (CHANNEL_N, snr_n), (CHANNEL_E, snr_e)]:
                line = f"{sta_name}\t{ch_name}\t{date_str}\t{utc_str}\t{on/sr:.2f}\t{off/sr:.2f}\t{dur:.2f}\t{snr_val:.1f}\n"
                writer.write(filt_txt, line, filt_hdr)
                events.append({"sta_name": sta_name, "channel": ch_name, "date_str": date_str, "utc_time": utc_str,
                               "onset_sec": on/sr, "end_sec": off/sr, "duration": dur, "snr": snr_val})
            
            # Save mseed
            try:
                wave_dir = os.path.join(save_folder, f"{sta_name}_Event_data")
                os.makedirs(wave_dir, exist_ok=True)
                st_temp = Stream()
                for tr_orig, data_cut in [(tr_z, cut_z), (tr_n, cut_n), (tr_e, cut_e)]:
                    tr_copy = tr_orig.copy()
                    tr_copy.data = data_cut
                    tr_copy.stats.starttime = tr_orig.stats.starttime + start_idx / sr
                    st_temp.append(tr_copy)
                st_temp.write(os.path.join(wave_dir, f"{sta_name}.{utc_str}.mseed"), format="MSEED")
                del st_temp
            except: pass
            
            # Plot
            if ENABLE_PLOTTING and plot_counter["count"] < MAX_PLOTS_PER_STATION:
                try:
                    os.makedirs(plot_dir, exist_ok=True)
                    class ST: pass
                    for attr in ['data','stats']: pass
                    plot_event_3c_fast(
                        tr_z=type('T',(),{'data':cut_z,'stats':tr_z.stats})(),
                        tr_n=type('T',(),{'data':cut_n,'stats':tr_n.stats})(),
                        tr_e=type('T',(),{'data':cut_e,'stats':tr_e.stats})(),
                        data_sum=cut_sum, cft=cut_cft, on=on_rel, off=off_rel, sr=sr,
                        onset_utc=onset_utc, event_params={"duration": dur, "snr": snr_sum},
                        save_path=os.path.join(plot_dir, f"{sta_name}.{utc_str}.{PLOT_FORMAT}"))
                    plot_counter["count"] += 1
                except: pass
    
    return events


# ===================== Station Processing =====================
def should_process_station(station_dir):
    if "." not in station_dir: return False
    net, sta = station_dir.split(".", 1)
    if TARGET_NETWORKS and net.upper() not in TARGET_NETWORKS: return False
    if TARGET_STATIONS and f"{net}.{sta}" not in TARGET_STATIONS: return False
    return True

def process_one_station(station_dir, root_dir, output_root):
    station_path = os.path.join(root_dir, station_dir)
    all_file_info = []
    for file in os.listdir(station_path):
        if not file.lower().endswith(('.mseed','.msd','.miniseed')): continue
        if CHANNEL_Z not in file.upper(): continue
        m = re.search(r'(\d{8})', file)
        if not m: continue
        date_int = int(m.group(1))
        if not (20191001 <= date_int <= 20291022): continue
        if find_3c_files_from_z(os.path.join(station_path, file)) is None: continue
        all_file_info.append((file, date_int))
    
    if not all_file_info:
        print(f"[SKIP] {station_dir}: no valid 3C files")
        return 0, 0, [], None
    
    all_dates = sorted(set(d for _, d in all_file_info))
    first_date, last_date = all_dates[0], all_dates[-1]
    tasks = [f for f, d in all_file_info if d not in (first_date, last_date)]
    if not tasks:
        print(f"[SKIP] {station_dir}: no files after excluding first/last day")
        return 0, 0, [], None
    
    print(f"[START] {station_dir}: {len(tasks)} files")
    plot_counter = {"count": 0}
    writer = BatchWriter()
    stats = FilterStats(name=station_dir)
    plot_dir = os.path.join(output_root, station_dir, f"{station_dir}_plots")
    os.makedirs(plot_dir, exist_ok=True)
    
    station_events = 0
    for z_file in tqdm(tasks, desc=station_dir):
        try:
            st = read_3c_stream(os.path.join(root_dir, station_dir, z_file))
            if st is None: continue
            save_folder = os.path.join(output_root, station_dir)
            os.makedirs(save_folder, exist_ok=True)
            events = process_stream_collect_3c(st, save_folder, plot_counter, writer, stats, plot_dir)
            station_events += len(events)
            del st; gc.collect()
        except Exception as e:
            pass
    
    writer.close()
    stats.print_summary()
    with open(os.path.join(output_root, station_dir, f"{station_dir}_filter_statistics.txt"), "w") as f:
        f.write(stats.get_summary_text())
    
    return len(tasks), station_events, [], stats


def read_MSEED_sequential(root_dir, output_root):
    dirs = [d for d in os.listdir(root_dir) if os.path.isdir(os.path.join(root_dir,d)) and should_process_station(d)]
    print(f"Processing {len(dirs)} stations: {dirs}")
    global_stats = FilterStats(name="ALL STATIONS")
    for sd in dirs:
        _, _, _, stats = process_one_station(sd, root_dir, output_root)
        if stats:
            global_stats.total_events += stats.total_events
            global_stats.duration_filtered += stats.duration_filtered
            global_stats.snr_filtered += stats.snr_filtered
            global_stats.passed_events += stats.passed_events
            global_stats.all_snr_values.extend(stats.all_snr_values)
            global_stats.all_duration_values.extend(stats.all_duration_values)
    global_stats.print_summary()

if __name__ == "__main__":
    t0 = time.time()
    read_MSEED_sequential(root_dir, output_root)
    print(f"Elapsed: {time.time()-t0:.1f}s")