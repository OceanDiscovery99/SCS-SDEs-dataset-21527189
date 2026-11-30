import os
import csv
import gc
import datetime as _dt
import concurrent.futures

# Limit low-level matrix operation threads
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

from obspy import read, Stream
import matplotlib
matplotlib.use('Agg')

# -------------------------- Configuration --------------------------

TARGET_NETWORKS = ["1S"]
TARGET_STATIONS = []

DATE_START = 20190518
DATE_END   = 20260729
SKIP_CHANNELS = {"HDG"}

FREQ_MIN  = 4.0
FREQ_MAX  = 30.0
CORNERS   = 4
ZEROPHASE = True
NYQ_SAFE  = 0.45

MAX_WORKERS = 8
DEBUG = False

# ------------------------------------------------------------

current_dir = os.path.dirname(os.path.abspath(__file__))
data_root   = os.path.join(current_dir, "RAWdata_RemoveRESP")
output_root = os.path.join(current_dir, "Rawdata_RESP_Filter_"+str(int(FREQ_MIN))+'_'+str(int(FREQ_MAX)))
# -------------------------- Configuration --------------------------
station_csv = os.path.join(current_dir, "SDEs_Station_info.csv")

os.makedirs(output_root, exist_ok=True)

def csv_date_to_int(s):
    if not s: return None
    for fmt in ("%Y/%m/%d", "%Y-%m-%d", "%Y%m%d"):
        try: return int(_dt.datetime.strptime(s.strip(), fmt).strftime("%Y%m%d"))
        except ValueError: continue
    return None

def load_station_table(csv_path):
    table = {}
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            net = (row.get("Network") or "").strip().upper()
            sta = (row.get("Station") or "").strip().upper()
            if net and sta:
                table[(net, sta)] = (csv_date_to_int(row.get("Start")), csv_date_to_int(row.get("End")))
    return table

def parse_cha_date(fname):
    stem = fname[:-6] if fname.lower().endswith(".mseed") else fname
    up = stem.upper()
    if up.startswith("RESP_UM_"): parts = stem[len("RESP_um_"):].split("_")
    elif up.startswith("RAW_"): parts = stem[4:].split("_")
    else: parts = stem.split("_")

    if len(parts) < 3: return None, None

    cha = parts[2].upper()
    date_int = None
    for p in parts[3:]:
        if len(p) == 8 and p.isdigit():
            date_int = int(p)
            break
    return cha, date_int

def make_out_name(fname):
    stem, ext = os.path.splitext(fname)
    up = stem.upper()
    if up.startswith("RESP_UM_"): rest = stem[len("RESP_um_"):]
    elif up.startswith("RAW_"): rest = stem[4:]
    else: rest = stem
    return f"FILTER_{int(FREQ_MIN)}-{int(FREQ_MAX)}Hz_{rest}{ext}"

# ---------- Core processing function (runs in subprocess) ----------
def process_single_file(task_args):
    fpath, out_path = task_args
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    st = None
    try:
        st = read(fpath, format="MSEED")
        if len(st) == 0: return False, 0, "read empty", fpath
        st.sort()

        out_trs = []
        for tr in st:
            if tr.stats.channel.strip().upper() in SKIP_CHANNELS: continue
            try:
                sr = tr.stats.sampling_rate
                fmax = FREQ_MAX
                if fmax >= 0.5 * sr: fmax = NYQ_SAFE * sr
                if fmax <= FREQ_MIN: raise ValueError(f"sr={sr}Hz too low")

                tr.filter("bandpass", freqmin=FREQ_MIN, freqmax=fmax, corners=CORNERS, zerophase=ZEROPHASE)
                tr.stats.units = tr.stats.get("units", "um/s")
                out_trs.append(tr)
            except Exception:
                continue

        if not out_trs: return False, 0, "all traces failed", fpath

        Stream(traces=out_trs).write(out_path, format="MSEED")
        return True, len(out_trs), None, fpath

    except Exception as e:
        return False, 0, f"exception: {e}", fpath
    finally:
        if st is not None: del st

# ---------- Main workflow ----------
if __name__ == "__main__":
    station_table = load_station_table(station_csv)
    print(f"✅ Station table loaded: {len(station_table)} entries")

    print(f"📂 Scanning directory: {data_root}")
    first_level_dirs = [d for d in os.listdir(data_root) if os.path.isdir(os.path.join(data_root, d))]

    file_counters = {"pass": 0, "net_skip": 0, "not_in_csv": 0, "date_skip": 0, "channel_skip": 0}
    target_net_set = {n.strip().upper() for n in TARGET_NETWORKS} if TARGET_NETWORKS else None
    jobs = []

    for folder_name in first_level_dirs:
        if "." not in folder_name: continue
        net, sta = folder_name.split(".", 1)
        net, sta = net.strip().upper(), sta.strip().upper()
        station_key = f"{net}.{sta}"

        if target_net_set and net not in target_net_set:
            file_counters["net_skip"] += 1; continue

        key = (net, sta)
        if key not in station_table:
            file_counters["not_in_csv"] += 1; continue

        csv_start, csv_end = station_table[key]
        lo = csv_start if csv_start else DATE_START
        hi = csv_end if csv_end else DATE_END
        if DATE_START: lo = DATE_START if lo is None else max(lo, DATE_START)
        if DATE_END: hi = DATE_END if hi is None else min(hi, DATE_END)

        sta_dir = os.path.join(data_root, folder_name)
        for fname in os.listdir(sta_dir):
            if not fname.lower().endswith(".mseed"): continue
            cha, date_int = parse_cha_date(fname)
            if cha is None: continue

            if date_int and ((lo and date_int < lo) or (hi and date_int > hi)):
                file_counters["date_skip"] += 1; continue

            if cha in SKIP_CHANNELS:
                file_counters["channel_skip"] += 1; continue

            out_path = os.path.join(output_root, station_key, make_out_name(fname))
            jobs.append((os.path.join(sta_dir, fname), out_path))
            file_counters["pass"] += 1

    total = len(jobs)
    print(f"📊 Files passing filters: {total} pending processing")
    print(f"🚀 Starting parallel filtering (workers: {MAX_WORKERS})...\n")

    ok_cnt = 0
    fail_cnt = 0

    with concurrent.futures.ProcessPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = {executor.submit(process_single_file, job): job for job in jobs}

        # Print progress and filenames in real time
        for i, future in enumerate(concurrent.futures.as_completed(futures), 1):
            fpath, out_path = futures[future]
            fname = os.path.basename(fpath)
            try:
                ok, n_tr, msg, _ = future.result()
                if ok:
                    ok_cnt += 1
                    # Print every successfully processed file (processing is fast, so this shows stations/files live)
                    print(f"✅ [{i}/{total}] Processed: {fname} -> {os.path.basename(out_path)} ({n_tr} traces)")
                else:
                    fail_cnt += 1
                    print(f"❌ [{i}/{total}] Failed: {fname} | Reason: {msg}")
            except Exception as e:
                fail_cnt += 1
                print(f"❌ [{i}/{total}] Process exception: {fname} | {e}")

    print("\n================ Processing complete ================")
    print(f"Succeeded: {ok_cnt} | Failed: {fail_cnt}")
    print(f"🎉 All done! Output directory: {output_root}")