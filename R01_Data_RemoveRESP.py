import os
import csv
import glob
import gc
import datetime as _dt

from obspy import read, read_inventory, Stream
import matplotlib
matplotlib.use('Agg')

current_dir = os.path.dirname(os.path.abspath(__file__))
data_root   = os.path.join(current_dir, "RawData_RAW")
resp_file   = os.path.join(current_dir, "response_of_1S_4S.xml")
output_root = os.path.join(current_dir, "RAWdata_RemoveRESP")
# -------------------------- Configuration --------------------------
station_csv = os.path.join(current_dir, "SDEs_Station_info.csv")


TARGET_FOLDERS = ["1S", "2S", "3S", "4S"]
# TARGET_FOLDERS = []

# Station whitelist (empty means rely on CSV only)
TARGET_STATIONS = []          # e.g. ["3S.P04", "3S.P09"]

# Global date range (intersected with CSV range; None means unrestricted)
DATE_START = 20190518
DATE_END   = 20260729

SKIP_CHANNELS = {"HDG"}

# Remove-response parameters
OUTPUT_UNIT  = "VEL"           # -> m/s
WATER_LEVEL  = 60
PRE_FILT     = (0.1, 1, 40, 50)
UNIT_SCALE   = 1e6             # m/s -> um/s

DEBUG = True
# -------------------------------------------------------------------

os.makedirs(output_root, exist_ok=True)
_created_dirs = set()


def ensure_dir(path):
    if path not in _created_dirs:
        os.makedirs(path, exist_ok=True)
        _created_dirs.add(path)


# ---------- Utility functions ----------
def csv_date_to_int(s):
    if not s:
        return None
    s = s.strip()
    for fmt in ("%Y/%m/%d", "%Y-%m-%d", "%Y%m%d"):
        try:
            return int(_dt.datetime.strptime(s, fmt).strftime("%Y%m%d"))
        except ValueError:
            continue
    return None


def load_station_table(csv_path):
    """(network, station) -> (start_int, end_int)"""
    table = {}
    with open(csv_path, "r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            net = (row.get("Network") or "").strip().upper()
            sta = (row.get("Station") or "").strip().upper()
            if not net or not sta:
                continue
            table[(net, sta)] = (
                csv_date_to_int(row.get("Start")),
                csv_date_to_int(row.get("End")),
            )
    return table


def parse_name(fname):
    """
    RAW_{net}_{sta}_{cha}_{yyyymmdd}[_{hhmmss}].mseed
    Returns (net, sta, cha, date_int) or (None,) * 4
    """
    base = fname[:-6] if fname.lower().endswith(".mseed") else fname
    parts = base.split("_")
    if len(parts) < 5:
        return None, None, None, None
    net = parts[1].upper()
    sta = parts[2].upper()
    cha = parts[3].upper()
    date_int = None
    for p in parts[4:]:
        if len(p) == 8 and p.isdigit():
            date_int = int(p)
            break
    return net, sta, cha, date_int


def make_out_name(fname):
    """
    RAW_3S_P02_HH1_20230711_000000.mseed
        -> RESP_um_3S_P02_HH1_20230711_000000.mseed
    """
    stem, ext = os.path.splitext(fname)
    if stem.upper().startswith("RAW_"):
        stem = "RESP_um_" + stem[4:]
    else:
        stem = "RESP_um_" + stem
    return stem + ext


def remove_response_one(fpath, out_path, inv):
    """
    Read one mseed -> remove response per trace -> unit conversion
    -> write only the successful traces.
    Returns (ok, n_ok, msg)
    """
    st = None
    try:
        st = read(fpath)
        if len(st) == 0:
            return False, 0, "read empty"
        st.sort()

        out_trs = []
        for tr in st:
            if tr.stats.channel.strip().upper() in SKIP_CHANNELS:
                continue
            try:
                tr.remove_response(
                    inventory=inv,
                    output=OUTPUT_UNIT,
                    water_level=WATER_LEVEL,
                    pre_filt=PRE_FILT,
                )
                tr.data = tr.data * UNIT_SCALE       # m/s -> um/s
                tr.stats.units = "um/s"
                out_trs.append(tr)
            except Exception as e:
                if DEBUG:
                    print(f"  ❌ {tr.id} remove_response failed: {e}")
                continue

        if not out_trs:
            return False, 0, "all traces failed / skipped"

        ensure_dir(os.path.dirname(out_path))
        Stream(traces=out_trs).write(out_path, format="MSEED")
        return True, len(out_trs), None

    except Exception as e:
        return False, 0, f"exception: {e}"
    finally:
        if st is not None:
            del st


# ---------- Load resources ----------
try:
    inv = read_inventory(resp_file, format="stationxml")
    print("✅ Instrument response loaded successfully")
except Exception as e:
    print(f"❌ Failed to load instrument response, cannot continue: {e}")
    raise SystemExit(1)

if not os.path.isfile(station_csv):
    print(f"❌ Station table does not exist: {station_csv}")
    raise SystemExit(1)
station_table = load_station_table(station_csv)
print(f"✅ Station table loaded: {len(station_table)} (network, station) entries")

# ---------- Step 1: scan + filter ----------
mseed_files = glob.glob(os.path.join(data_root, "**", "*.mseed"), recursive=True)
print(f"📂 Found {len(mseed_files)} mseed files under {data_root}")

file_counters = {
    "folder_skip": 0, "parse_fail": 0,
    "not_in_csv": 0, "not_in_target": 0,
    "date_skip": 0, "channel_skip": 0, "pass": 0,
}

target_set = {s.strip().upper() for s in TARGET_STATIONS} if TARGET_STATIONS else None
jobs = []

for fpath in mseed_files:
    fname = os.path.basename(fpath)

    # Folder filtering
    top = os.path.relpath(fpath, data_root).split(os.sep)[0]
    if TARGET_FOLDERS and top not in TARGET_FOLDERS:
        file_counters["folder_skip"] += 1
        continue

    # Filename parsing
    net, sta, cha, date_int = parse_name(fname)
    if net is None:
        file_counters["parse_fail"] += 1
        continue

    key = (net, sta)
    station_key = f"{net}.{sta}"

    if key not in station_table:
        file_counters["not_in_csv"] += 1
        continue

    if target_set is not None and station_key not in target_set:
        file_counters["not_in_target"] += 1
        continue

    # Date: CSV ∩ global
    csv_start, csv_end = station_table[key]
    lo = csv_start if csv_start is not None else DATE_START
    hi = csv_end   if csv_end   is not None else DATE_END
    if DATE_START is not None:
        lo = DATE_START if lo is None else max(lo, DATE_START)
    if DATE_END is not None:
        hi = DATE_END if hi is None else min(hi, DATE_END)

    if date_int is not None and (
        (lo is not None and date_int < lo) or
        (hi is not None and date_int > hi)
    ):
        file_counters["date_skip"] += 1
        continue

    if cha in SKIP_CHANNELS:
        file_counters["channel_skip"] += 1
        continue

    jobs.append((fpath, station_key))
    file_counters["pass"] += 1

print(f"📊 Passed filtering: {file_counters['pass']} files pending remove_response")

# ---------- Step 2: remove response file by file ----------
ok_cnt = 0
fail_cnt = 0
total = len(jobs)

for i, (fpath, station_key) in enumerate(jobs, 1):
    fname = os.path.basename(fpath)
    out_path = os.path.join(output_root, station_key, make_out_name(fname))

    ok, n_tr, msg = remove_response_one(fpath, out_path, inv)
    if ok:
        ok_cnt += 1
        print(f"✅ [{i}/{total}] {fname} → {os.path.basename(out_path)} ({n_tr} traces)")
    else:
        fail_cnt += 1
        print(f"❌ [{i}/{total}] {fname}: {msg}")

    if i % 20 == 0:
        gc.collect()

gc.collect()

# ---------- Statistics ----------
print("\n================ File-level filtering statistics ================")
print(f"Skipped by folder filter: {file_counters['folder_skip']}")
print(f"Filename parsing failed: {file_counters['parse_fail']}")
print(f"Station not in CSV: {file_counters['not_in_csv']}")
print(f"Not in TARGET_STATIONS: {file_counters['not_in_target']}")
print(f"Skipped outside date range: {file_counters['date_skip']}")
print(f"Skipped by channel: {file_counters['channel_skip']}")
print(f"Passed filtering and pending processing: {file_counters['pass']}")

print("\n================ Remove-response statistics ================")
print(f"Succeeded: {ok_cnt}")
print(f"Failed: {fail_cnt}")
print("🎉 All done! Output directory:", output_root)
