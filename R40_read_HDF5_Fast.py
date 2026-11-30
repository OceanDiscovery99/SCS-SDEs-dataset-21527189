import h5py
import numpy as np
import os

# ===================== CONFIG =====================
current_dir = os.path.dirname(os.path.abspath(__file__))
HDF5_FOLDER = os.path.join(current_dir, "HDF5_file1126","hdf5_data")
FILTER_KEYWORDS = []
MAX_EVENTS_TO_SHOW = 0
COMP_ORDER = ["HHZ", "HH1", "HH2"]

EVENT_ATTR_GROUPS = {
    "Identity": ["event_id", "station", "date", "utc"],
    "Timing":   ["sampling_rate", "onset_sec", "offset_sec", "duration_sec"],
}

# ===================== Cache System =====================
_file_cache = {}

def get_cached_file(h5_path):
    """Get cached file handle to avoid repeated opening"""
    if h5_path not in _file_cache:
        _file_cache[h5_path] = h5py.File(h5_path, 'r')
    return _file_cache[h5_path]

def close_all_cached_files():
    """Close all cached files"""
    for f in _file_cache.values():
        try:
            f.close()
        except:
            pass
    _file_cache.clear()

# ===================== Quick Count Mode (no sorting, no list creation) =====================
def quick_count_events(h5_path):
    """Ultra-fast event count, no list creation, no sorting"""
    try:
        f = get_cached_file(h5_path)
        count = sum(1 for k in f.keys() if k.startswith("ev_"))
        return count
    except Exception as e:
        print(f"Error counting {os.path.basename(h5_path)}: {e}")
        return 0

# ===================== Detailed Mode (requires sorting and list) =====================
def get_sorted_event_keys(h5_path):
    """Get sorted event key list (only called when needed)"""
    try:
        f = get_cached_file(h5_path)
        keys = [k for k in f.keys() if k.startswith("ev_")]
        keys.sort()
        return keys
    except Exception as e:
        print(f"Error reading {os.path.basename(h5_path)}: {e}")
        return []

# ===================== Batch Read Event Attributes =====================
def batch_read_event_attrs(f, event_keys):
    """Batch read attributes from multiple events to reduce HDF5 group access overhead"""
    results = []
    for ev_key in event_keys:
        ev_group = f[ev_key]
        attrs = dict(ev_group.attrs)
        results.append(attrs)
    return results

# ===================== Read Single HDF5 File =====================
def inspect_hdf5_file(h5_path, max_show=5):
    if not os.path.exists(h5_path):
        print(f"File not found: {h5_path}")
        return 0

    try:
        f = get_cached_file(h5_path)
        
        # Quick count mode (most common path, optimized first)
        if max_show == 0:
            count = sum(1 for k in f.keys() if k.startswith("ev_"))
            print(f"File: {os.path.basename(h5_path):40s} | Events: {count:5d}")
            return count

        # Detailed mode (less commonly used)
        event_keys = [k for k in f.keys() if k.startswith("ev_")]
        event_keys.sort()
        total_events = len(event_keys)

        print("\n" + "=" * 88)
        print(f"Reading: {os.path.basename(h5_path)}")
        print(f"Path: {h5_path}")
        print("=" * 88)
        print(f"\nTotal events: {total_events}")

        if not event_keys:
            return total_events

        # Batch read event attributes to reduce group open overhead
        attrs_list = batch_read_event_attrs(f, event_keys[:max_show])

        for ev_idx, (ev_key, attrs) in enumerate(zip(event_keys[:max_show], attrs_list)):
            ev_group = f[ev_key]
            print(f"\n{'='*68}")
            print(f"Event {ev_idx+1} | {ev_key}")
            print('='*68)

            # 1. Station info (lazy loading, only when needed)
            if "station_info" in ev_group:
                sta_g = ev_group["station_info"]
                print("\nStation Info")
                for k, v in sta_g.attrs.items():
                    print(f"   {k:<15} : {v}")

            # 2. Event basic info
            if attrs:
                _print_event_attrs(attrs)

            # 3. Waveform (lazy loading)
            if "waveforms" in ev_group and "raw" in ev_group["waveforms"]:
                raw_g = ev_group["waveforms"]["raw"]
                print("\nWaveform Data")
                for ch in COMP_ORDER:
                    if ch not in raw_g:
                        continue
                    data = raw_g[ch]
                    unit = data.attrs.get('unit', '')
                    sr = data.attrs.get('sampling_rate', '?')
                    st = data.attrs.get('starttime', '?')
                    print(f"   Channel {ch:4} | Length={len(data):6} | Unit={unit} | SR={sr}")
                    print(f"        Start : {st}")
                    print(f"        Preview: {np.round(data[:5], 2)}")

            # 4. Features
            if "features" in ev_group:
                feat_g = ev_group["features"]
                print("\nFeature Info")
                for comp in COMP_ORDER:
                    if comp not in feat_g:
                        continue
                    comp_g = feat_g[comp]
                    print(f"\n   {comp} Component:")
                    for feat_name, feat_val in comp_g.attrs.items():
                        print(f"      {feat_name:<22} : {float(feat_val):.2f}")

        # Compact summary for remaining events
        remaining_keys = event_keys[max_show:]
        if remaining_keys:
            print(f"\n{'='*88}")
            print(f"Remaining {len(remaining_keys)} events (compact summary):")
            print('='*88)

        return total_events

    except Exception as e:
        print(f"Error processing {os.path.basename(h5_path)}: {e}")
        return 0

# ===================== Helper: Print Event Attributes (receives dict instead of group) =====================
def _print_event_attrs(attrs_dict):
    """Print event attributes grouped by R40 semantics (receives dict to reduce HDF5 access)"""
    printed = set()
    for group_name, keys in EVENT_ATTR_GROUPS.items():
        present = [k for k in keys if k in attrs_dict]
        if not present:
            continue
        print(f"\n{group_name}")
        for k in present:
            v = attrs_dict[k]
            if isinstance(v, (int, float, np.integer, np.floating)):
                print(f"   {k:<18} : {float(v):.2f}")
            else:
                print(f"   {k:<18} : {v}")
            printed.add(k)

    # Fallback for remaining attributes
    leftover = [k for k in attrs_dict.keys() if k not in printed]
    if leftover:
        print("\nOther")
        for k in leftover:
            v = attrs_dict[k]
            if isinstance(v, (int, float, np.integer, np.floating)):
                print(f"   {k:<18} : {float(v):.2f}")
            else:
                print(f"   {k:<18} : {v}")

# ===================== Batch Read with Filter =====================
def batch_read_with_filter(hdf5_folder, filter_keywords):
    if not os.path.isdir(hdf5_folder):
        print(f"Folder not found: {hdf5_folder}")
        return

    # Quick scan files
    all_h5_files = sorted([f for f in os.listdir(hdf5_folder) if f.endswith(".h5")])
    if not all_h5_files:
        print("No .h5 files found")
        return

    # Filter
    if filter_keywords:
        filtered_files = [f for f in all_h5_files
                          if any(kw in f for kw in filter_keywords)]
    else:
        filtered_files = all_h5_files

    if not filtered_files:
        print(f"No files matching keywords: {filter_keywords}")
        print(f"   Available files ({len(all_h5_files)}):")
        for f in all_h5_files[:20]:
            print(f"     - {f}")
        if len(all_h5_files) > 20:
            print(f"     ... and {len(all_h5_files)-20} more")
        return

    print(f"Filter done! Found {len(filtered_files)} files:")
    for f in filtered_files:
        print(f"   {f}")

    # Quick count mode
    if MAX_EVENTS_TO_SHOW == 0:
        print(f"\n{'='*65}")
        print(f"Quick count mode (MAX_EVENTS_TO_SHOW = 0)")
        print(f"{'='*65}")
        print(f"{'File Name':<42s} {'Events':>8s}")
        print("-" * 52)
    
    total_events_all = 0
    try:
        for fname in filtered_files:
            fpath = os.path.join(hdf5_folder, fname)
            event_count = inspect_hdf5_file(fpath, max_show=MAX_EVENTS_TO_SHOW)
            total_events_all += event_count

        if MAX_EVENTS_TO_SHOW == 0:
            print("-" * 52)
            print(f"{'TOTAL':<42s} {total_events_all:>8d}")
            print(f"\nQuick count complete! Total events: {total_events_all}")
        else:
            print(f"\nAll HDF5 files processed successfully!")
    finally:
        close_all_cached_files()

# ===================== Main =====================
if __name__ == "__main__":
    print("HDF5 Reader for R40 output (Optimized Version)")
    print(f"HDF5 folder     : {HDF5_FOLDER}")
    print(f"Filter keywords : {FILTER_KEYWORDS if FILTER_KEYWORDS else '(all)'}")
    print(f"Max detailed    : {MAX_EVENTS_TO_SHOW} events per file\n")

    batch_read_with_filter(HDF5_FOLDER, FILTER_KEYWORDS)