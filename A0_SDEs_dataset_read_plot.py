import os
import h5py
import numpy as np
import matplotlib.pyplot as plt

# Configure matplotlib for Chinese display and minus sign rendering
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# Root directory storing merged HDF5 datasets
save_folder = r".......\character_analysis_RS" # modify this path with your data folder
# Root directory to save generated waveform figures
wave_save_root = r"H:\SCS_data\waveform_preview_pic" # modify this path for your figure save path
os.makedirs(wave_save_root, exist_ok=True)

# File paths of four merged HDF5 files with different time windows
out_paths = {
    "1S": os.path.join(save_folder, "1S_total_all.h5"),
    "2S": os.path.join(save_folder, "2S_total_all.h5"),
    "3S": os.path.join(save_folder, "3S_total_all.h5"),
    "4S": os.path.join(save_folder, "4S_total_all.h5")
}

def print_full_group_content(group, indent=4):
    """Recursively print all attributes and datasets under target HDF5 group"""
    space = " " * indent
    # Print attributes attached to current group
    if group.attrs:
        print(f"{space}-- Group Attributes --")
        for k, v in group.attrs.items():
            print(f"{space}{k} = {v}")

    for key, obj in group.items():
        if isinstance(obj, h5py.Dataset):
            print(f"{space}Dataset [{key}]:")
            print(f"{space}  shape = {obj.shape}, dtype = {obj.dtype}")
            print(f"{space}  data preview = {np.round(obj[:], 3)}")
            if obj.attrs:
                print(f"{space}  Dataset attrs:")
                for ak, av in obj.attrs.items():
                    print(f"{space}    {ak}: {av}")
        elif isinstance(obj, h5py.Group):
            print(f"{space}Group [{key}]:")
            print_full_group_content(obj, indent + 4)

def count_all_events(h5_path):
    """Traverse all stations and count total event groups named with prefix 'ev_'"""
    if not os.path.exists(h5_path):
        return -1
    total_ev = 0
    with h5py.File(h5_path, "r") as f:
        for sta_grp_name in f.keys():
            sta_grp = f[sta_grp_name]
            ev_list = [k for k in sta_grp.keys() if k.startswith("ev_")]
            total_ev += len(ev_list)
    return total_ev

def get_first_n_samples(h5_path, sample_num=5):
    """Fetch the first N event tuples (station_group_name, event_group_name) for preview"""
    if not os.path.exists(h5_path):
        return []
    sample_events = []
    with h5py.File(h5_path, "r") as f:
        for sta_grp_name in f.keys():
            sta_grp = f[sta_grp_name]
            ev_list = sorted([k for k in sta_grp.keys() if k.startswith("ev_")])
            for ev_key in ev_list:
                sample_events.append((sta_grp_name, ev_key))
                if len(sample_events) >= sample_num:
                    return sample_events
    return sample_events

def plot_three_component_waveform(ev_group, sta_name, ev_id, file_tag):
    """
    Plot three-component seismic waveforms (HHZ, HH1, HH2) from HDF5 structure waveforms/raw/
    Save figure to designated directory and pop up preview window
    """
    wave_raw_grp = ev_group["waveforms"]["raw"]
    # Read raw waveform datasets of three channels
    data_hhz = wave_raw_grp["HHZ"][:]
    data_hh1 = wave_raw_grp["HH1"][:]
    data_hh2 = wave_raw_grp["HH2"][:]

    # Get sampling rate: use dataset attribute first, fallback to event group attribute
    fs = wave_raw_grp["HHZ"].attrs.get("sampling_rate", ev_group.attrs.get("sampling_rate", 100.0))
    t = np.arange(len(data_hhz)) / fs

    fig, axes = plt.subplots(3, 1, figsize=(12, 8), sharex=True)
    fig.suptitle(f"File:{file_tag} | Station:{sta_name} | Event:{ev_id}", fontsize=14)

    # Define channel name, waveform data, subplot axis and line color
    comp_info = [
        ("Vertical HHZ", data_hhz, axes[0], "#d62728"),
        ("Horizontal HH1", data_hh1, axes[1], "#2ca02c"),
        ("Horizontal HH2", data_hh2, axes[2], "#1f77b4")
    ]

    for title, data, ax, color in comp_info:
        ax.plot(t, data, c=color, lw=0.8)
        ax.set_ylabel(f"{title}\nVelocity (um/s)")
        ax.grid(True, alpha=0.3)
    axes[-1].set_xlabel("Time (s)")
    plt.tight_layout()

    # Create subfolder for current time window tag and save figure
    file_sub_dir = os.path.join(wave_save_root, file_tag)
    os.makedirs(file_sub_dir, exist_ok=True)
    pic_name = f"{sta_name}_{ev_id}.png"
    pic_full_path = os.path.join(file_sub_dir, pic_name)
    plt.savefig(pic_full_path, dpi=200, bbox_inches="tight")
    print(f"Waveform figure saved to: {pic_full_path}")

    plt.show()
    plt.close(fig)  # Close figure canvas to release memory

if __name__ == "__main__":
    all_total = 0
    print("===== Merged File Event Count Statistics =====")
    # Iterate over four merged HDF5 files
    for tag, file_path in out_paths.items():
        ev_count = count_all_events(file_path)
        if ev_count == -1:
            print(f"{tag} File not found: {file_path}\n")
            continue
        
        print(f"\n=====================================")
        print(f"[{tag}] Total events in file: {ev_count}")
        print(f"===== Full content preview of first 5 events =====")
        sample_list = get_first_n_samples(file_path, sample_num=5)
        with h5py.File(file_path, "r") as f:
            # Traverse preview event list to print structure and plot waveforms
            for idx, (sta_name, ev_key) in enumerate(sample_list, 1):
                print(f"\n========== Event {idx} | Station Group:{sta_name} | {ev_key} ==========")
                ev_group = f[sta_name][ev_key]
                print_full_group_content(ev_group, indent=2)
                # Generate and save three-component waveform plot
                plot_three_component_waveform(ev_group, sta_name, ev_key, tag)
        all_total += ev_count

    print("\n--------------------------------")
    print(f"Total events across all files: {all_total}")
