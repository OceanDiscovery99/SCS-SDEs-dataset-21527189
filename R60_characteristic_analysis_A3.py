import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
import copy


# ================== Configuration ==================


current_dir = os.path.dirname(os.path.abspath(__file__))

FEATURE_DIR = os.path.join(current_dir,"HDF5_file1126", "feature_data")
out_FILE   = os.path.join(current_dir, "HDF5_file1126")
# -------------------------- Configuration --------------------------
OUTPUT_PLOT_DIR = os.path.join(current_dir, "feature_characteristic_plot")



os.makedirs(OUTPUT_PLOT_DIR, exist_ok=True)

# Global font baseline (consistent with Fig5-7)
plt.rcParams['font.sans-serif'] = ['Arial', 'SimHei', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 12

TARGET_NETWORKS = ["1S", "2S", "3S", "4S"]
CHANNELS        = ["HH1", "HH2", "HHZ"]   # Consistent with A3 / Fig5-7 order

# Four main features: (column prefix, x-axis label, x range, number of bins)
FEATURES = {
    "snr":       ("snr",       "SNR",                     (0, 150),   30),
    "dom_freq":  ("dom_freq",  "Frequency (Hz)",          (0, 35),   35),
    "max_amp":   ("max_amp",   "Velocity (um/s)",         (0, None), 30),
    "dur":       ("dur",       "Time (s)",                (0, 45),   45),
}

# Array colors (R60 coloring by array)
COLORS = {"1S": "#4C72B0", "2S": "#DD8452", "3S": "#55A868", "4S": "#C44E52"}

# ================== Read Data ==================
print("Reading feature data...")
all_files = [f for f in os.listdir(FEATURE_DIR) if f.endswith("_features.csv")]
dfs = []
for f in all_files:
    df = pd.read_csv(os.path.join(FEATURE_DIR, f))
    if "network" not in df.columns and "station" in df.columns:
        df["network"] = df["station"].str.split(".").str[0]
    dfs.append(df)

data = pd.concat(dfs, ignore_index=True)
data = data[data["network"].isin(TARGET_NETWORKS)].copy()
print(f"Read {len(data)} records, arrays: {sorted(data['network'].unique())}")

# ================== Utility Functions (ported from A3 / Fig5-7) ==================
def filter_outliers(series):
    """Remove outliers using 1%/99% percentile (consistent with Fig5-7)"""
    s = series.dropna().values
    if len(s) == 0:
        return s, 0, 0
    p1, p99 = np.percentile(s, [1, 99])
    mask = (s >= p1) & (s <= p99)
    removed = int((~mask).sum())
    return s[mask], removed, len(s)


def calculate_global_parameters(all_data):
    """Calculate global X/Y ranges and bins (first remove 2%/98% outliers before taking min/max)"""
    all_vals = []
    for net in all_data:
        for sta in all_data[net]:
            for ch in all_data[net][sta]:
                d = all_data[net][sta][ch]["data"]
                if len(d):
                    all_vals.extend(d)
    if not all_vals:
        return None, None, None, None
    
    all_vals = np.array(all_vals)
    
    # First remove 2%/98% outliers from overall data, then take min/max
    p2, p98 = np.percentile(all_vals, [2, 98])
    mask = (all_vals >= p2) & (all_vals <= p98)
    filtered_vals = all_vals[mask]
    
    if len(filtered_vals) == 0:
        # Extreme case: all data outside 2%/98%, fall back to original range
        xmin, xmax = float(all_vals.min()), float(all_vals.max())
    else:
        xmin, xmax = float(filtered_vals.min()), float(filtered_vals.max())
        
    print(" xmin, xmax = ", xmin, xmax)
    
    bins = np.linspace(xmin, xmax, 31)  # 30 bins -> 31 endpoints
    print(bins)
    maxc = 0
    for net in all_data:
        for sta in all_data[net]:
            for ch in all_data[net][sta]:
                d = all_data[net][sta][ch]["data"]
                if len(d):
                    c, _ = np.histogram(d, bins=bins)
                    maxc = max(maxc, c.max())
    ylim = (0, maxc * 1.2) if maxc > 0 else (0, 1)
    
    return xmin, xmax, ylim, bins

def build_all_data(prefix):
    """Organize into all_data[network][station][channel] structure"""
    all_data = {}
    for net in TARGET_NETWORKS:
        sub = data[data["network"] == net]
        stations = sorted(sub["station"].unique())
        all_data[net] = {}
        for sta in stations:
            all_data[net][sta] = {}
            for ch in CHANNELS:
                col = f"{prefix}_{ch}"
                if col not in sub.columns:
                    all_data[net][sta][ch] = {"data": np.array([]), "removed": 0, "total": 0}
                    continue
                clean, removed, total = filter_outliers(sub[sub["station"] == sta][col])
                all_data[net][sta][ch] = {"data": clean, "removed": removed, "total": total}
    return all_data


# ================== Detailed Plot (adapted from Fig5-7 plot_detailed_comparison) ==================
def plot_detailed(feature, prefix, xlabel, all_data, global_bins,
                  global_xmin, global_xmax, global_ylim, output_dir):
    # Save current rcParams, restore after plotting (to avoid polluting other plots)
    rc_backup = copy.deepcopy(plt.rcParams)

    # ====================== Global unified font configuration (consistent with Fig5-7) ======================
    base_font = 20            # Axis X/Y labels
    tick_font = base_font - 4 # Tick numbers = 16
    text_box_font = base_font - 7  # Statistics box = 13
    sub_title_font = base_font - 2 # Subplot title = 18

    plt.rcParams.update({
        "axes.labelsize": base_font,
        "xtick.labelsize": tick_font,
        "ytick.labelsize": tick_font,
        "axes.titlesize": sub_title_font,
        "legend.fontsize": tick_font,
        "font.family": ["Arial", "SimHei", "sans-serif"],
        "font.size": base_font
    })

    n_rows = len(TARGET_NETWORKS)
    fig, axes = plt.subplots(
        nrows=n_rows, ncols=3,
        figsize=(15, 5 + n_rows * 1.5),          # Consistent with Fig5-7
        sharex=True, sharey="row",
        gridspec_kw={'hspace': 0.1, 'wspace': 0.05}
    )

    for row_idx, net in enumerate(TARGET_NETWORKS):
        for col_idx, ch in enumerate(CHANNELS):
            ax = axes[row_idx, col_idx]

            # Aggregate cleaned data for all stations in this array-component combination
            net_vals = []
            total = 0
            removed = 0
            for sta in all_data[net]:
                rec = all_data[net][sta][ch]
                if len(rec["data"]):
                    net_vals.extend(rec["data"])
                total += rec["total"]
                removed += rec["removed"]

            if not net_vals:
                ax.text(0.5, 0.5, f"No {ch} data\nfor {net}",
                        transform=ax.transAxes, ha="center", va="center",
                        fontsize=text_box_font)
                ax.set_xlim(global_xmin, global_xmax)
                continue

            clean = np.array(net_vals)
            
            if feature == "dom_freq":
                global_bins = np.linspace(global_xmin, global_xmax, 31)  # 30 bins -> 31 endpoints
            ax.hist(clean, bins=global_bins, alpha=0.7, edgecolor="black",
                    color=COLORS[net])

            # Statistics info (fields fully consistent with Fig5-7)
            mean_val = clean.mean()
            std_val = clean.std()
            p1, p99 = np.percentile(clean, [1, 99])           # 1% / 99%
            count_below_p1 = int((clean < p1).sum())
            count_above_p99 = int((clean > p99).sum())

            stats_text = (f"{net} - {ch}\n"
                          f"N(total): {total:,}\n"
                          f"N(clean): {len(clean):,}\n"
                          f"Mean: {mean_val:.2f}\n"
                          f"Std:  {std_val:.2f}\n"
                          f"1% outliers: {count_below_p1}\n"
                          f"99% outliers: {count_above_p99}")

            # Statistics box position: 1S + freq feature on left side, rest on right (consistent with Fig5-7)
            if net == "1S" and "freq" in feature:
                ax.text(0.02, 0.95, stats_text, transform=ax.transAxes,
                        verticalalignment="top", fontsize=text_box_font,
                        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.7))
            else:
                ax.text(0.6, 0.95, stats_text, transform=ax.transAxes,
                        verticalalignment="top", fontsize=text_box_font,
                        bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.7))

            # X-axis label: only on last row
            if row_idx == n_rows - 1:
                ax.set_xlabel(xlabel)
            # Y-axis label: only on first column
            if col_idx == 0:
                ax.set_ylabel("Number")
            print("-------", feature, global_xmin, global_xmax)
            ax.set_xlim(global_xmin, global_xmax)
            ax.tick_params(axis="y", labelrotation=0)
            ax.grid(True, alpha=0.3, linestyle=":")

    plt.tight_layout(rect=[0, 0.03, 1, 0.97])
    out = os.path.join(output_dir, f"{feature}_detailed_comparison.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)

    # Restore rcParams to avoid contaminating subsequent plots
    plt.rcParams.update(rc_backup)

    print(f"Saved: {out}")

# ================== Main Process ==================
for key, (prefix, xlabel, xlim, nbins) in FEATURES.items():
    print(f"\n{'='*50}\nProcessing feature: {key} ({prefix})\n{'='*50}")

    all_data = build_all_data(prefix)
    gxmin, gxmax, gylim, gbins = calculate_global_parameters(all_data)
    print("")

    if gxmin is None:
        print(f"  Skipping {key}: no valid data")
        continue

    print(f"  Global X: [{gxmin:.4f}, {gxmax:.4f}], Y: [0, {gylim[1]:.1f}]")

    plot_detailed(key, prefix, xlabel, all_data, gbins,
                  gxmin, gxmax, gylim, OUTPUT_PLOT_DIR)

print("\nAll feature comparison plots generated (A3 / Fig5-7 style: Summary + Detailed)")