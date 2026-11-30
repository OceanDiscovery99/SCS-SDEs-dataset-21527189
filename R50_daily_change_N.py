import os
import numpy as np
import pandas as pd
import matplotlib
#matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.dates import DateFormatter, MonthLocator
from datetime import datetime

# ===================== CONFIG =====================


current_dir = os.path.dirname(os.path.abspath(__file__))



# Data source: R40 output feature_data folder (contains {sta}_features.csv)
FEATURE_DIR = os.path.join(current_dir, "HDF5_file1126", "feature_data")

TARGET_NETWORKS = ["1S"]
TARGET_STATIONS = []  # Empty list = process all stations in network

# Output directory
OUTPUT_PLOT_DIR = os.path.join(current_dir, "daily_event_count_plots")
os.makedirs(OUTPUT_PLOT_DIR, exist_ok=True)

# ===================== Global Plot Style =====================
LINE_WIDTH = 2.5
LABEL_FONTSIZE = 12.5
AXIS_LABEL_FONTSIZE = 18
TICK_LABEL_FONTSIZE = 12
TITLE_FONTSIZE = 17

# ===================== Station Filter =====================
def should_process_station(station_dir):
    if "." not in station_dir:
        return False
    net, sta = station_dir.split(".", 1)
    net = net.strip().upper()

    if TARGET_NETWORKS and net not in TARGET_NETWORKS:
        return False
    if TARGET_STATIONS and station_dir not in TARGET_STATIONS:
        return False
    return True

# ===================== Read R40 features.csv =====================
def read_station_features(station_dir):
    """
    Read R40 output feature_data/{sta}_features.csv
    Each row in CSV = one event that passed filtering (source columns = HHZ perspective)
    Returns DataFrame with Date column (datetime)
    """
    feat_csv = os.path.join(FEATURE_DIR, f"{station_dir}_features.csv")

    if not os.path.exists(feat_csv):
        print(f"  Warning: File not found: {feat_csv}")
        return None

    try:
        df = pd.read_csv(feat_csv)
    except Exception as e:
        print(f"  Failed to read {feat_csv}: {e}")
        return None

    if df.empty:
        return None

    # Handle possible case/whitespace variations in date column
    col_map = {c: c.strip().lower() for c in df.columns}
    if "date" not in col_map.values():
        print(f"  Warning: Missing date column: {feat_csv}")
        return None
    date_col = [c for c in df.columns if col_map[c] == "date"][0]

    # R40 date format is YYYYMMDD from original txt; fallback to generic parsing
    df["Date"] = pd.to_datetime(df[date_col].astype(str), format="%Y%m%d", errors="coerce")
    if df["Date"].isna().all():
        df["Date"] = pd.to_datetime(df[date_col].astype(str), errors="coerce")
    df = df.dropna(subset=["Date"])

    if df.empty:
        return None

    return df

# ===================== Daily Count =====================
def count_events_by_day(df):
    """
    Returns (dates, counts)
    """
    daily = df.groupby(df["Date"].dt.date).size().reset_index(name="Count")
    daily["Date"] = pd.to_datetime(daily["Date"])

    dates = daily["Date"].tolist()
    counts = daily["Count"].tolist()

    return dates, counts

# ===================== Single Station Plot =====================
def plot_single_station(station_name, dates, counts, save_path):
    if not dates:
        return

    fig, ax = plt.subplots(figsize=(14, 3.6))

    total = int(sum(counts))
    daily_mean = np.mean(counts)
    daily_max = int(max(counts))
    daily_min = int(min(counts))

    color = "steelblue"

    ax.fill_between(dates, counts, 0, color=color, alpha=0.18)
    ax.plot(dates, counts, color=color, lw=LINE_WIDTH)

    # Statistics annotation (top-right)
    ax.text(
        0.985, 0.82,
        f"{station_name} "
        f"(Total: {total} | Daily mean: {daily_mean:.1f} | "
        f"Daily max: {daily_max} | Daily min: {daily_min})",
        transform=ax.transAxes,
        fontsize=LABEL_FONTSIZE,
        fontweight="bold",
        ha="right",
        va="top",
        bbox=dict(facecolor="white", alpha=0.85, edgecolor="black", pad=4)
    )

    ax.set_ylabel("SDEs Number", fontsize=AXIS_LABEL_FONTSIZE)
    ax.set_xlabel("Date", fontsize=AXIS_LABEL_FONTSIZE)

    ymax = max(counts) if counts else 1
    ax.set_ylim(0, ymax * 1.18)

    ax.xaxis.set_major_formatter(DateFormatter("%Y-%m-%d"))
    ax.xaxis.set_major_locator(MonthLocator(interval=1))
    fig.autofmt_xdate(rotation=0, ha="right")

    ax.tick_params(axis="both", labelsize=TICK_LABEL_FONTSIZE)

    ax.grid(True, linestyle="--", alpha=0.3)
    ax.set_axisbelow(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"  Single station plot saved: {save_path}")

# ===================== Multi-Station Shared Time Axis Plot (Core) =====================
def plot_shared_time_axis(all_station_data, save_path):
    if not all_station_data:
        print("  No data, skipping shared time axis plot")
        return

    n = len(all_station_data)
    colors = plt.cm.tab10(np.linspace(0, 1, max(n, 10)))

    fig, axes = plt.subplots(
        n, 1,
        figsize=(15, 2.6 * n),
        sharex=True,
        gridspec_kw={"hspace": 0.03}
    )

    if n == 1:
        axes = [axes]

    all_dates = [d for _, dates, _ in all_station_data for d in dates]
    global_min = min(all_dates)
    global_max = max(all_dates)

    for i, (station_name, dates, counts) in enumerate(all_station_data):
        ax = axes[i]
        color = colors[i % len(colors)]

        ax.fill_between(dates, counts, 0, color=color, alpha=0.20)
        ax.plot(dates, counts, color=color, lw=LINE_WIDTH)

        total = int(sum(counts))
        daily_mean = np.mean(counts)
        daily_max = int(max(counts))
        daily_min = int(min(counts))

        # Statistics annotation per subplot (top-right)
        ax.text(
            0.985, 0.82,
            f"{station_name} "
            f"(Total: {total} | Daily mean: {daily_mean:.1f} | "
            f"Daily max: {daily_max} | Daily min: {daily_min})",
            transform=ax.transAxes,
            fontsize=LABEL_FONTSIZE,
            fontweight="bold",
            ha="right",
            va="top",
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="black", pad=4)
        )

        ymax = max(counts) if counts else 1
        ax.set_ylim(0, ymax * 1.18)

        # Y-axis label for each station
        ax.set_ylabel("Num", fontsize=AXIS_LABEL_FONTSIZE)

        ax.tick_params(axis="y", labelsize=TICK_LABEL_FONTSIZE)

        ax.grid(True, linestyle="--", alpha=0.28)
        ax.set_axisbelow(True)
        ax.set_xlim(global_min, global_max)

    # X-axis: align all subplot ylabels
    fig.align_ylabels(axes)
    axes[-1].xaxis.set_major_formatter(DateFormatter("%Y-%m-%d"))
    axes[-1].xaxis.set_major_locator(MonthLocator(interval=1))
    plt.setp(axes[-1].xaxis.get_majorticklabels(),
             rotation=0, ha="right", fontsize=TICK_LABEL_FONTSIZE)
    axes[-1].set_xlabel("Date", fontsize=AXIS_LABEL_FONTSIZE)

    net = all_station_data[0][0].split(".")[0]
    fig.suptitle(
        f"{net} Network - Daily Event Count per Station",
        fontsize=TITLE_FONTSIZE,
        fontweight="bold",
        y=0.995
    )

    plt.tight_layout()
    plt.subplots_adjust(top=0.965)

    plt.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()

    print(f"\nShared time axis plot saved: {save_path}")

# ===================== Save CSV =====================
def save_daily_csv(station_name, dates, counts, save_path):
    df = pd.DataFrame({
        "Date": [d.strftime("%Y-%m-%d") for d in dates],
        "Event_Count": counts
    })
    df.to_csv(save_path, index=False, encoding="utf-8-sig")

# ===================== Main =====================
def main():
    print("=" * 80)
    print("4S Network - HHZ Daily Event Count (Shared Time Axis)")
    print("   Data source: R40 feature_data/{sta}_features.csv")
    print("=" * 80)

    if not os.path.isdir(FEATURE_DIR):
        print(f"feature_data directory not found: {FEATURE_DIR}")
        return

    # Scan all {sta}_features.csv in feature_data directory
    csv_files = [f for f in os.listdir(FEATURE_DIR)
                 if f.endswith("_features.csv")]

    station_dirs = []
    for f in csv_files:
        sta = f[:-len("_features.csv")]  # Remove suffix to get net.sta
        if should_process_station(sta):
            station_dirs.append(sta)
    station_dirs.sort()

    if not station_dirs:
        print("No matching station CSV files found")
        return

    print(f"Stations to process: {len(station_dirs)}\n")

    all_station_data = []

    for sta in station_dirs:
        print(f"> {sta}")

        df = read_station_features(sta)
        if df is None or df.empty:
            print("   Warning: No events found\n")
            continue

        dates, counts = count_events_by_day(df)
        if not dates:
            print("   Warning: No daily statistics\n")
            continue

        print(f"   Days: {len(dates)}  Total events: {int(sum(counts))}")

        single_plot = os.path.join(OUTPUT_PLOT_DIR, f"{sta}_HHZ_daily.png")
        plot_single_station(sta, dates, counts, single_plot)

        csv_path = os.path.join(OUTPUT_PLOT_DIR, f"{sta}_HHZ_daily.csv")
        save_daily_csv(sta, dates, counts, csv_path)

        all_station_data.append((sta, dates, counts))

    if not all_station_data:
        print("\nNo usable data, no plots generated")
        return

    shared_plot = os.path.join(
        OUTPUT_PLOT_DIR,
        f"{TARGET_NETWORKS[0]}_Network_Daily_Event_SharedAxis.png"
    )
    plot_shared_time_axis(all_station_data, shared_plot)

    print("\nDone")
    print(f"Output directory: {OUTPUT_PLOT_DIR}")

# ===================== ENTRY =====================
if __name__ == "__main__":
    main()