SCS-SDEs: Deep-Ocean Seismic Detection Pipeline

  A complete processing pipeline for detecting short-duration events (SDEs) from ocean bottom seismograph (OBS) data in the South China Sea. Built with ObsPy, NumPy, and HDF5.
  
  Overview
  
  Raw MSEED -> R01 -> R02 -> R20 -> R40 -> R50 -> R60
  
  R01 - R01_Data_RemoveRESP.py: Removes instrument response from raw MSEED files using a StationXML response file. Converts units from m/s to um/s.
  
  R02 - R02_Data_filter.py: Applies bandpass filter (4-30 Hz) to the deconvolved data using multi-process parallelization.
  
  R20 - R20_STA_LTA_Pick_single_line_3ch_sum.py: Performs STA/LTA triggering on 3-component (HHZ, HH1, HH2) sum waveform. Filters events by duration (0.2-4.0 s) and SNR (>3.0). Outputs filtered event lists and mini-seed waveforms.
  
  R40 - R40_make_HDF5_amp_corr_filter.py: Reads R20 outputs, applies two-stage sequential filtering (amplitude sum > 300 -> correlation sum > 2.55 against a reference template), and saves passed events into structured HDF5 files with full metadata and waveform features.
  
  R40-reader - R40_read_HDF5_Fast.py: Fast reader for inspecting the generated HDF5 datasets with optional caching and batch attribute retrieval.
  
  R50 - R50_daily_change_N.py: Generates daily event count plots per station and shared-time-axis visualizations for an entire network.
  
  R60 - R60_characteristic_analysis_A3.py: Produces publication-quality histograms of SNR, dominant frequency, maximum amplitude, and duration distributions across all four arrays (1S-4S) and three channels.
  
  Key Features
  
  Sequential QC: Duration filter -> SNR filter -> amplitude filter -> cross-correlation filter
  
  Parallel processing: Multi-worker bandpass filtering via ProcessPoolExecutor
  
  Hierarchical storage: HDF5 with per-event groups containing waveforms, features, and station metadata
  
  Publication-ready figures: Matplotlib-based histograms with outlier statistics, consistent styling for scientific papers
  
  Dependencies
  
  Python >= 3.8, ObsPy >= 1.3, NumPy, Pandas, SciPy, h5py, Matplotlib
  
	Wang Y, Yang T, Xu M, Xue M, Yu Y, Liu D & Wu Y. Short Duration Events (SDEs) dataset of SCS -V1.0 [Dataset]. Zenodo; 2026. https://doi.org/10.5281/zenodo.21527189
