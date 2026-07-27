# SCS-SDEs-dataset-read-and-plot
# SCS OBS Event HDF5 Viewer & Three-Component Waveform Plotter
## Project Overview
This repository contains Python scripts for traversing, inspecting, and visualizing the short duration events dataset collected from South China Sea (SCS) .
The dataset stores seismic events with raw three-component waveforms (HHZ/HH1/HH2), station metadata, and spectral feature parameters under a standardized HDF5 hierarchical structure.

This program implements two core functions:
1. Recursively traverse HDF5 groups, print all group attributes, dataset shapes, data previews and feature parameters for each seismic event.
2. Extract raw waveform data and generate standardized three-component seismic plots, automatically save figures to a specified local directory classified by time window tags (1S/2S/3S/4S).

No proprietary commercial software is required for dataset generation; all processing relies on open-source Python libraries.
